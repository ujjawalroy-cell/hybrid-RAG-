"""Ablation experiments behind the README case study. Run from the repo root:

    python Evals/run_ablation.py terms      # print the mined probe terms (no retrieval)
    python Evals/run_ablation.py probe      # rare-term lookup probe, no LLM judge (minutes)
    python Evals/run_ablation.py modes      # dense-only vs hybrid vs hybrid+exact (DeepEval judge)
    python Evals/run_ablation.py chunking   # chunking strategy / size comparison (DeepEval judge)
    python Evals/run_ablation.py all

Each experiment writes Evals/ablations/<name>.json and is skipped when that file exists
(--force redoes it). Chunking variants are built in a throw-away index directory, so the
repo's chroma_db/ and bm25_index.pkl are never modified.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import shutil
import statistics
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
os.chdir(ROOT)  # ./chroma_db and ./bm25_index.pkl are CWD-relative
for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

import chunking.chunking as cm
from golden_dataset.harness import load_goldens
from retrievals.retrieval import hybrid_retrieve, hydrate, rerank, sparse_search

OUT_DIR = ROOT / "Evals" / "ablations"
GOLDEN_PATH = ROOT / "golden_dataset" / "gold_retrieval.json"
# Run of the shipped pipeline (recursive 1000/150, dense+BM25+exact, cross-encoder). Retrieval and the
# judge (temperature 0) are deterministic, so it is reused instead of being judged a second time.
REFERENCE_RUN = ROOT / "Evals" / "results" / "20261118T205230Z.json"
TOP_K = 5
MAIN_CHROMA, MAIN_BM25 = cm.CHROMA_DIR, cm.BM25_PATH

# (name, strategy, chunk_size, chunk_overlap). token sizes are in tokens (~4 chars each).
CHUNK_VARIANTS = [
    ("recursive_500", "recursive_character", 500, 75),
    ("recursive_2000", "recursive_character", 2000, 300),
    ("character_1000", "character", 1000, 150),
    ("token_250", "token", 250, 40),
]
# Probe-term screening, done by hand on the mined candidates BEFORE any probe result was seen (`terms`):
# drop Hindi words / OCR noise / plain English words from the identifier class ...
ACRONYM_EXCLUDE = {
    "BORK", "BHI", "CHA", "CHAPOER", "CLS", "DLS", "EXTINT", "GIVING", "HAI", "HOTA", "I50", "I56", "KARNE",
    "NAHI", "NHI", "PEHKE", "RET", "SLS", "SUBJECT", "TON", "VESE", "WORDS", "YAD",
}
# ... and keep only real named entities (places, species, people, events) in the proper-noun class.
PROPER_NOUN_KEEP = {
    "Agastyamalai", "Bandipur", "Bangladesh", "Barasingha", "Bhadra", "Bhimashankar", "Bhutan", "Borneo",
    "Casuarina", "Chandoli", "Chhattisgarh", "Chilika", "Corbett", "Daiichi", "Dandeli", "Darien", "Darjeeling",
    "Denmark", "Ecuador", "Energiewende", "Entamoeba", "Fukushima", "Gauhati", "Haryana", "Hiroshima", "Iceland",
    "Kakadu", "Kakapo", "Kaziranga", "Konkan", "Koyana", "Lovejoy", "Magnolia", "Malabar", "Manali", "Manipur",
    "Mauritius", "Meghalaya", "Mysore", "Nagpur", "Nairobi", "Narmada", "Neelakurinji", "Nigeria", "Orissa",
    "Pakistan", "Periyar", "Plasmodium", "Punjab", "Ranthambore", "Salmonella", "Sardar", "Sarovar", "Scotland",
    "Sellafield", "Shigella", "Sikkim", "Strontium", "Sumatra", "Sundarbans", "Sweden", "Switzerland", "Tansley",
    "Vibrio", "Victoria",
}


# ----------------------------------------------------------------- helpers
def use_index(chroma_dir, bm25_path) -> None:
    cm.CHROMA_DIR, cm.BM25_PATH = str(chroma_dir), Path(bm25_path)


def use_main_index() -> None:
    use_index(MAIN_CHROMA, MAIN_BM25)


def save(name: str, payload: dict) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / f"{name}.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False))
    print(f"-> wrote Evals/ablations/{name}.json")


def done(name: str, force: bool) -> bool:
    if (OUT_DIR / f"{name}.json").exists() and not force:
        print(f"[skip] {name}.json exists (use --force)")
        return True
    return False


def reference() -> dict:
    return json.loads(REFERENCE_RUN.read_text())


def judge_eval(retriever) -> dict:
    """DeepEval Contextual Recall/Precision/Relevancy over the 50 goldens for one retriever."""
    from Evals.Eval_retrieval import run_retrieval_eval
    from Evals.judge import OllamaJudge

    ctx_chars: list[int] = []

    def wrapped(q):
        chunks = retriever(q)
        ctx_chars.append(sum(len(c["text"]) for c in chunks))
        return chunks

    t0 = time.time()
    out = run_retrieval_eval(load_goldens(GOLDEN_PATH), OllamaJudge(), retriever=wrapped, ignore_errors=True)
    return {
        "summary": out["summary"],
        "retrieved": out["retrieved"],
        "avg_context_chars": round(statistics.mean(ctx_chars)),
        "judge_seconds": round(time.time() - t0),
    }


def metric_row(summary: dict) -> dict:
    return {k: {"avg": round(v["avg_score"], 3), "pass_rate": round(v["pass_rate"], 1), "n_scored": v.get("n_scored")} for k, v in summary.items()}


# ---------------------------------------------------------------- retrievers
def retrievers() -> dict:
    return {
        "dense_only": lambda q: hybrid_retrieve(q, dense_k=20, sparse_k=0, use_exact=False, final_top_n=TOP_K),
        "hybrid": lambda q: hybrid_retrieve(q, use_exact=False, final_top_n=TOP_K),
        "hybrid_exact": lambda q: hybrid_retrieve(q, final_top_n=TOP_K),
    }


def bm25_only(q: str) -> list[dict]:
    res = sparse_search(q, 20)
    content = hydrate([r["id"] for r in res])
    cands = [{"id": r["id"], **content[r["id"]]} for r in res if r["id"] in content]
    return rerank(q, cands, top_n=TOP_K)


# ------------------------------------------------------------------- modes
def run_modes(force: bool) -> None:
    if done("modes", force):
        return
    use_main_index()
    goldens = load_goldens(GOLDEN_PATH)
    ref = reference()
    fns = retrievers()
    fns["hybrid_exact"](goldens[0]["question"])  # warm up the cross-encoder before timing

    result: dict = {"n_goldens": len(goldens), "top_k": TOP_K, "modes": {}, "notes": [
        "dense_only: 20 dense candidates -> cross-encoder; hybrid*: 10 dense + 10 BM25 (+ exact) -> RRF -> cross-encoder.",
        f"hybrid_exact judge scores reused from {REFERENCE_RUN.name} (retrieved ids verified identical).",
    ]}
    retrieved: dict[str, dict] = {}
    for mode, fn in fns.items():
        lat, ids = [], {}
        for g in goldens:
            t0 = time.perf_counter()
            chunks = fn(g["question"])
            lat.append((time.perf_counter() - t0) * 1000)
            ids[g["id"]] = [c["id"] for c in chunks]
        retrieved[mode] = ids
        result["modes"][mode] = {"latency_ms_mean": round(statistics.mean(lat)), "latency_ms_median": round(statistics.median(lat))}
        print(f"[modes] {mode}: mean {statistics.mean(lat):.0f} ms/query")

    same_as_ref = retrieved["hybrid_exact"] == ref["retrieved_ids"]
    differ = lambda a, b: sum(set(retrieved[a][k]) != set(retrieved[b][k]) for k in retrieved[a])
    result["questions_with_different_top5"] = {
        "dense_only_vs_hybrid": differ("dense_only", "hybrid"),
        "hybrid_vs_hybrid_exact": differ("hybrid", "hybrid_exact"),
    }
    result["hybrid_exact_matches_reference_run"] = same_as_ref
    print("[modes] differing top-5 sets:", result["questions_with_different_top5"], "| matches reference:", same_as_ref)

    for mode in ("dense_only", "hybrid"):
        print(f"[modes] judging {mode} ...")
        out = judge_eval(fns[mode])
        result["modes"][mode].update(metrics=metric_row(out["summary"]), avg_context_chars=out["avg_context_chars"],
                                     judge_seconds=out["judge_seconds"])
        save("modes", result)  # checkpoint after each judged mode
    ref_summary = ref["summary"]
    if same_as_ref:
        result["modes"]["hybrid_exact"]["metrics"] = metric_row({k: ref_summary[k] for k in ref_summary
                                                                  if k.startswith("Contextual")})
    else:
        print("[modes] reference retrieval differs -> judging hybrid_exact too ...")
        out = judge_eval(fns["hybrid_exact"])
        result["modes"]["hybrid_exact"].update(metrics=metric_row(out["summary"]), avg_context_chars=out["avg_context_chars"])
    save("modes", result)


# ----------------------------------------------------------------- chunking
def build_variant(name: str, strategy: str, size: int, overlap: int) -> dict:
    import ingests.Ingest as ing
    import splitter.Splitter as sp

    base = Path(tempfile.gettempdir()) / "rag_ablation" / name
    if base.exists():
        shutil.rmtree(base)
    base.mkdir(parents=True)
    use_index(base / "chroma", base / "bm25.pkl")

    docs = []
    for pdf in sorted((ROOT / "pdfs").glob("*.pdf")):
        docs.extend(ing.load_document_from_file(pdf))
    chunks = sp.add_chunk_metadata(docs, strategy=strategy, chunk_size=size, chunk_overlap=overlap)
    domain = [cm.Chunk(text=c.text, source_document=c.source_document, chunk_index=c.chunk_index,
                       section_heading=c.section_heading, chunking_strategy=c.chunking_strategy) for c in chunks]
    dups = cm.upsert_to_chroma(domain)
    cm.rebuild_bm25()
    assert cm.verify_sync(), "indexes out of sync"
    texts = cm.load_bm25()["texts"]
    return {"chunks_created": len(domain), "near_duplicates_dropped": len(dups), "chunks_indexed": len(texts),
            "avg_chunk_chars": round(statistics.mean(len(t) for t in texts))}


def run_chunking(force: bool) -> None:
    if done("chunking", force):
        return
    use_main_index()
    texts = cm.load_bm25()["texts"]
    ref = reference()
    result: dict = {"n_goldens": 50, "top_k": TOP_K, "retriever": "hybrid_exact (production pipeline)", "variants": {
        "recursive_1000": {
            "strategy": "recursive_character", "chunk_size": 1000, "chunk_overlap": 150,
            "chunks_indexed": len(texts), "avg_chunk_chars": round(statistics.mean(map(len, texts))),
            "metrics": metric_row({k: v for k, v in ref["summary"].items() if k.startswith("Contextual")}),
            "source": f"reused from {REFERENCE_RUN.name} (the shipped index)",
        }}}
    for name, strategy, size, overlap in CHUNK_VARIANTS:
        print(f"[chunking] building {name} ({strategy} {size}/{overlap}) ...")
        info = build_variant(name, strategy, size, overlap)
        out = judge_eval(lambda q: hybrid_retrieve(q, final_top_n=TOP_K))
        result["variants"][name] = {"strategy": strategy, "chunk_size": size, "chunk_overlap": overlap, **info,
                                    "metrics": metric_row(out["summary"]), "avg_context_chars": out["avg_context_chars"],
                                    "judge_seconds": out["judge_seconds"]}
        use_main_index()
        save("chunking", result)  # checkpoint after every variant


# -------------------------------------------------------------------- probe
def mine_terms(texts: list[str]) -> dict[str, list[str]]:
    """Rare technical identifiers (class A) and rare proper nouns (class B) that occur in <=3 / <=2 chunks."""
    df: dict[str, set[int]] = defaultdict(set)
    surface: dict[str, set[str]] = defaultdict(set)
    for i, t in enumerate(texts):
        for m in re.findall(r"\b[A-Za-z][A-Za-z0-9]*\b", t):
            df[m.lower()].add(i)
            surface[m.lower()].add(m)
    acr = sorted(
        s for k, v in df.items() if 1 <= len(v) <= 3
        for s in [next(iter(surface[k]))]
        if len(surface[k]) == 1 and re.fullmatch(r"[A-Z][A-Z0-9]{2,6}", s) and s not in ACRONYM_EXCLUDE
    )
    mid_caps = {m.lower() for t in texts for m in re.findall(r"(?<=[a-z,] )[A-Z][a-z]{5,13}\b", t)}
    names = sorted(
        next(iter(surface[k])) for k in mid_caps
        if 1 <= len(df[k]) <= 2 and len(surface[k]) == 1 and next(iter(surface[k]))[0].isupper()
        and next(iter(surface[k])) in PROPER_NOUN_KEEP
    )
    return {"identifiers": acr, "proper_nouns": names}


def run_terms() -> None:
    use_main_index()
    mined = mine_terms(cm.load_bm25()["texts"])
    for k, v in mined.items():
        print(f"{k} ({len(v)}): {v}")


def run_probe(force: bool, n: int = 25) -> None:
    if done("probe", force):
        return
    use_main_index()
    texts = cm.load_bm25()["texts"]
    ids = cm.load_bm25()["ids"]
    mined = mine_terms(texts)
    rng = random.Random(0)
    sample = {k: rng.sample(v, min(n, len(v))) for k, v in mined.items()}
    queries = {  # class -> (template, terms)
        "identifiers": ('What is {t}?', sample["identifiers"]),
        "proper_nouns": ('Tell me about {t}.', sample["proper_nouns"]),
        "proper_nouns_quoted": ('Tell me about "{t}".', sample["proper_nouns"]),
    }
    fns = {"dense_only": retrievers()["dense_only"], "bm25_only": bm25_only,
           "hybrid": retrievers()["hybrid"], "hybrid_exact": retrievers()["hybrid_exact"]}
    fns["hybrid_exact"]("warm up")

    result: dict = {"top_k": TOP_K, "n_per_class": {k: len(v[1]) for k, v in queries.items()},
                    "terms": sample, "rule": "identifiers: ALL-CAPS tokens of 3-7 chars (digits allowed) found in <=3 chunks and never "
                    "in lower case; proper_nouns: tokens capitalised mid-sentence, never lower-case, found in <=2 chunks. "
                    "Seeded sample (seed 0). A query hits if a top-5 chunk contains the term as a whole word.",
                    "results": {}}
    for cls, (template, terms) in queries.items():
        for mode, fn in fns.items():
            hits, rr = 0, []
            for t in terms:
                pat = re.compile(rf"(?<!\w){re.escape(t)}(?!\w)", re.IGNORECASE)
                top = fn(template.format(t=t))
                rank = next((i for i, c in enumerate(top, 1) if pat.search(c["text"])), None)
                hits += rank is not None
                rr.append(1 / rank if rank else 0.0)
            result["results"].setdefault(cls, {})[mode] = {"hit_at_5": round(100 * hits / len(terms), 1),
                                                           "mrr_at_5": round(statistics.mean(rr), 3)}
            print(f"[probe] {cls:<20} {mode:<13} hit@5={100 * hits / len(terms):5.1f}%  mrr={statistics.mean(rr):.3f}")
    save("probe", result)


# --------------------------------------------------------------------- main
def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("experiment", choices=["terms", "probe", "modes", "chunking", "all"])
    p.add_argument("--force", action="store_true")
    a = p.parse_args()
    if a.experiment == "terms":
        run_terms()
    if a.experiment in ("probe", "all"):
        run_probe(a.force)
    if a.experiment in ("modes", "all"):
        run_modes(a.force)
    if a.experiment in ("chunking", "all"):
        run_chunking(a.force)


if __name__ == "__main__":
    main()

"""
Entry point for the hosted demo (Streamlit Community Cloud).

Runs the whole project as one service: the FastAPI backend in a background
thread, and frontend/web.py as the UI. Answers come from Groq; embeddings and
reranking run in-process with ONNX, so neither Ollama nor PyTorch is needed.

Local use with Ollama is unchanged: run `uvicorn backend.app:app` and
`streamlit run frontend/web.py`.
"""

import os
import runpy
import socket
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)  # chroma_db and bm25_index.pkl are CWD-relative
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Set before the pipeline modules are imported: they read these at import time.
os.environ["HOSTED_DEMO"] = "1"
os.environ["LLM_PROVIDER"] = "groq"
os.environ["EMBED_PROVIDER"] = "fastembed"
os.environ["RERANK_PROVIDER"] = "fastembed"

import streamlit as st
from streamlit.errors import StreamlitSecretNotFoundError

try:
    if "GROQ_API_KEY" in st.secrets:
        os.environ["GROQ_API_KEY"] = st.secrets["GROQ_API_KEY"]
except StreamlitSecretNotFoundError:
    pass  # no secrets file: fall back to .env


@st.cache_resource(show_spinner="Starting the demo. The first load downloads the models and can take a minute...")
def start_backend() -> str:
    """Load the models, then start one FastAPI server for all visitors."""
    import uvicorn
    from backend.app import app
    from retrievals.retrieval import hybrid_retrieve

    hybrid_retrieve("warm up")

    with socket.socket() as s:  # any free port, reachable only from this machine
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
    threading.Thread(target=server.run, daemon=True).start()
    deadline = time.time() + 30
    while not server.started:
        if time.time() > deadline:
            raise RuntimeError("The backend did not start.")
        time.sleep(0.1)
    return f"http://127.0.0.1:{port}"


os.environ["BACKEND_URL"] = start_backend()
runpy.run_path(str(ROOT / "frontend" / "web.py"), run_name="__main__")

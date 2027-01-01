import importlib
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
CORE_RAG_DIR = REPO_ROOT / "core" / "rag"
if str(CORE_RAG_DIR) not in sys.path:
    sys.path.insert(0, str(CORE_RAG_DIR))

import config as rag_config


def test_config_default_paths_are_portable(monkeypatch):
    monkeypatch.delenv("RAG_DATA_DIR", raising=False)
    monkeypatch.delenv("RAG_DOCS_DIR", raising=False)
    monkeypatch.delenv("RAG_INDEX_DIR", raising=False)
    monkeypatch.delenv("OLLAMA_BASE_URL", raising=False)

    reloaded = importlib.reload(rag_config)

    assert isinstance(reloaded.DOCS_DIR, Path)
    assert isinstance(reloaded.INDEX_DIR, Path)
    assert "/mnt/d/" not in reloaded.DOCS_DIR.as_posix()
    assert "/mnt/d/" not in reloaded.INDEX_DIR.as_posix()
    assert reloaded.OLLAMA_BASE_URL == "http://localhost:11434"


def test_config_env_overrides(monkeypatch, tmp_path):
    custom_docs = tmp_path / "custom_docs"
    custom_index = tmp_path / "custom_index"
    custom_ollama = "http://ollama.internal:11434"

    monkeypatch.setenv("RAG_DOCS_DIR", str(custom_docs))
    monkeypatch.setenv("RAG_INDEX_DIR", str(custom_index))
    monkeypatch.setenv("OLLAMA_BASE_URL", custom_ollama)

    reloaded = importlib.reload(rag_config)

    assert reloaded.DOCS_DIR == custom_docs
    assert reloaded.INDEX_DIR == custom_index
    assert reloaded.OLLAMA_BASE_URL == custom_ollama


def test_config_numeric_constants():
    assert rag_config.CHUNK_SIZE > rag_config.CHUNK_OVERLAP >= 0
    assert rag_config.TOP_K > 0

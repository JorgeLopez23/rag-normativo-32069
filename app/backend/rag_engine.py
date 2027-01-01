"""
rag_engine.py — Carga única (singleton) del pipeline RAG evaluado.

Reutiliza la configuración GANADORA validada por benchmark (ver DOCS/test_avanzado):
  carga MinerU (markdown) → chunking parent-article (con cap) → embeddings nomic (Ollama)
  → FAISS → retrieval denso + re-ranker bge-v2-m3 → generación con OCI Command A.

El RAG tarda ~75s en inicializar (import torch + embeber 2103 hijos + reranker GPU),
por eso se carga UNA sola vez al arrancar el backend y se mantiene en memoria.
"""
import os
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent.parent
_DATA_DIR = Path(os.environ.get("RAG_DATA_DIR", _REPO_ROOT / "data"))
_DOCS_DIR = Path(os.environ.get("RAG_DOCS_DIR", _DATA_DIR / "docs"))

# Raíz del proyecto RAG (core: rag/). Configurable; por defecto core/ en el repositorio.
DEV = os.environ.get("RAG_HOME", str(_REPO_ROOT / "core"))
sys.path.insert(0, os.path.join(DEV, "rag"))          # para importar rag_full / oci_genai

from rag_full import RAG

# Documento base de conocimiento: Reglamento de la Ley 32069 (procesado con MinerU)
MD = os.environ.get(
    "RAG_BASE_MD",
    str(_DOCS_DIR / "test_avanzado" / "2364207-1" / "auto" / "2364207-1.md"),
)
MODEL = "cohere.command-a-03-2025 (OCI Generative AI)"
DOC_NOMBRE = "Reglamento de la Ley N° 32069 — Contrataciones Públicas"

_rag = None


INGESTA_DIR = os.environ.get("RAG_INGESTA_DIR", str(_DOCS_DIR / "ingesta"))   # markdown de documentos ingestados por el portal


def get_rag():
    """Devuelve la instancia única del RAG (la crea en la primera llamada). Además del documento
    base, recarga los documentos ya ingestados (markdown en DOCS/ingesta/) para que PERSISTAN
    entre reinicios — sin volver a correr MinerU."""
    global _rag
    if _rag is None:
        _rag = RAG(MD, chunking="parent", backend="oci")
        base_stem = os.path.splitext(os.path.basename(MD))[0]
        if os.path.isdir(INGESTA_DIR):
            for sub in sorted(os.listdir(INGESTA_DIR)):
                md = os.path.join(INGESTA_DIR, sub, "auto", f"{sub}.md")
                if sub != base_stem and os.path.exists(md):
                    try:
                        info = _rag.add_document(md, nombre=sub)
                        print(f"  ✓ documento recargado: {sub} ({info['parents']} artículos)")
                    except Exception as e:  # noqa: BLE001
                        print(f"  ⚠️ no se pudo recargar {sub}: {e}")
    return _rag

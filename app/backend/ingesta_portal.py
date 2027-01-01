"""
ingest.py — Pipeline de ingesta de documentos con estados de progreso.

PDF → MinerU (OCR → markdown) → chunking parent-article → embeddings (nomic) → índice FAISS
(añadido EN CALIENTE al RAG en memoria). Cada job publica su fase para que el portal de carga
la muestre en vivo.
"""
import os
import subprocess
import threading
import time
import uuid
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent.parent
_DATA_DIR = Path(os.environ.get("RAG_DATA_DIR", _REPO_ROOT / "data"))
_DOCS_DIR = Path(os.environ.get("RAG_DOCS_DIR", _DATA_DIR / "docs"))

DEV = os.environ.get("RAG_HOME", str(_REPO_ROOT / "core"))
MINERU = os.environ.get("MINERU_BIN", os.path.join(DEV, "v_mineru", "bin", "mineru"))
UPLOADS = os.environ.get("RAG_UPLOADS_DIR", str(_DOCS_DIR / "uploads"))
MINERU_OUT = os.environ.get("RAG_INGESTA_DIR", str(_DOCS_DIR / "ingesta"))

# Fases del pipeline, en orden.
FASES = ["recibido", "ocr", "chunking", "embeddings", "indexado"]
LABEL = {
    "recibido": "Documento recibido",
    "ocr": "Extrayendo texto con MinerU (OCR)…",
    "chunking": "Troceando en artículos (parent-article)…",
    "embeddings": "Generando embeddings (nomic)…",
    "indexado": "Indexado ✓",
    "error": "Error en la ingesta",
}

JOBS: dict = {}   # job_id -> estado


def _set(job_id: str, fase: str, **extra):
    j = JOBS[job_id]
    j["fase"] = fase
    j["label"] = LABEL.get(fase, fase)
    j["progress"] = round((FASES.index(fase) + 1) / len(FASES), 2) if fase in FASES else j.get("progress", 0)
    j["elapsed"] = round(time.perf_counter() - j["_t0"], 1)
    j.update(extra)


def _run(job_id: str, pdf_path: str, rag):
    try:
        stem = Path(pdf_path).stem

        # 1) OCR con MinerU (subprocess en su propio venv). Genera <out>/<stem>/auto/<stem>.md
        _set(job_id, "ocr")
        os.makedirs(MINERU_OUT, exist_ok=True)
        # backend 'pipeline' (modelos ligeros): el 'auto'/VLM-vLLM no cabe junto al RAG en la GPU.
        proc = subprocess.run(
            [MINERU, "-p", pdf_path, "-o", MINERU_OUT, "-b", "pipeline"],
            check=False,
            capture_output=True,
            text=True,
            timeout=5400,
        )
        if proc.returncode != 0:
            raise RuntimeError((proc.stderr or proc.stdout or "MinerU falló")[-600:])

        md = os.path.join(MINERU_OUT, stem, "auto", f"{stem}.md")
        if not os.path.exists(md):
            cands = list(Path(MINERU_OUT, stem).rglob("*.md")) if Path(MINERU_OUT, stem).exists() else []
            if not cands:
                raise FileNotFoundError(f"MinerU no generó markdown para {stem}")
            md = str(cands[0])

        # 2) Chunking + 3) Embeddings + 4) Indexado (add_document hace chunk→embed→FAISS)
        _set(job_id, "chunking")
        _set(job_id, "embeddings")
        info = rag.add_document(md, nombre=stem)

        _set(job_id, "indexado", doc=info)
    except subprocess.TimeoutExpired:
        _set(job_id, "error", error="MinerU excedió el tiempo límite")
    except Exception as e:  # noqa: BLE001
        _set(job_id, "error", error=str(e)[-600:])


def start_ingest(pdf_path: str, rag) -> str:
    job_id = uuid.uuid4().hex[:12]
    JOBS[job_id] = {
        "job_id": job_id,
        "filename": os.path.basename(pdf_path),
        "fase": "recibido",
        "label": LABEL["recibido"],
        "progress": round(1 / len(FASES), 2),
        "doc": None,
        "error": None,
        "elapsed": 0.0,
        "_t0": time.perf_counter(),
    }
    threading.Thread(target=_run, args=(job_id, pdf_path, rag), daemon=True).start()
    return job_id


def job_status(job_id: str):
    j = JOBS.get(job_id)
    if not j:
        return None
    out = {k: v for k, v in j.items() if not k.startswith("_")}
    if j.get("fase") not in ("indexado", "error"):   # tiempo en vivo mientras procesa
        out["elapsed"] = round(time.perf_counter() - j["_t0"], 1)
    return out

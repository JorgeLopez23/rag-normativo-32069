"""
main.py — API FastAPI del Asistente Normativo rag-normativo-32069 (RAG + LangGraph).

Endpoints:
  GET  /api/health    → estado y modelo
  POST /api/ask       → consulta jurídica sobre el Reglamento (Q&A razonado + citas)
  POST /api/validate  → validación normativa de una sección de TDR

Arranque: carga el RAG una vez (~75s) y compila el grafo de LangGraph.
Ejecutar:  v/bin/python -m uvicorn main:app --host 0.0.0.0 --port 8000   (desde app/backend)
"""
import json
import os
import shutil
import time
from contextlib import asynccontextmanager
from typing import Annotated

import ingesta_portal as ingest  # alias: evita choque con dev/rag/ingest.py en sys.path
from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from graph import build_rag_graph
from pydantic import BaseModel
from rag_engine import DOC_NOMBRE, MD, MODEL, get_rag
from rag_full import PROMPT_TMPL

STATE: dict = {"rag": None, "graph": None, "ready": False}


@asynccontextmanager
async def lifespan(app: FastAPI):
    print("⏳ Cargando pipeline RAG (parent-article + nomic + reranker + Command A)...")
    t = time.perf_counter()
    rag = get_rag()
    STATE["rag"] = rag
    STATE["graph"] = build_rag_graph(rag)
    STATE["ready"] = True
    print(f"✅ RAG listo en {time.perf_counter() - t:.1f}s — API disponible.")
    yield


app = FastAPI(title="rag-normativo-32069 — Asistente Normativo RAG", version="1.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


class AskReq(BaseModel):
    question: str


class ValidateReq(BaseModel):
    section: str
    indication: str
    query: str | None = None


@app.get("/api/health")
def health():
    return {
        "status": "ok" if STATE["ready"] else "loading",
        "ready": STATE["ready"],
        "model": MODEL,
        "document": DOC_NOMBRE,
        "doc_file": os.path.basename(MD),
    }


@app.post("/api/ask")
def ask(req: AskReq):
    t = time.perf_counter()
    res = STATE["graph"].invoke({"mode": "ask", "question": req.question})
    return {
        "answer": res["answer"],
        "sources": res["sources"],
        "unsupported": res.get("unsupported", []),
        "elapsed": round(time.perf_counter() - t, 1),
    }


@app.post("/api/ask/stream")
def ask_stream(req: AskReq):
    """Igual que /api/ask pero con STREAMING (SSE): emite el texto conforme Command A lo
    genera y, al cerrar, un evento 'done' con las fuentes y el guardrail de citas."""
    rag = STATE["rag"]

    def gen():
        t0 = time.perf_counter()
        try:
            fuentes = rag.retrieve(req.question)
            ctx = "\n\n".join(f"[{i + 1}] {c}" for i, c in enumerate(fuentes))
            prompt = PROMPT_TMPL.format(context=ctx, question=req.question)
            acc = []
            for delta in rag.llm.chat_stream(prompt, max_tokens=800):
                acc.append(delta)
                yield f"data: {json.dumps({'type': 'delta', 'text': delta}, ensure_ascii=False)}\n\n"
            unsupported = rag.verificar_citas("".join(acc), fuentes)
            done = {
                "type": "done",
                "sources": fuentes,
                "unsupported": unsupported,
                "elapsed": round(time.perf_counter() - t0, 1),
            }
            yield f"data: {json.dumps(done, ensure_ascii=False)}\n\n"
        except Exception as e:  # noqa: BLE001
            yield f"data: {json.dumps({'type': 'error', 'message': str(e)})}\n\n"

    return StreamingResponse(
        gen(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.post("/api/validate")
def validate(req: ValidateReq):
    t = time.perf_counter()
    res = STATE["graph"].invoke({
        "mode": "validate",
        "section": req.section,
        "indication": req.indication,
        "query": req.query,
    })
    return {
        "verdict": res.get("verdict", "?"),
        "reason": res.get("reason", ""),
        "article": res.get("article", ""),
        "answer": res["answer"],
        "sources": res["sources"],
        "unsupported": res.get("unsupported", []),
        "elapsed": round(time.perf_counter() - t, 1),
    }


# ----------------------- Portal de carga / ingesta -----------------------

class PathReq(BaseModel):
    path: str


@app.get("/api/documents")
def documents():
    """Documentos indexados en el RAG (para el conteo del portal)."""
    rag = STATE["rag"]
    docs = rag.documents if rag else []
    return {"count": len(docs), "documents": docs}


@app.post("/api/ingest")
def ingest_upload(file: Annotated[UploadFile, File()]):
    """Sube un PDF y lanza su ingesta. Devuelve un job_id para seguir el progreso."""
    os.makedirs(ingest.UPLOADS, exist_ok=True)
    dest = os.path.join(ingest.UPLOADS, file.filename)
    with open(dest, "wb") as f:
        shutil.copyfileobj(file.file, f)
    return {"job_id": ingest.start_ingest(dest, STATE["rag"])}


@app.post("/api/ingest/path")
def ingest_path(req: PathReq):
    """Ingesta un PDF que ya está en disco (por ruta absoluta)."""
    if not os.path.exists(req.path):
        return {"error": f"No existe el archivo: {req.path}"}
    return {"job_id": ingest.start_ingest(req.path, STATE["rag"])}


@app.get("/api/ingest/{job_id}")
def ingest_status(job_id: str):
    """Estado/fase actual de un job de ingesta (para el polling del portal)."""
    return ingest.job_status(job_id) or {"error": "job no encontrado"}

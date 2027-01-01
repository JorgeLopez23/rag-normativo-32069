"""
graph.py — Orquestación del pipeline RAG con LangGraph (StateGraph).

Un único grafo con 3 nodos atómicos que reflejan el pipeline evaluado:

    START → retrieve → generate → guardrail → END

- retrieve : denso (FAISS/nomic) + re-ranking (bge-v2-m3), modo parent-article.
- generate : Command A (OCI) razona sobre el contexto. Dos modos:
      * "ask"      → Q&A jurídico (prompt razonador).
      * "validate" → validación normativa de una sección de TDR (CUMPLE/PARCIAL/NO CUMPLE).
- guardrail: verifica que cada "Artículo N" citado esté en los chunks recuperados
             (detecta citas inventadas).

El estado fluye entre nodos; cada nodo devuelve solo las claves que actualiza.
"""
import os
import re
import sys
from pathlib import Path
from typing import TypedDict

from langgraph.graph import END, START, StateGraph

_REPO_ROOT = Path(__file__).resolve().parent.parent.parent
_RAG_HOME = Path(os.environ.get("RAG_HOME", _REPO_ROOT / "core"))
sys.path.insert(0, str(_RAG_HOME / "rag"))
from rag_full import PROMPT_TMPL, PROMPT_VALIDACION


class RAGState(TypedDict, total=False):
    mode: str                  # "ask" | "validate"
    question: str              # modo ask
    section: str               # modo validate: lo redactado en el TDR
    indication: str            # modo validate: lo exigido por la DGA
    query: str | None       # query de retrieval opcional (override)
    sources: list[str]         # artículos recuperados
    answer: str                # texto generado por el LLM
    verdict: str               # modo validate: CUMPLE | PARCIAL | NO CUMPLE
    article: str               # modo validate: artículo citado
    reason: str                # modo validate: motivo
    unsupported: list[str]     # citas no respaldadas (guardrail)


def build_rag_graph(rag):
    """Compila el StateGraph enlazado a una instancia de RAG ya inicializada."""

    def n_retrieve(state: RAGState) -> RAGState:
        if state["mode"] == "validate":
            q = state.get("query") or state.get("indication") or state.get("section")
        else:
            q = state.get("query") or state.get("question")
        return {"sources": rag.retrieve(q)}

    def n_generate(state: RAGState) -> RAGState:
        ctx = "\n\n".join(f"[{i + 1}] {c}" for i, c in enumerate(state["sources"]))
        if state["mode"] == "validate":
            prompt = PROMPT_VALIDACION.format(
                indicacion=state["indication"], seccion=state["section"], context=ctx)
            text = rag._gen(prompt, max_tokens=400)
            mv = re.search(r"VEREDICTO:\s*(NO\s+CUMPLE|CUMPLE|PARCIAL)", text, re.IGNORECASE)
            ma = re.search(r"ART[ÍI]CULO:\s*(.+)", text, re.IGNORECASE)
            mm = re.search(r"MOTIVO:\s*(.+)", text, re.IGNORECASE)
            return {
                "answer": text,
                "verdict": re.sub(r"\s+", " ", mv.group(1)).upper() if mv else "?",
                "article": ma.group(1).strip() if ma else "",
                "reason": mm.group(1).strip() if mm else "",
            }
        prompt = PROMPT_TMPL.format(context=ctx, question=state["question"])
        return {"answer": rag._gen(prompt, max_tokens=800)}

    def n_guardrail(state: RAGState) -> RAGState:
        return {"unsupported": rag.verificar_citas(state["answer"], state["sources"])}

    g = StateGraph(RAGState)
    g.add_node("retrieve", n_retrieve)
    g.add_node("generate", n_generate)
    g.add_node("guardrail", n_guardrail)
    g.add_edge(START, "retrieve")
    g.add_edge("retrieve", "generate")
    g.add_edge("generate", "guardrail")
    g.add_edge("guardrail", END)
    return g.compile()

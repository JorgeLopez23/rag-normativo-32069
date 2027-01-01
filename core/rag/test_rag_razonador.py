"""
test_rag_razonador.py — Razonamiento jurídico con PROMPT RAZONADOR + llama3.2:3b.

Mismas 7 preguntas de caso. Mide si el cambio de prompt (inducir razonamiento) + LLM
distinto desbloquea el razonamiento que qwen-2B no lograba. Incluye guardrail de citas.

Ejecutar:  python rag/test_rag_razonador.py
"""
import json, os, sys, time
from pathlib import Path
sys.path.insert(0, "rag")
from rag_full import RAG
from test_rag_complejo import PREGUNTAS

_DOCS_DIR = Path(os.environ.get("RAG_DOCS_DIR", Path(__file__).resolve().parent.parent.parent / "data" / "docs"))
MD = os.environ.get("RAG_BASE_MD", str(_DOCS_DIR / "test_avanzado" / "2364207-1" / "auto" / "2364207-1.md"))
OUT = str(_DOCS_DIR / "test_avanzado" / "resultados_qa_razonador.json")
LLM = "llama3.2:3b"


def main():
    rag = RAG(MD, llm_model=LLM)
    print(f"\nLLM: {LLM} + prompt razonador · {len(PREGUNTAS)} preguntas\n")
    resultados = []
    for q, correcta in PREGUNTAS:
        t = time.perf_counter()
        resp, fuentes, citas = rag.ask(q)
        dt = time.perf_counter() - t
        resultados.append({"escenario": q, "correcta": correcta, "respuesta": resp,
                           "citas_no_respaldadas": citas, "tiempo_s": round(dt, 1)})
        print(f"❓ {q[:80]}...")
        print(f"   🤖 {resp[:350]}")
        print(f"   🛡️ citas no respaldadas: {citas if citas else 'ninguna ✅'}")
        print(f"   ✓ correcta: {correcta[:100]}")
        print(f"   ⏱️ {dt:.1f}s\n")
    json.dump(resultados, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(f"Guardado en: {OUT}")


if __name__ == "__main__":
    main()

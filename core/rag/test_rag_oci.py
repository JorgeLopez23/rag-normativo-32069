"""
test_rag_oci.py — Razonamiento jurídico con OCI Command A (cohere.command-a-03-2025).

Mismos 7 escenarios de caso, MISMO retrieval (parent-article + reranker), pero el
generador es Command A en OCI Generative AI en vez del llama3.2:3b local. Mide si el
LLM grande rompe el techo que tenía el modelo de 3B (era el cuello de botella real).

Ejecutar:  v/bin/python rag/test_rag_oci.py
"""
import json, os, sys, time
from pathlib import Path
sys.path.insert(0, "rag")
from rag_full import RAG
from test_rag_complejo import PREGUNTAS

_DOCS_DIR = Path(os.environ.get("RAG_DOCS_DIR", Path(__file__).resolve().parent.parent.parent / "data" / "docs"))
MD = os.environ.get("RAG_BASE_MD", str(_DOCS_DIR / "test_avanzado" / "2364207-1" / "auto" / "2364207-1.md"))
OUT = str(_DOCS_DIR / "test_avanzado" / "resultados_qa_oci_commanda.json")


def main():
    rag = RAG(MD, chunking="parent", backend="oci")
    print(f"\nLLM: OCI Command A + parent-article · {len(PREGUNTAS)} preguntas\n")
    resultados = []
    for q, correcta in PREGUNTAS:
        t = time.perf_counter()
        resp, fuentes, citas = rag.ask(q)
        dt = time.perf_counter() - t
        resultados.append({"escenario": q, "correcta": correcta, "respuesta": resp,
                           "citas_no_respaldadas": citas, "tiempo_s": round(dt, 1)})
        print(f"❓ {q[:80]}...")
        print(f"   🤖 {resp[:400]}")
        print(f"   🛡️ citas no respaldadas: {citas if citas else 'ninguna ✅'}")
        print(f"   ✓ correcta: {correcta[:110]}")
        print(f"   ⏱️ {dt:.1f}s\n")
    json.dump(resultados, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(f"Guardado en: {OUT}")


if __name__ == "__main__":
    main()

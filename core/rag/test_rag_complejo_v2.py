"""
test_rag_complejo_v2.py — Razonamiento jurídico CON query rewriting + guardrail de citas.

Compara, por pregunta: respuesta SIN rewrite vs CON rewrite, y reporta las citas de
'Artículo N' NO respaldadas por el contexto (guardrail anti-invención).

Ejecutar:  python rag/test_rag_complejo_v2.py
"""
import json, os, sys, time
from pathlib import Path
sys.path.insert(0, "rag")
from rag_full import RAG
from test_rag_complejo import PREGUNTAS

_DOCS_DIR = Path(os.environ.get("RAG_DOCS_DIR", Path(__file__).resolve().parent.parent.parent / "data" / "docs"))
MD = os.environ.get("RAG_BASE_MD", str(_DOCS_DIR / "test_avanzado" / "2364207-1" / "auto" / "2364207-1.md"))
OUT = str(_DOCS_DIR / "test_avanzado" / "resultados_qa_complejo_v2.json")


def main():
    rag = RAG(MD)
    print(f"\nComparando SIN vs CON query rewriting ({len(PREGUNTAS)} preguntas)...\n")
    resultados = []
    for q, correcta in PREGUNTAS:
        r0, _, c0 = rag.ask(q, rewrite=False)
        rw = rag.reescribir(q)
        r1, fuentes1, c1 = rag.ask(q, rewrite=True)
        resultados.append({
            "escenario": q, "correcta": correcta,
            "sin_rewrite": r0, "con_rewrite": r1,
            "query_reescrita": rw,
            "citas_no_respaldadas_con_rewrite": c1,
        })
        print(f"❓ {q[:80]}...")
        print(f"   🔎 reescrita: {rw[:110]}")
        print(f"   SIN rewrite: {r0[:130]}")
        print(f"   CON rewrite: {r1[:200]}")
        print(f"   🛡️ guardrail (citas no respaldadas): {c1 if c1 else 'ninguna ✅'}")
        print(f"   ✓ correcta: {correcta[:90]}\n")
    json.dump(resultados, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(f"Guardado en: {OUT}")


if __name__ == "__main__":
    main()

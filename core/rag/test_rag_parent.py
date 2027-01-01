"""
test_rag_parent.py — Razonamiento jurídico con PARENT-ARTICLE retrieval + llama3.2:3b.

Síntesis "paso 1": se EMBEBEN hijos pequeños (numerales/párrafos con encabezado del
artículo → precisión de recuperación), pero al recuperar se devuelve el ARTÍCULO
COMPLETO (padre → contexto íntegro para razonar). Objetivo: resolver la #1 (comprador
básico, Art 16.3) que el jerárquico fino perdía, MANTENIENDO 0 citas inventadas.

Mismas 7 preguntas. Mismo LLM (llama3.2:3b) y prompt razonador. NO se conecta al tdr.

Ejecutar:  python -u rag/test_rag_parent.py
"""
import json, os, sys, time
from pathlib import Path
sys.path.insert(0, "rag")
from rag_full import RAG
from test_rag_complejo import PREGUNTAS

_DOCS_DIR = Path(os.environ.get("RAG_DOCS_DIR", Path(__file__).resolve().parent.parent.parent / "data" / "docs"))
MD = os.environ.get("RAG_BASE_MD", str(_DOCS_DIR / "test_avanzado" / "2364207-1" / "auto" / "2364207-1.md"))
OUT = str(_DOCS_DIR / "test_avanzado" / "resultados_qa_parent.json")
LLM = "llama3.2:3b"


def main():
    rag = RAG(MD, llm_model=LLM, chunking="parent")
    print(f"\nLLM: {LLM} + prompt razonador + PARENT-ARTICLE · {len(PREGUNTAS)} preguntas\n")
    resultados = []
    for q, correcta in PREGUNTAS:
        t = time.perf_counter()
        resp, fuentes, citas = rag.ask(q)
        dt = time.perf_counter() - t
        # qué artículos-padre llegaron como contexto (primera línea de cada fuente)
        arts = [f.splitlines()[1] if "\n" in f else f[:60] for f in fuentes]
        resultados.append({"escenario": q, "correcta": correcta, "respuesta": resp,
                           "articulos_recuperados": arts,
                           "citas_no_respaldadas": citas, "tiempo_s": round(dt, 1)})
        print(f"❓ {q[:80]}...")
        print(f"   🤖 {resp[:350]}")
        print(f"   📚 padres: {', '.join(a[:35] for a in arts)}")
        print(f"   🛡️ citas no respaldadas: {citas if citas else 'ninguna ✅'}")
        print(f"   ✓ correcta: {correcta[:100]}")
        print(f"   ⏱️ {dt:.1f}s\n")
    json.dump(resultados, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(f"Guardado en: {OUT}")


if __name__ == "__main__":
    main()

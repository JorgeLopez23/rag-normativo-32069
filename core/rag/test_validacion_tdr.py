"""
test_validacion_tdr.py — Prototipo 2: Validación Normativa de secciones de TDR.

Flujo que pediste: cada sección de un TDR tiene una INDICACIÓN (lo que la DGA exige que
cumpla). Se manda como CONTEXTO PREVIO al RAG junto con lo REDACTADO; el agente recupera
los artículos del Reglamento Ley 32069 y determina si la sección cumple la ley.

Generador: OCI Command A (rompe el techo del 3B). Retrieval: parent-article + reranker.
Ejecutar:  v/bin/python rag/test_validacion_tdr.py
"""
import json, os, sys, time
from pathlib import Path
sys.path.insert(0, "rag")
from rag_full import RAG

_DOCS_DIR = Path(os.environ.get("RAG_DOCS_DIR", Path(__file__).resolve().parent.parent.parent / "data" / "docs"))
MD = os.environ.get("RAG_BASE_MD", str(_DOCS_DIR / "test_avanzado" / "2364207-1" / "auto" / "2364207-1.md"))
OUT = str(_DOCS_DIR / "test_avanzado" / "resultados_validacion_tdr.json")

# (indicación DGA, sección redactada del TDR, veredicto esperado, regla de referencia)
CASOS = [
    ("El perfil de los integrantes del comité de selección debe exigir certificación de "
     "comprador público de nivel intermedio o avanzado.",
     "Perfil del comité de selección: los integrantes contarán con certificación de comprador "
     "público de nivel BÁSICO como mínimo, acreditada por el OECE.",
     "NO CUMPLE", "Art 16.3 (básico no califica para integrar comité)"),

    ("Debe exigirse garantía de fiel cumplimiento como requisito indispensable para el "
     "perfeccionamiento del contrato.",
     "El postor adjudicatario presentará garantía de fiel cumplimiento equivalente al 10% del "
     "monto del contrato, como condición indispensable para su perfeccionamiento.",
     "CUMPLE", "Garantía fiel cumplimiento indispensable (Art 88/113)"),

    ("La cláusula de penalidades debe respetar el tope máximo del 10% del monto vigente del "
     "contrato para la suma de penalidades por mora y otras penalidades.",
     "Penalidades: por mora y por otras penalidades podrán acumularse sin límite, pudiendo "
     "alcanzar hasta el 20% del monto del contrato vigente.",
     "NO CUMPLE", "Art 119 (tope 10%)"),
]


def main():
    rag = RAG(MD, chunking="parent", backend="oci")
    print(f"\nValidación Normativa de TDR · Command A + parent-article · {len(CASOS)} secciones\n")
    aciertos, resultados = 0, []
    for indicacion, seccion, esperado, regla in CASOS:
        t = time.perf_counter()
        r = rag.validar(seccion, indicacion)
        dt = time.perf_counter() - t
        ok = r["veredicto"] == esperado
        aciertos += ok
        resultados.append({"indicacion": indicacion, "seccion": seccion,
                           "esperado": esperado, "veredicto": r["veredicto"],
                           "acierto": ok, "regla_ref": regla,
                           "texto": r["texto"], "citas_no_respaldadas": r["citas_no_respaldadas"],
                           "tiempo_s": round(dt, 1)})
        print(f"📄 Sección: {seccion[:70]}...")
        print(f"   📌 Indicación DGA: {indicacion[:70]}...")
        print(f"   🤖 {r['texto'][:300]}")
        print(f"   🛡️ citas no respaldadas: {r['citas_no_respaldadas'] or 'ninguna ✅'}")
        print(f"   {'✅' if ok else '❌'} veredicto={r['veredicto']} | esperado={esperado} | ref={regla}")
        print(f"   ⏱️ {dt:.1f}s\n")
    json.dump(resultados, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(f"Aciertos: {aciertos}/{len(CASOS)}  →  {OUT}")


if __name__ == "__main__":
    main()

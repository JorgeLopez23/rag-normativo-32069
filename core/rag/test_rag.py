"""
test_rag.py — Test end-to-end del RAG sobre el reglamento completo (196 págs).

Ejecuta un set de preguntas variadas por el pipeline ganador y guarda las respuestas
+ la fuente top, para evaluar la calidad de las respuestas.

Ejecutar:  python rag/test_rag.py
"""
import json, os, sys, time
from pathlib import Path
sys.path.insert(0, "rag")
from rag_full import RAG

_DOCS_DIR = Path(os.environ.get("RAG_DOCS_DIR", Path(__file__).resolve().parent.parent.parent / "data" / "docs"))
MD = os.environ.get("RAG_BASE_MD", str(_DOCS_DIR / "test_avanzado" / "2364207-1" / "auto" / "2364207-1.md"))
OUT = str(_DOCS_DIR / "test_avanzado" / "resultados_qa.json")

# Preguntas con su respuesta esperada (ground truth, verificado en el documento)
PREGUNTAS = [
    ("¿Qué significa la sigla DGA?", "Dirección General de Abastecimiento del Min. de Economía y Finanzas"),
    ("¿Qué significa el acrónimo OECE?", "Organismo Especializado para las Contrataciones Públicas Eficientes"),
    ("¿Qué significa SEACE?", "Sistema Electrónico de Contrataciones del Estado"),
    ("¿Qué es la JPRD?", "Junta de Prevención y Resolución de Disputas"),
    ("¿Cuáles son las funciones de la JPRD?", "Art 350: asistir en prevención de desacuerdos, opinión consultiva, decisiones vinculantes"),
    ("¿Quién refrenda el Decreto Supremo del reglamento?", "Art 3: el Ministro de Economía y Finanzas"),
    ("¿Cuáles son las herramientas de las consultas al mercado?", "Art 50: Escrita y Reuniones (uno a muchos / uno a uno)"),
    ("¿Quién evalúa la Compra Pública de Innovación (CPI)?", "Art 250: un jurado de expertos"),
    ("¿Cómo se amortiza el adelanto directo en obras?", "Art 180: descuentos proporcionales en cada valorización"),
    ("¿Cuál es el objeto del Reglamento?", "Art 1: establecer procedimientos/requisitos/condiciones de la Ley 32069"),
    # TRAMPA: respuesta NO está en el documento → debe decir 'No está en el documento'
    ("¿Cuál es el presupuesto anual del Ministerio de Economía para el año 2027?", "[TRAMPA] no está en el documento"),
]


def main():
    rag = RAG(MD)
    print(f"\nEjecutando {len(PREGUNTAS)} preguntas...\n")
    resultados = []
    for q, gt in PREGUNTAS:
        t = time.perf_counter()
        resp, fuentes = rag.ask(q)
        dt = time.perf_counter() - t
        resultados.append({
            "pregunta": q, "esperado": gt, "respuesta": resp,
            "tiempo_s": round(dt, 1), "fuente_top": fuentes[0][:250],
        })
        print(f"❓ {q}")
        print(f"   🤖 {resp[:300]}")
        print(f"   ✓ esperado: {gt}")
        print(f"   ⏱️ {dt:.1f}s\n")
    json.dump(resultados, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(f"Resultados guardados en: {OUT}")


if __name__ == "__main__":
    main()

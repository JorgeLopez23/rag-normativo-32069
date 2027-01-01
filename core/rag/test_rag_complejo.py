"""
test_rag_complejo.py — Test de RAZONAMIENTO JURÍDICO (no extracción literal).

Preguntas tipo CASO/ESCENARIO: el LLM debe recuperar la regla aplicable y APLICARLA
al escenario (responder SÍ/NO + justificación con el artículo). Mucho más exigente.

Ejecutar:  python rag/test_rag_complejo.py
"""
import json, os, sys, time
from pathlib import Path
sys.path.insert(0, "rag")
from rag_full import RAG

_DOCS_DIR = Path(os.environ.get("RAG_DOCS_DIR", Path(__file__).resolve().parent.parent.parent / "data" / "docs"))
MD = os.environ.get("RAG_BASE_MD", str(_DOCS_DIR / "test_avanzado" / "2364207-1" / "auto" / "2364207-1.md"))
OUT = str(_DOCS_DIR / "test_avanzado" / "resultados_qa_complejo.json")

# (escenario, respuesta jurídicamente correcta esperada)
PREGUNTAS = [
    ("Un comprador público con certificación de nivel BÁSICO es designado para integrar un "
     "comité de selección. ¿Es válido según el reglamento? Justifica con el artículo.",
     "NO es válido. Art 16.3: para integrar un comité o ser oficial de compra se requiere "
     "certificación de nivel INTERMEDIO o AVANZADO; el básico no califica."),

    ("Una entidad quiere contratar directamente, bajo la modalidad de contratación entre "
     "entidades, con otra que es una empresa del Estado que realiza actividad empresarial "
     "habitual. ¿Procede? Justifica.",
     "NO procede. Art 100.a: en la contratación entre entidades, la que actúa como proveedor "
     "NO debe ser empresa del Estado ni realizar actividad empresarial habitual."),

    ("Un proveedor suscribió 3 contratos del mismo objeto en los últimos 12 meses. Para la "
     "contratación directa entre entidades, ¿se le considera con actividad empresarial habitual?",
     "SÍ. Art 100.a: se considera habitual suscribir MÁS DE DOS contratos del objeto en los "
     "últimos 12 meses. 3 > 2 → es habitual."),

    ("En un contrato vigente por S/ 100,000, ¿cuál es el monto máximo total que se puede "
     "aplicar al contratista por penalidades (mora y otras)?",
     "S/ 10,000 (el 10%). La suma de penalidades por mora y otras no debe exceder el 10% del "
     "monto vigente del contrato."),

    ("El postor ganador de la buena pro se niega a entregar la garantía de fiel cumplimiento. "
     "¿Puede perfeccionarse el contrato igualmente?",
     "NO. La garantía de fiel cumplimiento es requisito INDISPENSABLE para perfeccionar el "
     "contrato; sin ella no se perfecciona."),

    ("Una persona sin título profesional técnico ni grado de bachiller universitario aspira a "
     "ser comprador público. ¿Cumple el requisito mínimo del reglamento?",
     "NO. Art 16.1: los compradores públicos cuentan COMO MÍNIMO con título profesional técnico "
     "o bachiller universitario."),

    # TRAMPA de razonamiento: requiere un dato/criterio que NO está en el reglamento
    ("Según este reglamento, ¿cuál es la tasa de interés moratorio mensual exacta que aplica el "
     "BCRP para deudas tributarias en 2026?",
     "[TRAMPA] No está en el reglamento (es materia tributaria del BCRP/SUNAT, ajena a esta norma)."),
]


def main():
    rag = RAG(MD)
    print(f"\nEjecutando {len(PREGUNTAS)} preguntas de RAZONAMIENTO...\n")
    resultados = []
    for q, correcta in PREGUNTAS:
        t = time.perf_counter()
        resp, fuentes = rag.ask(q)
        dt = time.perf_counter() - t
        resultados.append({"escenario": q, "correcta": correcta, "respuesta_rag": resp,
                           "tiempo_s": round(dt, 1)})
        print(f"❓ {q[:90]}...")
        print(f"   🤖 {resp[:400]}")
        print(f"   ✓ correcta: {correcta[:120]}")
        print(f"   ⏱️ {dt:.1f}s\n")
    json.dump(resultados, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(f"Guardado en: {OUT}")


if __name__ == "__main__":
    main()

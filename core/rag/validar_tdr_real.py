"""
validar_tdr_real.py — Siguiente nivel: validar un TDR REAL contra el Reglamento Ley 32069.

Toma un TDR real (estructura impuesta por la DGA), lo parsea por secciones, selecciona 3
secciones importantes y valida cada una contra nuestro RAG (parent-article + Command A):
por cada sección se manda la INDICACIÓN (lo que la DGA/normativa exige) + lo REDACTADO como
contexto previo; el RAG recupera el artículo del Reglamento y dicta CUMPLE/NO CUMPLE/PARCIAL.

Ejecutar:  v/bin/python rag/validar_tdr_real.py
"""
import json, os, re, sys, time
from pathlib import Path
sys.path.insert(0, "rag")
from rag_full import RAG

_DOCS_DIR = Path(os.environ.get("RAG_DOCS_DIR", Path(__file__).resolve().parent.parent.parent / "data" / "docs"))
MD = os.environ.get("RAG_BASE_MD", str(_DOCS_DIR / "test_avanzado" / "2364207-1" / "auto" / "2364207-1.md"))
TDR = os.environ.get("RAG_TDR_PATH", str(_DOCS_DIR / "tdr" / "tdr_coffee_break_capacitacion_salud.txt"))
OUT = str(_DOCS_DIR / "test_avanzado" / "resultados_validacion_tdr_real.json")


def parse_tdr(texto):
    """Parsea el TDR por títulos romanos en línea propia (estructura DGA)."""
    pat = re.compile(r'^([IVXL]{1,6})\.\s+(.+)$', re.M)
    ms = list(pat.finditer(texto))
    secs = {}
    for i, m in enumerate(ms):
        fin = ms[i + 1].start() if i + 1 < len(ms) else len(texto)
        secs[m.group(1)] = (m.group(2).strip(), texto[m.end():fin].strip())
    return secs


# Secciones a validar: (clave romana, indicación DGA, query de retrieval dirigida)
A_VALIDAR = [
    ("X",
     "La sección de conformidad debe identificar al órgano o responsable que la otorga y fijar "
     "el plazo para emitirla y, de haber observaciones, el plazo de subsanación, dentro de los "
     "plazos máximos que el Reglamento fija para la recepción y conformidad de la prestación.",
     "recepción y conformidad de la prestación plazo para otorgar conformidad subsanación de observaciones días"),

    ("XVII",
     "La penalidad por mora debe aplicarse por retraso injustificado en la ejecución y "
     "calcularse conforme a la fórmula establecida en el Reglamento (en función del monto y "
     "plazo vigentes), sujeta al tope máximo legal de penalidades.",
     "penalidad por mora fórmula de cálculo monto vigente plazo retraso en la ejecución prestación"),

    ("XVIII",
     "Las otras penalidades deben estar objetivamente tipificadas (supuesto, penalidad y forma "
     "de verificación). La SUMA de TODAS las penalidades —por mora y otras penalidades— no debe "
     "superar el tope máximo del monto del contrato que fija el Reglamento.",
     "tope máximo penalidades suma de penalidad por mora y otras penalidades diez por ciento monto del contrato"),
]


def main():
    secs = parse_tdr(open(TDR, encoding="utf-8").read())
    print(f"TDR parseado: {len(secs)} secciones DGA → {', '.join(secs.keys())}\n")
    t0 = time.perf_counter()
    rag = RAG(MD, chunking="parent", backend="oci")
    t_init = time.perf_counter() - t0
    print(f"⏱️ init RAG (import + embeddings + reranker): {t_init:.1f}s\n")
    resultados = []
    for clave, indicacion, query in A_VALIDAR:
        titulo, contenido = secs[clave]
        t = time.perf_counter()
        r = rag.validar(contenido, indicacion, query=query)
        dt = time.perf_counter() - t
        resultados.append({"seccion": f"{clave}. {titulo}", "indicacion_dga": indicacion,
                           "redactado": contenido, "veredicto": r["veredicto"],
                           "texto": r["texto"], "citas_no_respaldadas": r["citas_no_respaldadas"],
                           "tiempo_s": round(dt, 1)})
        print(f"{'='*78}\n📄 Sección {clave}. {titulo}")
        print(f"📌 Indicación DGA: {indicacion[:90]}...")
        print(f"📝 Redactado (extracto): {contenido[:120].replace(chr(10),' ')}...")
        print(f"\n🤖 {r['texto']}")
        print(f"🛡️ citas no respaldadas: {r['citas_no_respaldadas'] or 'ninguna ✅'}")
        print(f"⏱️ {dt:.1f}s\n")
    json.dump(resultados, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(f"\n{'='*78}\n⏱️ RESUMEN DE TIEMPOS")
    print(f"   init RAG: {t_init:.1f}s")
    suma = 0.0
    for r in resultados:
        print(f"   {r['seccion'][:40]:40s} {r['veredicto']:10s} {r['tiempo_s']:.1f}s")
        suma += r['tiempo_s']
    print(f"   {'validación (3 secciones)':40s} {'':10s} {suma:.1f}s")
    print(f"   {'TOTAL (init + validación)':40s} {'':10s} {t_init + suma:.1f}s")
    print(f"\nGuardado en: {OUT}")


if __name__ == "__main__":
    main()

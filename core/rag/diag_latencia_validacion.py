"""
diag_latencia_validacion.py — Desglosa la latencia de cada validación: retrieve vs LLM,
y el TAMAÑO del contexto recuperado. Confirma si la cola larga es por contexto grande
(parent-article devuelve artículos completos, que para penalidades son enormes).

Ejecutar:  v/bin/python rag/diag_latencia_validacion.py
"""
import sys, time
sys.path.insert(0, "rag")
from rag_full import RAG, PROMPT_VALIDACION
from validar_tdr_real import parse_tdr, A_VALIDAR, TDR, MD


def main():
    secs = parse_tdr(open(TDR, encoding="utf-8").read())
    rag = RAG(MD, chunking="parent", backend="oci")
    print(f"\n{'sec':6s}{'retrieve':>10s}{'ctx_chars':>11s}{'~tokens':>9s}{'LLM':>8s}{'out':>7s}")
    for clave, indicacion, query in A_VALIDAR:
        _, contenido = secs[clave]
        t = time.perf_counter()
        fuentes = rag.retrieve(query)
        t_ret = time.perf_counter() - t
        contexto = "\n\n".join(f"[{i+1}] {c}" for i, c in enumerate(fuentes))
        prompt_text = PROMPT_VALIDACION.format(
            indicacion=indicacion, seccion=contenido, context=contexto)
        t = time.perf_counter()
        resp = rag._gen(prompt_text, max_tokens=400)
        t_llm = time.perf_counter() - t
        print(f"{clave:6s}{t_ret:9.1f}s{len(contexto):11d}{len(prompt_text)//4:9d}"
              f"{t_llm:7.1f}s{len(resp):7d}")
    print("\n→ Si LLM crece con ctx_chars y retrieve es ~constante, la demora es el PREFILL "
          "del contexto grande (artículos-padre completos), no el endpoint ni el retrieval.")


if __name__ == "__main__":
    main()

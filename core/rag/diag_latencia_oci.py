"""
diag_latencia_oci.py — ¿Dónde está la demora? Aísla la latencia PURA de OCI Command A.

No carga el RAG (ni torch ni reranker): solo el cliente OCI. Hace N llamadas IDÉNTICAS
para ver si la latencia es estable o bimodal (5s vs 35s). Si con el mismo prompt la latencia
salta, la demora es del endpoint on-demand (cola/scheduling), no de nuestro código.

Ejecutar:  v/bin/python rag/diag_latencia_oci.py
"""
import sys, time
sys.path.insert(0, "rag")
from oci_genai import OCIGenAI

PROMPT = ("Eres un validador jurídico. Responde en 3 líneas (VEREDICTO/MOTIVO/ARTÍCULO) si una "
          "sección que fija un plazo de conformidad de 7 días hábiles cumple un reglamento que "
          "permite hasta 10 días hábiles. Justifica brevemente.")
N = 8


def main():
    llm = OCIGenAI()
    print(f"Latencia pura de OCI Command A · {N} llamadas idénticas (max_tokens=150)\n")
    tiempos = []
    for i in range(N):
        t = time.perf_counter()
        out = llm.chat(PROMPT, max_tokens=150)
        dt = time.perf_counter() - t
        tiempos.append(dt)
        marca = "  ← COLA LARGA" if dt > 15 else ""
        print(f"  #{i+1}: {dt:6.1f}s  ({len(out)} chars){marca}")
    tiempos.sort()
    n = len(tiempos)
    mediana = tiempos[n // 2]
    print(f"\n  min={tiempos[0]:.1f}s  mediana={mediana:.1f}s  max={tiempos[-1]:.1f}s  "
          f"media={sum(tiempos)/n:.1f}s")
    lentas = [t for t in tiempos if t > 15]
    print(f"  llamadas >15s: {len(lentas)}/{n}  → {'BIMODAL (cola del endpoint)' if lentas else 'estable'}")


if __name__ == "__main__":
    main()

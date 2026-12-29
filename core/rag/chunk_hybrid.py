"""
chunk_hybrid.py — Retrieval HÍBRIDO (denso + BM25) sobre la estrategia ganadora.

Compara, con las mismas 12 preguntas (hit@k / MRR):
  • Denso solo (nomic + FAISS)   — busca por significado
  • BM25 solo (léxico)           — busca por coincidencia exacta de términos
  • Híbrido (denso + BM25, RRF)  — fusión por Reciprocal Rank Fusion

Base de chunks: estrategia ganadora 'Tablas-intactas'.

Ejecutar:  python rag/chunk_hybrid.py
"""
import sys
sys.path.insert(0, "rag")

from langchain_ollama import OllamaEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_community.retrievers import BM25Retriever

from chunk_bench import cargar_docs, chunk_tablas_intactas
from chunk_retrieval import PREGUNTAS

OLLAMA = "http://localhost:11434"
EMBED = "nomic-embed-text-v2-moe:latest"
K = 5
POOL = 10          # candidatos por retriever antes de fusionar
RRF_K = 60         # constante de Reciprocal Rank Fusion


def rrf(lista_rankings):
    """Fusiona varias listas ordenadas (de textos) con Reciprocal Rank Fusion."""
    scores = {}
    for ranking in lista_rankings:
        for rank, txt in enumerate(ranking):
            scores[txt] = scores.get(txt, 0.0) + 1.0 / (RRF_K + rank + 1)
    return sorted(scores, key=scores.get, reverse=True)


def evaluar(rank_fn):
    """rank_fn(pregunta) -> lista de textos ordenada. Devuelve métricas + fallos."""
    h1 = h3 = h5 = 0; rr = 0.0; fallos = []
    for p in PREGUNTAS:
        res = rank_fn(p["q"])[:K]
        rank = next((i + 1 for i, t in enumerate(res)
                     if p["gt"].lower() in t.lower()), None)
        if rank:
            h1 += rank <= 1; h3 += rank <= 3; h5 += rank <= 5; rr += 1.0 / rank
        else:
            fallos.append(p["gt"])
    n = len(PREGUNTAS)
    return (h1 / n, h3 / n, h5 / n, rr / n), fallos


def main():
    emb = OllamaEmbeddings(model=EMBED, base_url=OLLAMA)
    docs = cargar_docs()
    chunks = []
    for texto in docs.values():
        chunks += chunk_tablas_intactas(texto)
    print(f"Base: {len(chunks)} chunks (Tablas-intactas)\n")

    vs = FAISS.from_texts(chunks, emb)
    bm25 = BM25Retriever.from_texts(chunks); bm25.k = POOL

    def r_denso(q):
        return [d.page_content for d in vs.similarity_search(q, k=POOL)]

    def r_bm25(q):
        return [d.page_content for d in bm25.invoke(q)]

    def r_hibrido(q):
        return rrf([r_denso(q), r_bm25(q)])

    print(f"{'retriever':<18}{'hit@1':>8}{'hit@3':>8}{'hit@5':>8}{'MRR':>8}")
    print("-" * 50)
    for nombre, fn in [("Denso (nomic)", r_denso), ("BM25 (léxico)", r_bm25), ("HÍBRIDO (RRF)", r_hibrido)]:
        m, fallos = evaluar(fn)
        print(f"{nombre:<18}{m[0]:>8.2f}{m[1]:>8.2f}{m[2]:>8.2f}{m[3]:>8.3f}")
        if fallos:
            print(f"  └─ no recuperó: {fallos}")


if __name__ == "__main__":
    main()

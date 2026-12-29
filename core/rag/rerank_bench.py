"""
rerank_bench.py — Re-ranking con cross-encoder (la técnica de retrieval pendiente).

Pipeline:
  1. Denso (nomic+FAISS) recupera POOL candidatos (rápido, impreciso)
  2. Cross-encoder (bge-reranker-v2-m3) lee cada par (pregunta, chunk) y re-ordena (preciso)
  3. Top-5 re-ordenado

Compara: Denso solo  vs  Denso + Re-rank. Chunking fijo (Tablas-intactas).

Ejecutar:  python rag/rerank_bench.py
"""
import sys
sys.path.insert(0, "rag")

from langchain_ollama import OllamaEmbeddings
from langchain_community.vectorstores import FAISS
from sentence_transformers import CrossEncoder

from chunk_bench import cargar_docs, chunk_tablas_intactas
from chunk_retrieval import PREGUNTAS

OLLAMA = "http://localhost:11434"
EMBED = "nomic-embed-text-v2-moe:latest"
RERANKER = "BAAI/bge-reranker-v2-m3"   # cross-encoder multilingüe (bueno en español)
K = 5
POOL = 20                              # candidatos que pasa el denso al re-ranker


def evaluar(rank_fn):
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
    for t in docs.values():
        chunks += chunk_tablas_intactas(t)
    vs = FAISS.from_texts(chunks, emb)
    print(f"Chunking fijo: {len(chunks)} chunks | cargando re-ranker {RERANKER}...")
    reranker = CrossEncoder(RERANKER, device="cuda")
    print("Re-ranker listo.\n")

    def r_denso(q):
        return [d.page_content for d in vs.similarity_search(q, k=K)]

    def r_rerank(q):
        cands = [d.page_content for d in vs.similarity_search(q, k=POOL)]
        scores = reranker.predict([[q, c] for c in cands])
        return [c for _, c in sorted(zip(scores, cands), key=lambda x: x[0], reverse=True)]

    print(f"{'técnica':<22}{'hit@1':>8}{'hit@3':>8}{'hit@5':>8}{'MRR':>8}")
    print("-" * 54)
    for nombre, fn in [("Denso (baseline)", r_denso), ("Denso + Re-rank", r_rerank)]:
        m, fallos = evaluar(fn)
        print(f"{nombre:<22}{m[0]:>8.2f}{m[1]:>8.2f}{m[2]:>8.2f}{m[3]:>8.3f}")
        if fallos:
            print(f"  └─ no recuperó: {fallos}")


if __name__ == "__main__":
    main()

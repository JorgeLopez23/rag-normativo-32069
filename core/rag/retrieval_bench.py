"""
retrieval_bench.py — Evaluación de TÉCNICAS DE RETRIEVAL (chunking fijo).

Instrumento constante: chunking 'Tablas-intactas' + nomic + 12 preguntas (hit@k / MRR).
Lo que varía aquí es la TÉCNICA DE BÚSQUEDA:
  Denso · BM25 · Híbrido RRF · Híbrido ponderado · MMR · Multi-query · HyDE

Ejecutar:  python rag/retrieval_bench.py
"""
import sys
sys.path.insert(0, "rag")

from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_community.vectorstores import FAISS
from langchain_community.retrievers import BM25Retriever

from chunk_bench import cargar_docs, chunk_tablas_intactas
from chunk_retrieval import PREGUNTAS

OLLAMA = "http://localhost:11434"
EMBED = "nomic-embed-text-v2-moe:latest"
LLM = "qwen3.5:2b"
K = 5
POOL = 10
RRF_K = 60


def rrf(rankings, weights=None):
    weights = weights or [1.0] * len(rankings)
    scores = {}
    for ranking, w in zip(rankings, weights):
        for rank, txt in enumerate(ranking):
            scores[txt] = scores.get(txt, 0.0) + w / (RRF_K + rank + 1)
    return sorted(scores, key=scores.get, reverse=True)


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
    llm = ChatOllama(model=LLM, base_url=OLLAMA, temperature=0, reasoning=False)
    docs = cargar_docs()
    chunks = []
    for t in docs.values():
        chunks += chunk_tablas_intactas(t)
    print(f"Chunking fijo: {len(chunks)} chunks (Tablas-intactas)\n")

    vs = FAISS.from_texts(chunks, emb)
    bm25 = BM25Retriever.from_texts(chunks); bm25.k = POOL

    def r_denso(q):
        return [d.page_content for d in vs.similarity_search(q, k=POOL)]

    def r_bm25(q):
        return [d.page_content for d in bm25.invoke(q)]

    def r_hibrido(q):
        return rrf([r_denso(q), r_bm25(q)])

    def r_hibrido_pond(q):
        return rrf([r_denso(q), r_bm25(q)], weights=[0.8, 0.2])

    def r_mmr(q):
        return [d.page_content for d in vs.max_marginal_relevance_search(q, k=K, fetch_k=POOL)]

    def r_multiquery(q):
        raw = llm.invoke(f"Genera 3 reformulaciones distintas de esta pregunta, una por línea, "
                         f"sin numerar ni explicar:\n{q}").content
        variantes = [q] + [l.strip("- ").strip() for l in raw.split("\n") if l.strip()][:3]
        return rrf([r_denso(v) for v in variantes])

    def r_hyde(q):
        hip = llm.invoke(f"Responde de forma breve y plausible esta pregunta (inventa un valor "
                         f"razonable si no lo sabes, en 1-2 frases):\n{q}").content
        return [d.page_content for d in vs.similarity_search(hip, k=POOL)]

    tecnicas = [
        ("Denso (baseline)", r_denso),
        ("BM25", r_bm25),
        ("Híbrido RRF 50/50", r_hibrido),
        ("Híbrido pond 80/20", r_hibrido_pond),
        ("MMR (diversidad)", r_mmr),
        ("Multi-query (LLM)", r_multiquery),
        ("HyDE (LLM)", r_hyde),
    ]
    print(f"{'técnica':<22}{'hit@1':>8}{'hit@3':>8}{'hit@5':>8}{'MRR':>8}")
    print("-" * 54)
    for nombre, fn in tecnicas:
        m, fallos = evaluar(fn)
        print(f"{nombre:<22}{m[0]:>8.2f}{m[1]:>8.2f}{m[2]:>8.2f}{m[3]:>8.3f}")


if __name__ == "__main__":
    main()

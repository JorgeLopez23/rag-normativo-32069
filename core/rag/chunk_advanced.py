"""
chunk_advanced.py — métodos AVANZADOS de chunking (7, 8, 9) con retrieval real.

7. Semantic chunking   — SemanticChunker (corta donde cambia el tema)
8. Contextual Retrieval— un LLM genera contexto específico por chunk (guardrail anti-invención)
9. Parent-document     — embebe hijos pequeños, recupera padres grandes
(10. Late chunking      — NO testeable con nomic/Ollama; se documenta aparte)

Mismas 12 preguntas y métricas (hit@k / MRR) que la Fase B.

Ejecutar:  python rag/chunk_advanced.py
"""
import sys
sys.path.insert(0, "rag")

from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_experimental.text_splitter import SemanticChunker

from chunk_bench import cargar_docs, chunk_tablas_intactas
from chunk_retrieval import PREGUNTAS

OLLAMA = "http://localhost:11434"
EMBED = "nomic-embed-text-v2-moe:latest"
LLM = "qwen3.5:2b"
K = 5


def evaluar(chunks, emb):
    vs = FAISS.from_texts(chunks, emb)
    h1 = h3 = h5 = 0; rr = 0.0
    for p in PREGUNTAS:
        res = vs.similarity_search(p["q"], k=K)
        rank = next((i + 1 for i, d in enumerate(res)
                     if p["gt"].lower() in d.page_content.lower()), None)
        if rank:
            h1 += rank <= 1; h3 += rank <= 3; h5 += rank <= 5; rr += 1.0 / rank
    n = len(PREGUNTAS)
    return h1 / n, h3 / n, h5 / n, rr / n


def metodo7_semantic(docs, emb):
    sc = SemanticChunker(emb, breakpoint_threshold_type="percentile")
    chunks = []
    for texto in docs.values():
        chunks += sc.split_text(texto)
    return chunks


def metodo8_contextual(docs, emb, llm):
    """Base = tablas-intactas + 1 frase de contexto generada por LLM (guardrail)."""
    chunks = []
    for texto in docs.values():
        ctx_doc = texto[:3500]  # contexto del documento (cabe en el LLM)
        for c in chunk_tablas_intactas(texto):
            prompt = (
                "Documento (contexto):\n" + ctx_doc + "\n\n"
                "Fragmento:\n" + c[:900] + "\n\n"
                "Escribe UNA sola frase breve que sitúe el fragmento dentro del documento "
                "(de qué sección/servicio trata). Usa SOLO información presente en el documento. "
                "NO inventes datos ni cifras nuevas. Responde solo la frase."
            )
            try:
                ctx = llm.invoke(prompt).content.strip().replace("\n", " ")
            except Exception:
                ctx = ""
            chunks.append((ctx + "\n" + c) if ctx else c)
    return chunks


def metodo9_parent(docs, emb):
    """Embebe hijos pequeños; recupera y devuelve PADRES grandes (dedup)."""
    psplit = RecursiveCharacterTextSplitter(chunk_size=1500, chunk_overlap=200)
    csplit = RecursiveCharacterTextSplitter(chunk_size=300, chunk_overlap=50)
    parents, child_texts, child_meta = [], [], []
    for texto in docs.values():
        for par in psplit.split_text(texto):
            pid = len(parents); parents.append(par)
            for ch in csplit.split_text(par):
                child_texts.append(ch); child_meta.append({"pid": pid})
    vs = FAISS.from_texts(child_texts, emb, metadatas=child_meta)
    h1 = h3 = h5 = 0; rr = 0.0
    for p in PREGUNTAS:
        res = vs.similarity_search(p["q"], k=K * 4)
        seen = []
        for d in res:
            pid = d.metadata["pid"]
            if pid not in seen:
                seen.append(pid)
            if len(seen) >= K:
                break
        rank = next((i + 1 for i, pid in enumerate(seen)
                     if p["gt"].lower() in parents[pid].lower()), None)
        if rank:
            h1 += rank <= 1; h3 += rank <= 3; h5 += rank <= 5; rr += 1.0 / rank
    n = len(PREGUNTAS)
    return h1 / n, h3 / n, h5 / n, rr / n


def main():
    emb = OllamaEmbeddings(model=EMBED, base_url=OLLAMA)
    llm = ChatOllama(model=LLM, base_url=OLLAMA, temperature=0, reasoning=False)
    docs = cargar_docs()

    print(f"{'método':<24}{'hit@1':>8}{'hit@3':>8}{'hit@5':>8}{'MRR':>8}")
    print("-" * 56)

    print("  (7) semantic chunking...", flush=True)
    r7 = evaluar(metodo7_semantic(docs, emb), emb)
    print(f"\r{'7.Semantic':<24}{r7[0]:>8.2f}{r7[1]:>8.2f}{r7[2]:>8.2f}{r7[3]:>8.3f}")

    print("  (8) contextual (LLM por chunk)...", flush=True)
    r8 = evaluar(metodo8_contextual(docs, emb, llm), emb)
    print(f"\r{'8.Contextual(LLM)':<24}{r8[0]:>8.2f}{r8[1]:>8.2f}{r8[2]:>8.2f}{r8[3]:>8.3f}")

    print("  (9) parent-document...", flush=True)
    r9 = metodo9_parent(docs, emb)
    print(f"\r{'9.Parent-document':<24}{r9[0]:>8.2f}{r9[1]:>8.2f}{r9[2]:>8.2f}{r9[3]:>8.3f}")


if __name__ == "__main__":
    main()

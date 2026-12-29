"""
Benchmark: compara varios LLM en el MISMO flujo RAG end-to-end.

- Reutiliza el embedding + retrieval (idénticos para todos los modelos).
- Hace 'warmup' de cada modelo (lo carga en VRAM) antes de medir -> sin cold start.
- Mide la generación y calcula tokens/s a partir de las métricas de Ollama.

Ejecutar:  python rag/bench.py
"""
import time

from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_community.vectorstores import FAISS

import config
from ask import PROMPT, formato_docs

MODELOS = ["llama3.2:3b", "qwen3.5:2b"]
PREGUNTA = "¿Qué es el chunking y por qué importa en RAG?"


def main() -> None:
    # --- Embedding + retrieval: iguales para todos los modelos (se miden una vez) ---
    emb = OllamaEmbeddings(model=config.EMBED_MODEL, base_url=config.OLLAMA_BASE_URL)
    vs = FAISS.load_local(str(config.INDEX_DIR), emb, allow_dangerous_deserialization=True)

    emb.embed_query("warmup")  # calentar el modelo de embeddings
    t = time.perf_counter()
    qvec = emb.embed_query(PREGUNTA)
    t_emb = time.perf_counter() - t

    t = time.perf_counter()
    docs = vs.similarity_search_by_vector(qvec, k=config.TOP_K)
    t_faiss = time.perf_counter() - t

    mensaje = PROMPT.format_messages(context=formato_docs(docs), question=PREGUNTA)

    print(f"\nPregunta: {PREGUNTA}")
    print(f"(comunes a todos)  embedding: {t_emb:.3f}s | FAISS: {t_faiss:.4f}s\n")
    print(f"{'MODELO':<16}{'gen (s)':>9}{'tokens':>8}{'tok/s':>8}{'TOTAL e2e':>11}")
    print("-" * 52)

    for modelo in MODELOS:
        llm = ChatOllama(
            model=modelo, base_url=config.OLLAMA_BASE_URL,
            temperature=0, reasoning=config.LLM_REASONING,
        )
        llm.invoke("hola")  # warmup: cargar en VRAM (no se mide)

        t = time.perf_counter()
        r = llm.invoke(mensaje)
        t_gen = time.perf_counter() - t

        meta = r.response_metadata
        toks = meta.get("eval_count", 0)
        tps = toks / (meta.get("eval_duration", 1) / 1e9) if meta.get("eval_duration") else 0
        total_e2e = t_emb + t_faiss + t_gen  # pregunta -> respuesta, en caliente
        print(f"{modelo:<16}{t_gen:>9.2f}{toks:>8}{tps:>8.1f}{total_e2e:>10.2f}s")

    print("-" * 52)
    print("(gen = solo generación del LLM; TOTAL e2e = embedding + FAISS + gen)\n")


if __name__ == "__main__":
    main()

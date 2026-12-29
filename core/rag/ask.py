"""
FASE B — CONSULTA (se ejecuta en CADA pregunta), con MEDICIÓN DE TIEMPOS.

Flujo:  Pregunta -> [embedding] -> [búsqueda FAISS] -> [prompt] -> [LLM] -> Respuesta

Cada fase se cronometra por separado para ver dónde se va el tiempo.

Ejecutar:
    python rag/ask.py "¿Qué es un document loader?"
    python rag/ask.py            # usa una pregunta de ejemplo
"""
import sys
import time

from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate

import config


# Prompt: obliga al modelo a responder SOLO con el contexto (reduce alucinaciones)
PROMPT = ChatPromptTemplate.from_template(
    "Eres un asistente experto en RAG. Responde la pregunta usando ÚNICAMENTE el "
    "contexto. Si la respuesta no está en el contexto, di: 'No está en los documentos'.\n\n"
    "Contexto:\n{context}\n\n"
    "Pregunta: {question}\n\n"
    "Respuesta (en español):"
)


def _fuente(doc) -> str:
    nombre = str(doc.metadata.get("source", "?")).split("/")[-1]
    return f"{nombre} p.{doc.metadata.get('page', '?')}"


def formato_docs(docs) -> str:
    """Concatena los chunks recuperados en un solo bloque de contexto, citando origen."""
    return "\n\n".join(f"[{_fuente(d)}]\n{d.page_content}" for d in docs)


def _barra(fraccion: float, ancho: int = 30) -> str:
    llenos = round(fraccion * ancho)
    return "█" * llenos + "░" * (ancho - llenos)


def imprimir_tiempos(tiempos: dict, setup: float) -> None:
    """Muestra un desglose visual de cuánto tardó cada fase."""
    total = sum(tiempos.values())  # tiempo pregunta -> respuesta (sin setup)
    print("\n" + "=" * 60)
    print("⏱️  DESGLOSE DE TIEMPOS (pregunta → respuesta)")
    print("=" * 60)
    for fase, seg in tiempos.items():
        frac = seg / total if total else 0
        print(f"  {fase:<26} {seg:7.3f}s  {frac*100:4.0f}%  {_barra(frac)}")
    print("-" * 60)
    print(f"  {'TOTAL consulta':<26} {total:7.3f}s")
    print(f"\n  (setup previo — cargar índice + modelos: {setup:.3f}s, una sola vez)")
    print("=" * 60)


def main() -> None:
    pregunta = " ".join(sys.argv[1:]) or "¿Qué es un document loader y para qué sirve en RAG?"
    tiempos: dict[str, float] = {}

    # --- SETUP (preparación; en un servicio real esto se hace una vez al arrancar) ---
    t = time.perf_counter()
    embeddings = OllamaEmbeddings(model=config.EMBED_MODEL, base_url=config.OLLAMA_BASE_URL)
    vs = FAISS.load_local(
        str(config.INDEX_DIR), embeddings, allow_dangerous_deserialization=True
    )
    llm = ChatOllama(
        model=config.LLM_MODEL,
        base_url=config.OLLAMA_BASE_URL,
        temperature=0,
        reasoning=config.LLM_REASONING,  # False = sin "thinking" -> mucho más rápido
    )
    setup = time.perf_counter() - t

    print(f"\n❓ Pregunta: {pregunta}")

    # --- FASE 1: embedding de la pregunta (texto -> vector; llamada a Ollama) ---
    t = time.perf_counter()
    qvec = embeddings.embed_query(pregunta)
    tiempos["1. Embedding pregunta"] = time.perf_counter() - t

    # --- FASE 2: búsqueda en FAISS (vector -> top-k chunks; local, en memoria) ---
    t = time.perf_counter()
    docs = vs.similarity_search_by_vector(qvec, k=config.TOP_K)
    tiempos["2. Búsqueda FAISS"] = time.perf_counter() - t

    print("\n📚 Fragmentos recuperados (top-k):")
    for d in docs:
        print(f"   • {_fuente(d)}")

    # --- FASE 3: construir el prompt (inyectar contexto; local) ---
    t = time.perf_counter()
    mensaje = PROMPT.format_messages(context=formato_docs(docs), question=pregunta)
    tiempos["3. Construir prompt"] = time.perf_counter() - t

    # --- FASE 4: generación con el LLM (prompt -> respuesta; llamada a Ollama) ---
    t = time.perf_counter()
    respuesta = llm.invoke(mensaje)
    tiempos["4. Generación LLM"] = time.perf_counter() - t

    print("\n🤖 Respuesta:\n")
    print(respuesta.content)

    imprimir_tiempos(tiempos, setup)


if __name__ == "__main__":
    main()

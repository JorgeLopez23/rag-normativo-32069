"""
FASE A — INDEXACIÓN (se ejecuta UNA vez, o cuando cambian los documentos).

Flujo:  Documentos -> Trocear (chunks) -> Embeddings -> Vector Store (FAISS)

Ejecutar:   python rag/ingest.py
"""
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings
from langchain_community.vectorstores import FAISS

import config
from pdf_loader import cargar_pdfs


def main() -> None:
    # 1) CARGAR documentos (con la reparación del espaciado ya aplicada)
    docs = cargar_pdfs(config.DOCS_DIR)
    print(f"[1/4] Cargadas {len(docs)} páginas desde {config.DOCS_DIR}")

    # 2) TROCEAR en chunks. RecursiveCharacterTextSplitter respeta
    #    párrafos -> frases -> palabras al cortar.
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.CHUNK_SIZE,
        chunk_overlap=config.CHUNK_OVERLAP,
    )
    chunks = splitter.split_documents(docs)
    print(f"[2/4] Generados {len(chunks)} chunks (size={config.CHUNK_SIZE}, overlap={config.CHUNK_OVERLAP})")

    # 3) EMBEDDINGS: convierte cada chunk en un vector de 768 dims (modelo nomic en Ollama)
    embeddings = OllamaEmbeddings(model=config.EMBED_MODEL, base_url=config.OLLAMA_BASE_URL)
    print(f"[3/4] Calculando embeddings con '{config.EMBED_MODEL}'... (puede tardar)")

    # 4) VECTOR STORE: FAISS guarda los vectores y permite búsqueda por similitud
    vs = FAISS.from_documents(chunks, embeddings)
    config.INDEX_DIR.mkdir(parents=True, exist_ok=True)
    vs.save_local(str(config.INDEX_DIR))
    print(f"[4/4] ✅ Índice FAISS guardado en {config.INDEX_DIR}")


if __name__ == "__main__":
    main()

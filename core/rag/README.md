# RAG mínimo — práctica de conceptos

RAG didáctico sobre los 3 PDFs del curso, con stack 100% local (Ollama en Docker + FAISS).

## Arquitectura (las 2 fases de RAG)

```
FASE A — INDEXACIÓN  (ingest.py, una vez)
  PDFs ─► reparar texto ─► trocear (chunks) ─► embeddings ─► FAISS

FASE B — CONSULTA  (ask.py, cada pregunta)
  pregunta ─► retriever (top-k) ─► prompt ─► LLM ─► respuesta
```

## Componentes

| Archivo         | Rol                                                        |
|-----------------|------------------------------------------------------------|
| `config.py`     | Parámetros (modelos, rutas, chunk_size, top_k)             |
| `pdf_loader.py` | Carga PDFs y repara el espaciado entre letras de las slides|
| `ingest.py`     | Construye y guarda el índice FAISS                          |
| `ask.py`        | Hace preguntas con el ciclo RAG completo                   |

## Stack (en el contenedor Docker `Models-RAG`)

- Embeddings: `nomic-embed-text-v2-moe` (768 dims, local)
- LLM: `llama3.2:3b` (local)
- Vector store: FAISS (en disco, `../faiss_index/`)

## Uso

```bash
source v/bin/activate          # activar el venv

python rag/ingest.py           # 1) indexar (una vez)
python rag/ask.py "¿Qué es el chunking y por qué importa?"   # 2) preguntar
```

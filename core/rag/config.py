"""
Configuración central del RAG.
Aquí viven TODOS los parámetros ajustables en un solo lugar.
"""
from pathlib import Path

# --- Rutas ---
DOCS_DIR = Path("/mnt/d/PROYECTOS/RAG/DOCS")          # PDFs fuente
INDEX_DIR = Path(__file__).resolve().parent.parent / "faiss_index"  # dónde se guarda el índice

# --- Servicios Ollama (corren en tu contenedor Docker "Models-RAG") ---
OLLAMA_BASE_URL = "http://localhost:11434"
EMBED_MODEL = "nomic-embed-text-v2-moe:latest"        # modelo de embeddings (768 dims)
#---- MODELOS ------------
LLM_MODEL = "llama3.2:3b"
#LLM_MODEL = "qwen3.5:2b"                              # LLM para la generación

# Razonamiento (solo afecta a modelos "thinking" como qwen3.5):
#   False -> responde directo y RÁPIDO (recomendado para RAG)
#   True  -> "piensa" antes de responder: más lento, a veces más preciso
# (en modelos sin thinking como llama3.2 no tiene efecto)
LLM_REASONING = False

# --- Chunking (troceado) ---
# chunk_size: tamaño máx. de cada trozo (en caracteres)
# chunk_overlap: solapamiento entre trozos para no cortar ideas a la mitad
CHUNK_SIZE = 800
CHUNK_OVERLAP = 120

# --- Recuperación ---
TOP_K = 4   # cuántos fragmentos relevantes se traen por pregunta

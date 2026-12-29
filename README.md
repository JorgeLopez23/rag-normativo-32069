# Asistente Normativo RAG — Reglamento de la Ley N.° 32069

Proyecto de ingeniería RAG de punta a punta sobre el **Reglamento de la Ley N.° 32069 (Contrataciones Públicas)**, incluyendo el laboratorio de experimentos/benchmarks, las bitácoras de problemas resueltos y la aplicación web full-stack (**FastAPI + LangGraph + Vite/React/Tailwind**).

## Pipeline Ganador (validado por benchmark)

```text
Carga/OCR (MinerU) -> Chunking (Parent-Article jerarquico + cap)
  -> Embeddings (nomic-embed-text-v2-moe en Ollama) + FAISS
  -> Reranking (bge-reranker-v2-m3)
  -> Generacion (Cohere Command A en OCI GenAI)
  -> Guardrail anti-invencion de citas (LangGraph)
```

## Estructura del Repositorio

| Carpeta | Contenido |
| :--- | :--- |
| `core/` | Pipeline RAG, scripts de ingesta, benchmarks de OCR/chunking/retrieval/reranking y pruebas QA (`core/rag/`). |
| `app/` | Aplicación full-stack: backend FastAPI + LangGraph (`app/backend/`) con SSE streaming (`/api/ask/stream`) y validación TDR (`/api/validate`), y frontend React/TypeScript (`app/frontend/`). |
| `docs/` | Bitácoras técnicas de problemas encontrados, comparativas y decisiones de arquitectura. |

## Bitácoras de Problemas y Soluciones (`docs/`)

1. [`docs/REPORTE_OCR.md`](docs/REPORTE_OCR.md) — Comparativa de OCR (MinerU, Marker, PaddleOCR, OCI Document Understanding, OCR híbrido) y resolución de tablas/escaneos.
2. [`docs/BITACORA_CHUNKING.md`](docs/BITACORA_CHUNKING.md) — Problemas de fragmentación normativa y evolución a chunking *parent-article* jerárquico.
3. [`docs/BITACORA_RETRIEVAL.md`](docs/BITACORA_RETRIEVAL.md) — Ajustes de recuperación densa + reranking (`bge-reranker-v2-m3`).
4. [`docs/EVALUACION_QA.md`](docs/EVALUACION_QA.md) — Resultados de evaluación Q&A sobre artículos del reglamento.
5. [`docs/EVALUACION_RAZONAMIENTO.md`](docs/EVALUACION_RAZONAMIENTO.md) — Evaluación de consultas complejas y razonamiento con guardrail de citas.

## Seguridad
Este repositorio excluye estrictamente credenciales (`.env`, llaves OCI `.pem`, wallets Oracle), documentos/contratos reales en PDF, índices binarios y presentaciones de capacitación. Configura tus variables locales copiando `core/.env.example` a `.env`.

# rag-normativo-32069 · Asistente Normativo RAG

Aplicación full-stack que expone el pipeline RAG **evaluado y validado por benchmark** en
`DOCS/test_avanzado/` sobre el **Reglamento de la Ley N° 32069** (Contrataciones Públicas).

**Consulta jurídica** en formato chat: Q&A razonado sobre el Reglamento, con artículos citados y
guardrail anti-invención. La UI mantiene un **historial de conversaciones** (persistido en
localStorage) y muestra el diálogo en burbujas. La respuesta se muestra con **streaming token a
token** (SSE, endpoint `/api/ask/stream`), como un chat tipo GPT. Los botones de ejemplo **cargan
la pregunta en el campo sin ejecutarla** (se envía al pulsar «Consultar»).

> El backend conserva también el endpoint `/api/validate` (validación de secciones de TDR), pero la
> UI actual solo expone la Consulta jurídica.

## Arquitectura

```
Frontend (Vite + React + Tailwind)  ──/api──>  Backend (FastAPI)
                                                   │
                                                   └── LangGraph StateGraph
                                                        START → retrieve → generate → guardrail → END
                                                              │          │           │
                                                  parent-article    Command A    verificación
                                                  + nomic + bge     (OCI GenAI)  de citas
```

Pipeline (config ganadora): **MinerU** (carga) · **chunking parent-article + cap** · **nomic-embed-text-v2-moe**
(Ollama) · **FAISS** denso + **bge-reranker-v2-m3** · generación con **Cohere Command A** en **OCI Generative AI**.

Paleta de colores de la UI: acento `#00e0a7`, tinta `#0f172a`, fondo `#f8fafc`.

## Requisitos previos

- Un entorno virtual Python (`venv`) con las dependencias del RAG + FastAPI.
- **Ollama** corriendo (contenedor `Models-RAG`) con `nomic-embed-text-v2-moe`.
- Credenciales OCI en `OCI/config` (config + key.pem + .env) para Command A.
- GPU disponible (reranker + embeddings).

## Ubicación y Portabilidad

Esta app vive en `app/` y **reutiliza el core del proyecto RAG** en `core/`
(módulos en `core/rag/`, y datos en `data/docs/` por defecto). Las rutas son configurables
mediante variables de entorno (`RAG_HOME`, `RAG_DATA_DIR`, `RAG_DOCS_DIR`, `RAG_INGESTA_DIR`,
`RAG_UPLOADS_DIR`, `RAG_BASE_MD`).

## Ejecución

**Backend** (desde `app/backend`, usando tu entorno Python):
```bash
cd app/backend
python -m uvicorn main:app --host 0.0.0.0 --port 8000
# Primera carga ~75s (embeddings + reranker); luego /api/health responde {ready:true}
```

**Frontend** (otra terminal):
```bash
cd app/frontend
npm install
npm run dev          # http://localhost:5173  (proxy /api → :8000)
```

## API

| Método | Ruta | Cuerpo | Devuelve |
|---|---|---|---|
| GET | `/api/health` | — | estado, modelo, documento |
| POST | `/api/ask` | `{question}` | `answer`, `sources[]`, `unsupported[]`, `elapsed` |
| POST | `/api/validate` | `{section, indication}` | `verdict`, `reason`, `article`, `sources[]`, `unsupported[]`, `elapsed` |

## Notas

- Un solo worker de uvicorn (el RAG/GPU se comparte; el grafo se invoca de forma secuencial).
- La latencia típica por consulta es ~5–7 s (Command A on-demand en OCI).

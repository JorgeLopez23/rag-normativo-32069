# Bitácora — Técnicas de Retrieval para RAG

> Fase POSTERIOR al chunking. Aquí el **chunking es constante** (Tablas-intactas, el
> ganador) y lo que se VALIDA es la **técnica de búsqueda/retrieval**.
> Mismas 12 preguntas y métricas (hit@k / MRR) que el benchmark de chunking.

---

## Configuración

| Parámetro | Valor |
|---|---|
| Chunking (constante) | Tablas-intactas — 28 chunks |
| Embeddings | nomic-embed-text-v2-moe (512 ctx, 768 dims) |
| Vector store | FAISS · k=5 · pool=10 |
| LLM (multi-query/HyDE) | qwen3.5:2b |

---

## Resultados (2026-06-08)

```
técnica               hit@1  hit@3  hit@5   MRR
Denso (baseline)       0.75   0.83   0.92   0.808   ← MEJOR MRR
MMR (diversidad)       0.75   0.75   1.00   0.804   ← MEJOR hit@5 (recall top-5)
HyDE (LLM)             0.58   0.83   0.92   0.729
Multi-query (LLM)      0.50   0.83   0.92   0.674
Híbrido pond 80/20     0.50   0.83   0.83   0.653
Híbrido RRF 50/50      0.50   0.83   0.83   0.639
BM25                   0.42   0.67   0.67   0.542   ← PEOR (queries naturales)
```

## Hallazgos

1. **Denso simple gana en MRR (0.808).** Ninguna técnica avanzada lo superó.
2. **MMR es la mejor alternativa:** empata en MRR y logra **hit@5 = 1.00** (recall total en
   top-5) gracias a diversificar. Para RAG que pasa k chunks al LLM, MMR garantiza que la
   respuesta esté entre ellos.
3. **BM25 / híbrido fallan** con queries en lenguaje natural (no contienen términos exactos).
4. **Multi-query / HyDE no ayudan** con qwen-2B (dependen de un LLM potente).

### 2026-06-08 — Re-ranking (cross-encoder bge-reranker-v2-m3)

```
técnica            hit@1  hit@3  hit@5   MRR
Denso (baseline)    0.75   0.83   0.92   0.808
Denso + Re-rank     0.92   1.00   1.00   0.958   ← 🏆 GANA POR MUCHO
```

**Hallazgos (el mejor resultado del proyecto):**
- Re-ranking mejoró TODO: hit@1 +23%, hit@3/hit@5 = 1.00, MRR 0.808 → **0.958**.
- 🎁 **Resolvió el `1,160.00`**: el cross-encoder tiene contexto largo → lee el chunk
  completo (581 tok) y recupera el dato que el embedder denso (512) truncaba.
- Pipeline: bi-encoder (denso, recupera top-20) → cross-encoder (re-ordena top-5).

---

## 🏆 VEREDICTO FINAL DE RETRIEVAL

**Pipeline óptimo: Denso (top-20) + Re-ranking (bge-reranker-v2-m3) → top-5.**
- MRR 0.958 · hit@3 = hit@5 = 1.00. Único método que supera al denso, y por mucho.
- Coste: el cross-encoder añade latencia, pero solo sobre 20 candidatos (no todo el corpus).

Orden de técnicas (MRR): Re-rank 0.958 ≫ Denso 0.808 ≈ MMR 0.804 > HyDE 0.729 >
Multi-query 0.674 > Híbrido 0.65 > BM25 0.542.

## Lección

De TODAS las técnicas avanzadas probadas (híbrido, multi-query, HyDE, contextual-LLM),
**solo el RE-RANKING superó al denso** — pero lo hizo espectacularmente. La diferencia:
no depende de un LLM generativo (que alucina/varía), sino de un modelo **especializado en
ranking** con atención cruzada pregunta-chunk. **Medir con datos reales** reveló que esta
era la única que valía la pena.

---

## 2026-06-10 — Recuperación por CHUNKING sobre el Reglamento (jerárquico / parent-article)

> Hasta aquí el chunking era constante (Tablas-intactas). Aquí se MIDE el retrieval de los
> chunkings nuevos (jerárquico y parent-article) sobre el Reglamento (196 págs, 387 artículos).
> Script: `dev/rag/eval_chunking_reglamento.py` · 11 preguntas con GT substring distintivo.
> Índices: tablas=912 chunks · jerárquico=1047 · parent=2136 hijos→390 padres.

```
DENSO (top-5)              hit@1  hit@3  hit@5    MRR
tablas-intactas            0.55   0.73   0.82   0.639
jerárquico                 0.73   0.82   0.82   0.758
parent-article             0.73   0.82   0.82   0.773

DENSO (top-20) + RE-RANK   hit@1  hit@3  hit@5    MRR
tablas-intactas            0.73   0.73   0.82   0.750
jerárquico                 0.82   0.91   0.91   0.848
parent-article             0.91   0.91   0.91   0.909   ← 🏆
```

**Hallazgos:**
1. **Sobre un documento normativo, el chunking por artículo GANA a tablas-intactas** en
   recuperación (denso y denso+rerank). El encabezado `[TÍTULO > CAPÍTULO] Artículo N` aporta
   contexto al embedding y la unidad-artículo es semánticamente más coherente.
2. **parent-article es el mejor recuperador (MRR 0.909, hit@1 0.91).** Embeber hijos finos
   (precisión) y devolver el artículo completo (recall) combina lo mejor de ambos.
3. **No contradice el benchmark previo:** tablas-intactas ganó sobre un set con muchas TABLAS
   (contrato/recepción). El chunking óptimo DEPENDE del tipo de documento — para normas
   estructuradas por artículos, parent-article.
4. **El retrieval ya no es el cuello de botella** para validación normativa: con recall 0.909,
   los fallos del test de razonamiento son del LLM de 3B, no de los embeddings ni el chunking.

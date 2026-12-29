# Bitácora — Pruebas de Chunking para RAG

> Registro vivo de pruebas, problemas y decisiones. Se actualiza en cada iteración.
> **Objetivo:** encontrar la mejor técnica de chunking para generar buenos embeddings
> y maximizar la calidad del retrieval, sobre documentos de negocio (contrato, recepción,
> reglamento) ya extraídos en markdown por MinerU.

---

## ⚠️ Nota metodológica (alcance)

**Estamos validando ESTRATEGIAS DE CHUNKING, no el retrieval.**
El retrieval (denso · nomic · k=5) es el **instrumento de medición CONSTANTE** que usamos
para comparar chunkings de forma justa. NO es una variable a optimizar todavía.

- Fases A, B, C → comparan **chunking** con retrieval denso fijo ✅ (en alcance)
- Fase D (híbrido BM25) → comparó **retrieval** con chunking fijo → **fuera de alcance**,
  se conserva solo como exploración. La optimización del retrieval (denso/BM25/híbrido/
  re-ranking) es una investigación POSTERIOR, cuando el chunking esté decidido.

---

## Configuración base

| Parámetro | Valor |
|---|---|
| Modelo embeddings | `nomic-embed-text-v2-moe` (768 dims) |
| **Context window** | **512 tokens** ⚠️ (chunks mayores se truncan) |
| Documentos | contrato (1.8K tok), recepción (581 tok), reglamento 2364207 (5.2K tok) |
| Objetivo/chunk | ~400 tokens (margen bajo 512) · overlap ~50 tok / 200 chars |
| Vector store | FAISS |
| Scripts | `dev/rag/chunk_bench.py` (Fase A), `dev/rag/chunk_retrieval.py` (Fase B) |

---

## Catálogo de métodos (estado)

| # | Método | Estado | Veredicto parcial |
|---|---|---|---|
| 1 | Character (fixed-size, naive) | ✅ probado (Fase A) | baseline, 2 chunks >512 |
| 2 | Recursive (separadores jerárquicos) | ✅ probado (Fase A) | estándar |
| 3 | Token (por tokens) | ✅ probado (Fase A) | 0 truncados pero **rompe 6 tablas** |
| 4 | Markdown-header (structure-aware) | ✅ probado (Fase A) | 40 chunks, granular |
| 5 | Tablas-intactas (custom) | ✅ A+B | 🏆 **mejor hit@1 (0.75) y MRR (0.808)** |
| 6 | Tablas-con-contexto (custom) | ✅ A+B | ⚠️ contexto crudo NO ayudó (0.753) |
| 7 | Semantic chunking | ✅ A+B+C | hit@3 perfecto (1.00), MRR 0.778 |
| 8 | Contextual Retrieval (LLM) | ✅ A+B+C | ⚠️ no mejoró (qwen-2B+nomic): MRR 0.757 |
| 9 | Parent-document / hierarchical | ✅ A+B+C | decente: hit@1 0.67, MRR 0.778 |
| 10 | Late chunking | ❌ no aplicable | requiere embedder long-context + token-emb |

---

## Registro de pruebas (cronológico)

### 2026-06-08 — Fase A: métricas estructurales (métodos 1-6)

**Qué se hizo:** se trocearon los 3 documentos con 6 estrategias y se midió: nº chunks,
tokens medio/máx, % chunks >512 tok, tablas partidas.

**Resultados (suma de los 3 documentos):**
```
estrategia          chunks  >512  tablas-rotas
1.Character             19     2        0
2.Recursive             19     2        0
3.Token                 29     0        6   ← respeta 512 pero DESTRUYE tablas
4.MarkdownHdr           40     3        0
5.Tablas-intactas       28     1        0
6.Tablas-contexto       28     1        0
```

### 2026-06-08 — Fase B: retrieval real (hit@k / MRR, 12 preguntas)

**Qué se hizo:** chunks de cada estrategia → embeddings nomic → FAISS → top-5 por pregunta.

**Resultados:**
```
estrategia          hit@1  hit@3  hit@5   MRR
1.Character          0.58   0.92   1.00   0.771
2.Recursive          0.58   0.92   1.00   0.771
3.Token              0.58   0.75   0.92   0.690  ← PEOR (rompe tablas)
4.MarkdownHdr        0.58   0.83   0.92   0.729
5.Tablas-intactas    0.75   0.83   0.92   0.808  ← MEJOR hit@1 / MRR
6.Tablas-contexto    0.67   0.83   0.92   0.753  ← el contexto crudo NO ayudó
```

**Conclusiones Fase B:**
- ✅ Proteger tablas (5) gana en hit@1/MRR; romperlas (3) es lo peor.
- ⚠️ El contexto **crudo** (6) empeoró vs (5): texto introductorio genérico **diluye**
  el embedding. El Contextual Retrieval real necesita un **LLM** que genere contexto
  específico (método 8), no copiar la intro.
- 🔴 Truncamiento a 512 demostrado: `1,160.00` (token 569 de la recepción) se pierde al
  mantener la tabla intacta → `5/6/3` fallan esa pregunta; `1/2` la recuperan.

### 2026-06-08 — Fase C: métodos avanzados (7, 8, 9; 10 documentado)

```
método              hit@1  hit@3  hit@5   MRR
7.Semantic           0.58   1.00   1.00   0.778   ← top-3 perfecto
8.Contextual(LLM)    0.58   0.92   1.00   0.757   ← el LLM NO mejoró aquí
9.Parent-document    0.67   0.92   0.92   0.778
10.Late chunking      —      —      —      —      no aplicable (nomic/Ollama)
```

**Conclusión Fase C (importante):**
- 🏆 **Ningún método avanzado superó a `5.Tablas-intactas` (MRR 0.808).** Lo simple ganó.
- Contextual Retrieval (8) NO dio el +35% de Anthropic: aquí es qwen-2B + nomic-512 +
  solo denso (Anthropic usa LLM potente + embeddings fuertes + BM25 híbrido).
- Semantic (7) mejor en hit@3 (1.00) pero no en hit@1.
- Late chunking (10): requiere embedder long-context con token-embeddings; nomic no lo da.
- ⚠️ Corpus pequeño (3 docs, 12 preguntas): semantic/parent suelen escalar mejor con más datos.

---

### 2026-06-08 — Fase D: retrieval híbrido (denso + BM25, RRF)

```
retriever         hit@1  hit@3  hit@5   MRR
Denso (nomic)      0.75   0.83   0.92   0.808   ← sigue ganando
BM25 (léxico)      0.42   0.67   0.67   0.542
Híbrido (RRF)      0.50   0.83   0.83   0.639   ← NO mejoró, empeoró
```

**Conclusión Fase D (contraintuitiva):**
- El híbrido NO ayudó: las preguntas son en **lenguaje natural**, no códigos exactos →
  BM25 (que brilla con match exacto de términos de la query) no aporta aquí.
- Mezclar BM25 débil con denso fuerte (RRF 50/50) **arrastra** al denso hacia abajo.
- El `1,160.00` sigue sin recuperarse → el problema NO es el retriever, es el
  **truncamiento** del chunk grande. Solución real: dividir la tabla por filas.
- BM25/híbrido SÍ ayudaría si las queries contuvieran códigos exactos (W-13555) o con
  ponderación denso-dominante (ej. 0.8/0.2).

---

## 🏆 VEREDICTO FINAL (con nomic, documentos estructurados, queries naturales)

1. **Ganador: `Tablas-intactas` + retrieval DENSO** — hit@1 0.75, MRR 0.808.
2. Pendiente: resolver tablas >512 tok (dividir por filas con encabezado) → arreglaría `1,160.00`.
3. Híbrido descartado para queries naturales; reconsiderar si hay búsqueda por código.
4. Para corpus grande, reconsiderar Semantic/Parent (escalan mejor).

## 🎓 LECCIÓN TRANSVERSAL

La intuición falló 4 veces (overlap, contexto crudo, contextual-LLM, híbrido). Solo
"proteger tablas" se sostuvo. **Medir > intuir** — en retrieval, lo "obvio" suele no serlo.

---

## Problemas y hallazgos

1. **[CRÍTICO] Límite de 512 tokens de nomic.** Cualquier chunk mayor se trunca en
   silencio → pérdida de información. Métrica obligatoria: % chunks >512.

2. **[Trade-off] Respetar 512 ↔ no partir tablas.** `TokenTextSplitter` logra 0 chunks
   truncados, pero parte tablas por la mitad (6 rotas). `Tablas-intactas` protege las
   tablas a costa de algún chunk grande.

3. **[Caso límite] Recepción = 1 tabla de 581 tokens > 512.** Indivisible sin compromiso:
   mantenerla → se trunca; partirla → se rompe. Pendiente: dividir tabla por filas
   conservando encabezado, o resumir.

4. **[Concepto] El overlap NO da contexto a las tablas.** El overlap resuelve continuidad
   de texto corrido, no el contexto semántico de una tabla aislada. Solución correcta:
   anteponer header de sección + párrafo introductorio (método 6) o Contextual Retrieval.

---

## Buenas prácticas aprendidas

- ✅ Respetar el **context window** del modelo de embeddings (512 para nomic).
- ✅ **Nunca partir tablas** entre chunks (rompe la estructura → embedding inútil).
- ✅ Dar **contexto a chunks aislados** (header + intro), no confiar en el overlap.
- ✅ Medir con **retrieval real**, no solo intuición estructural.
- ⏳ (por validar) Estructura-aware > fixed-size en documentos con estructura fuerte.

---

## Pendiente

- **Fase B:** retrieval con set de preguntas (hit@k / MRR) sobre las 6 estrategias.
- Probar métodos 7-10 (semantic, contextual, parent-document, late chunking).
- Resolver el caso de tablas > 512 tokens.

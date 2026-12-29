# Test avanzado — Evaluación Q&A end-to-end

**Documento:** Reglamento de la Ley N° 32069 de Contrataciones Públicas (196 págs, 387 artículos)
**Fecha:** 2026-06-08
**Pipeline:** MinerU → Tablas-intactas (912 chunks) → nomic (GPU) → denso+re-rank bge-v2-m3 (GPU) → qwen3.5:2b (GPU)

## Rendimiento (todo en GPU)
- Chunking O(n): 0.1s · Embedding batch: 26.6s · Re-ranker: cuda:0
- Por pregunta (caliente): ~1.4–3.4s · Import torch one-time: ~127s (venv en /mnt/d, I/O lento)

## Resultados: 7 correctas · 1 parcial · 3 incorrectas (de 11)

| # | Pregunta | Veredicto | Nota |
|---|---|---|---|
| 1 | ¿Qué es DGA? | ✅ Correcta | Dirección General de Abastecimiento |
| 2 | ¿Qué es OECE? | ❌ Incorrecta | no dio el significado |
| 3 | ¿Qué es SEACE? | ❌ Incorrecta | confundió con función |
| 4 | ¿Qué es JPRD? | ❌ Alucinó nombre | dijo "Previsión de Riesgos" (es Prevención y Resolución de Disputas) |
| 5 | Funciones JPRD | ✅ Correcta | Art 350 exacto |
| 6 | Quién refrenda | ✅ Correcta | Ministro de Economía y Finanzas |
| 7 | Herramientas consulta | 🟡 Parcial | identificó "Escrita" |
| 8 | Quién evalúa CPI | ✅ Correcta | el jurado |
| 9 | Amortización adelanto | ✅ Correcta | descuentos proporcionales por valorización |
| 10 | Objeto del Reglamento | ✅ Correcta | procedimientos de la Ley |
| 11 | 🪤 Presupuesto 2027 (trampa) | ✅ No alucinó | "No está en el documento" |

## Hallazgos

- ✅ **Pipeline funciona end-to-end** sobre un documento de 196 págs, todo en GPU.
- ✅ **Fuerte en preguntas conceptuales/de funciones** (contexto rico → buena respuesta + cita de artículo).
- ✅ **Anti-alucinación efectivo**: pasó la pregunta trampa.
- ⚠️ **Débil en definiciones puntuales de listas densas** (acrónimos OECE/SEACE/JPRD): la lista de acrónimos (Art 3) es un bloque denso que el retriever no recupera bien por sigla individual.
- ⚠️ **qwen-2B alucina nombres** → un LLM mayor (llama mayor / nemotron-cloud) mejoraría la precisión.

## Mejoras propuestas (priorizadas)
1. **Chunking especial para listas/glosarios**: 1 chunk por entrada de acrónimo (clave-valor) → arreglaría OECE/SEACE/JPRD.
2. **LLM más grande** para la generación (reduce alucinación de nombres).
3. **Mover el venv fuera de /mnt/d** (a ~/) → elimina los 127s de import de torch.

## Problemas resueltos durante el test (registrados)
- `RecursiveCharacterTextSplitter` O(n²) colgaba el chunking de 1.15M chars → reemplazado por troceador O(n) (0.1s).
- `OllamaEmbeddings` de a uno (912 llamadas) lento → embedding en BATCH (26.6s).
- Re-ranker lento con chunks de 10k chars → truncar a 1000 chars para el scoring (19x).
- Venv en /mnt/d → import de torch tarda 127s (one-time).

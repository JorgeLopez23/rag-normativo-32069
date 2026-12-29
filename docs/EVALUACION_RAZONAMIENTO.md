# Test avanzado — Razonamiento jurídico (preguntas de aplicación)

**Documento:** Reglamento Ley 32069 de Contrataciones Públicas (196 págs)
**Fecha:** 2026-06-08
**Tipo:** preguntas de CASO/ESCENARIO (el LLM debe aplicar la ley, no extraer)

## Resultado: 2 aciertos · 5 fallos · trampa superada

| # | Escenario | RAG | Veredicto |
|---|---|---|---|
| 1 | Comprador nivel básico en comité | "No está en el documento" | ❌ recuperación (regla: Art 16.3) |
| 2 | Contratación con empresa del Estado habitual | "No está" | ❌ recuperación (Art 100.a) |
| 3 | Habitualidad (3 contratos en 12 meses) | "No está" | ❌ recuperación (Art 100.a) |
| 4 | Penalidad máxima en contrato S/100,000 | **"S/ 10,000 (10%)"** | ✅ razonó y calculó |
| 5 | Garantía fiel cumplimiento no entregada | "No está" | ❌ recuperación |
| 6 | Comprador sin título mínimo | "No está" | ❌ recuperación (Art 16.1) |
| 7 | 🪤 Tasa BCRP (ajena a la norma) | "No está" | ✅ no alucinó |

## Hallazgo clave

**Los 5 fallos son de RECUPERACIÓN, no de alucinación ni de razonamiento.** El RAG dijo
"No está en el documento" aunque la regla SÍ existe. Causa: los escenarios usan vocabulario
de "caso real" distinto al texto legal → el embedding denso no hace match caso↔norma.

**Prueba contundente:** la #4 (penalidad) razonó perfecto — recuperó el tope del 10%, lo
aplicó a S/100,000 → S/10,000. **Cuando el retriever entrega la regla, el LLM razona bien.**

## Conclusión de efectividad

- ✅ Seguro: NO alucina (ante la duda dice "No está").
- ✅ Razona/calcula bien CUANDO recupera la regla.
- ❌ El retriever no salva la distancia "caso del usuario ↔ lenguaje de la norma".
- → Sirve para consulta directa (extracción), NO para razonamiento sobre casos, sin mejorar
  la recuperación.

## Query rewriting — PROBADO, NO funcionó

Se implementó query rewriting (LLM traduce el caso a términos legales) + guardrail de citas.
Resultado: **no mejoró, e incluso empeoró** (la #4 que funcionaba pasó a fallar). qwen-2B
genera términos imprecisos ("comit selecto", "interente") que diluyen la recuperación.
✅ El guardrail anti-invención funcionó (0 citas inventadas).

## DIAGNÓSTICO DECISIVO (corrige la hipótesis)

Verificación: ¿la regla está en el top-20 denso?
```
Art 16.3 (comprador nivel)  → ❌ NO está  → problema de RECUPERACIÓN
Art 100.a (empresa Estado)  → ✅ pos 3    → SE RECUPERA, pero el RAG dijo "No está"
fiel cumplimiento           → ✅ pos 1    → SE RECUPERA, pero el RAG dijo "No está"
```

**Conclusión: en 2 de 3 casos la regla SÍ se recupera, pero qwen-2B (generador) dice
"No está" igual → NO RAZONA: no conecta el escenario con la regla que tiene delante.**

| Causa | Casos | Solución |
|---|---|---|
| LLM no razona (tiene la regla, no la aplica) | 2/3 | LLM mayor / prompt razonador |
| Embedder no recupera (Art 16.3) | 1/3 | query rewriting / mejor embedder |

**El cuello de botella real es el LLM pequeño (qwen-2B), no el retrieval.** El query
rewriting solo atacaba 1/3 del problema.

## Solución PROBADA: llama3.2:3b + prompt razonador → 2/7 a 7/7 ✅

Se cambió qwen-2B → llama3.2:3b y el prompt extractivo → prompt razonador
(identificar regla → aplicar al caso → concluir). Resultado: **7/7 conclusiones correctas**.

```
qwen-2B + prompt extractivo:   2/7 correctas
llama3.2 + prompt razonador:   7/7 conclusiones correctas
```

### Hallazgos finales
1. **El cuello de botella ERA el LLM**, no el retrieval ni el chunking (siempre estuvieron
   bien). Las reglas que qwen "no encontraba" (Art 100.a, garantía), llama las aplicó.
2. **🛡️ El guardrail anti-invención funcionó**: llama acertó las reglas pero alucinó 2
   NÚMEROS de artículo (citó "Art 119" y "Art 90" ausentes del contexto) → el guardrail los
   detectó como no respaldados. Patrón clásico: el LLM recuerda la regla pero inventa el
   número → el guardrail lo marca para verificación.
3. **Trade-off razonamiento↔cautela**: el prompt razonador hizo divagar en la trampa
   ("podemos inferir...") pero la conclusión final fue correcta (no inventó valor).

### Configuración recomendada para razonamiento jurídico
- LLM: llama3.2:3b (o mayor, p.ej. nemotron-cloud, para casos más complejos).
- Prompt: razonador (regla→aplicar→concluir).
- Guardrail de citas SIEMPRE activo (el LLM alucina números de artículo aunque acierte la regla).

---

## Chunking jerárquico por artículos (2026-06-09)

Se implementó chunking jerárquico (`rag/chunk_jerarquico.py`): cada artículo con su contexto
`[TÍTULO > CAPÍTULO] Artículo N. Nombre`, tablas intactas. 1047 chunks (vs 912 tablas-intactas).

```
config                          conclusiones   citas inventadas
tablas-intactas + llama         7/7            2 (Art 119, 90)
jerárquico + llama              6/7            0 ✅
```

**Hallazgo clave:** el chunking jerárquico ELIMINÓ las citas inventadas — cada chunk lleva su
`Artículo N` en el encabezado → el LLM copia el número real (no lo inventa). Crítico para
validación normativa (TDR Assistant). Trade-off: la #1 (comprador básico) falló porque al
dividir más fino, el numeral 16.3 quedó en un chunk que no se recuperó (recall más sensible).

**Síntesis recomendada:** chunking jerárquico + recuperación "parent-article" (embeber por
numeral, pero recuperar el artículo COMPLETO) → citas fiables + contexto completo. Pendiente.

## Parent-article retrieval — PROBADO (paso 1, 2026-06-09)

Implementado (`chunk_parent_article` en `rag/chunk_jerarquico.py` + modo `chunking="parent"` en
`rag_full.py`): se EMBEBEN 2136 hijos pequeños (numerales/párrafos con encabezado del artículo →
precisión) que apuntan a 390 ARTÍCULOS-PADRE completos; al recuperar se devuelve el artículo
íntegro (contexto). LLM = llama3.2:3b (sin cambios), sin conexión al tdr. Test: `rag/test_rag_parent.py`.

```
config                       conclusiones   citas inventadas   recall #1 (Art 16.3)
tablas-intactas + llama      7/7            2 (Art 119, 90)    n/a (sin jerarquía)
jerárquico + llama           6/7            0 ✅               ❌ NO recupera Art 16
parent-article + llama       ~5/7           0 ✅               ✅ Art 16 completo en pos 1
```

**Lo que resolvió:**
- 🎯 **Recall de #1 ARREGLADO**: el Art 16 completo (con el 16.3 que gobierna el caso) llega en
  posición 1. Antes el jerárquico fino ni lo recuperaba.
- 🛡️ **0 citas inventadas** (el encabezado del padre lleva el número real).

**Lo que destapó (el cuello de botella se movió al LLM):**
- **#1 dejó de ser fallo de retrieval y pasó a ser de RAZONAMIENTO**: llama tenía el 16.3 casi
  calcado del caso en contexto y lo ignoró (citó 59.3 renuncia y 16.4 responsable DEC) → dijo
  "No está". Un modelo de 3B no entresaca el numeral que gobierna dentro de un artículo completo.
- **#5 regresionó**: traer el artículo completo metió la EXCEPCIÓN (Art 91, requerir al siguiente
  postor) en contexto y llama se enganchó a ella en vez de la regla (88/113 garantía indispensable).
- **#4 quedó parcial**: identificó el tope del 10% pero no calculó el S/10,000 (antes sí lo hacía).

**Conclusión:** parent-article hace lo que debía (recuperación correcta + citas 100% fiables);
con el retrieval ya resuelto, **el techo es inequívocamente el LLM de 3B**. Más contexto sube el
recall pero añade distractores (otros numerales, excepciones) que el modelo pequeño no filtra.
→ Próximo paso natural: subir el LLM (llama3.1:8b / qwen2.5:7b / nemotron-cloud) MANTENIENDO
parent-article + guardrail, o afinar el prompt para forzar el barrido numeral-a-numeral.

## OCI Command A (cohere.command-a-03-2025) — PROBADO (2026-06-10) ✅ ROMPE EL TECHO

Se mantuvo TODO el retrieval (parent-article + reranker) y se cambió SOLO el generador:
llama3.2:3b local → **Command A en OCI Generative AI** (región sa-saopaulo-1, on-demand).
Código: `rag/oci_genai.py` (cliente) + `backend="oci"` en `rag_full.py`. Test: `rag/test_rag_oci.py`.

```
config                          conclusiones   citas inventadas   recall #1 (Art 16.3)
qwen-2B + extractivo            2/7            —                  ❌
llama3.2:3b + tablas-intactas   7/7            2 (Art 119, 90)    n/a
jerárquico + llama             6/7            0 ✅               ❌ no recupera Art 16
parent-article + llama         ~5/7           0 ✅               ✅
parent-article + Command A     7/7 ✅         0 ✅               ✅  ← junta todo
```

**Lo decisivo:** es la PRIMERA config que junta las tres cosas a la vez —7/7 razonamiento,
0 citas inventadas y recall correcto— rompiendo el trade-off que tenía el 3B:
- **#1 (comprador básico)** que NINGUNA config anterior acertó (qwen no razonaba, llama-3B no
  entresacaba el 16.3 dentro del artículo completo) → Command A lo resolvió: "No, Art 16.3".
- **#5 (garantía)** que regresionaba con parent+llama por engancharse a la excepción (Art 91)
  → Command A no se distrajo: citó 88.1.a + 113.1 y concluyó bien.
- **#4 (penalidad)** que llama dejaba parcial → Command A calculó el S/10,000 (Art 119.2).
- **#7 (trampa BCRP)** → no alucinó.

**Confirma el diagnóstico previo:** el cuello de botella SIEMPRE fue el LLM, no el retrieval ni
el chunking. Con el retrieval ya resuelto (parent-article) y un LLM grande, el techo se levanta.

⚠️ **Latencia variable** del endpoint on-demand: respuestas entre 5s y 39s (sin correlación con
el largo). Para producción evaluar throughput dedicado o caché. ⚠️ **El guardrail de citas sigue
siendo imprescindible** (Command A alucina contenido sin contexto: sin RAG confundió la Ley 32069
con discapacidad); aquí salió limpio porque generó SOLO sobre el contexto recuperado.

## Prototipo 2 — Validación Normativa de TDR — CONSTRUIDO y PROBADO (2026-06-10) ✅ 3/3

Flujo objetivo: cada sección de un TDR tiene una INDICACIÓN (lo que la DGA exige); se inyecta
como CONTEXTO PREVIO junto con lo REDACTADO, el RAG recupera los artículos del Reglamento y
emite veredicto CUMPLE/NO CUMPLE/PARCIAL + artículo. Código: método `RAG.validar(seccion, indicacion)`
+ `PROMPT_VALIDACION` en `rag_full.py`. Test: `rag/test_validacion_tdr.py` (Command A + parent-article).

```
sección TDR (indicación DGA)                 esperado     veredicto    artículo citado
comité con cert. BÁSICA                       NO CUMPLE    NO CUMPLE ✅  16.3
garantía fiel cumplimiento indispensable      CUMPLE       CUMPLE ✅     113.1
penalidades acumulables hasta 20%             NO CUMPLE    NO CUMPLE ✅  119.2
```

**3/3 veredictos correctos, 0 citas no respaldadas (guardrail limpio), motivos concretos** (ej:
"la sección exige básico, el Art 16.3 exige intermedio/avanzado"; "20% excede el tope del 10%").
El formato estructurado VEREDICTO/MOTIVO/ARTÍCULO se parsea de forma fiable. Latencia on-demand
variable (3.6s–35.9s). **Validado:** el motor (parent-article + Command A + guardrail) sirve para
la validación normativa de TDRs, no solo para Q&A. Pendiente: set de prueba más amplio con
secciones reales de TDR y casos PARCIAL/borde; query de retrieval afinada por tipo de sección.

## Validación de un TDR REAL — PROBADO (2026-06-10) · 2/3 + 1 falso positivo revelador

TDR real (servicio de coffee break para capacitaciones de salud, estructura DGA de 24 secciones,
`c:\Proyectos\tdr\tdr_coffee_break_capacitacion_salud.txt`). Se parsea por secciones romanas, se
eligen 3 con regla normativa concreta y se validan. Código: `rag/validar_tdr_real.py`.

```
sección TDR              veredicto    art. citado    evaluación
X. Conformidad           CUMPLE       144.3/144.4    ✅ correcto (7 y 3 días dentro del máximo legal)
XVII. Penalidad por mora NO CUMPLE    120.1/119.2    ✅ hallazgo REAL de calidad (ver abajo)
XVIII. Otras penalidades CUMPLE       119.2          ❌ FALSO POSITIVO (debió ser PARCIAL/NO CUMPLE)
```

**✅ XVII — hallazgo de calidad real:** la redacción del TDR remite vagamente ("dividir el monto
contractual entre el factor que corresponda... conforme a la fórmula prevista en la normativa")
sin especificar el factor F ni el tope del 10%. Command A lo marcó como deficiente citando la
fórmula (Art 120) y el tope (119.2). Es exactamente el tipo de defecto que un revisor humano
puede pasar por alto.

**❌ XVIII — falso positivo (el límite del sistema):** el Art 119.2 topa la **SUMA** de mora +
otras penalidades al 10%. El TDR topa SOLO "otras penalidades" al 10%, dejando la mora aparte →
la suma podría llegar al 20%. Pese a tener el Art 119.2 recuperado Y la indicación explícita
("la SUMA de TODAS las penalidades no debe superar el tope"), Command A leyó "10%" en ambos lados
y concluyó CUMPLE. **Fallo de razonamiento fino: no distinguió "tope por categoría" de "tope a la
suma conjunta".** El guardrail no lo detecta (la cita 119.2 SÍ está en el contexto; el error es de
interpretación, no de invención).

**Lección para producción:** el guardrail de citas (0 citas inventadas en las 3) no cubre errores
de interpretación de cuantificadores. Para reglas con "suma vs cada uno", "máximo vs mínimo",
"y vs o" conviene reforzar el prompt (chequeo explícito del cuantificador) o un verificador
adversarial de segundo paso. El motor recupera y fundamenta bien; el matiz lógico fino sigue
siendo el frente de mejora.

### Opción A — prompt reforzado con CHEQUEO DE CUANTIFICADORES → corrige el falso positivo ✅

Se añadió al `PROMPT_VALIDACION` un paso obligatorio de "CHEQUEO DE CUANTIFICADORES Y ALCANCE"
(ámbito del límite: suma/total vs cada uno; máx/mín; y/o; cobertura; "coincidir en la cifra NO
basta, debe coincidir el ÁMBITO"). Re-corrida sobre el MISMO TDR real:

```
sección TDR              prompt v1      prompt v2 (reforzado)   tiempo
X. Conformidad           CUMPLE ✅      CUMPLE ✅               7.7s
XVII. Penalidad mora     NO CUMPLE ✅   NO CUMPLE ✅            36.6s
XVIII. Otras penalidades CUMPLE ❌      PARCIAL ✅ (corregido)  5.0s
```

**XVIII corregido:** ahora dicta PARCIAL con el motivo exacto —"solo limita las OTRAS penalidades
al 10%, sin considerar la SUMA de mora + otras como exige el Art 119.2"—. El refuerzo NO causó
regresión en X ni XVII (siguen correctos). 0 citas inventadas. → **3/3 con el prompt reforzado.**
Trade-off menor observado: el motivo de XVII se desplazó hacia el tope conjunto (perdió la mención
al factor F de la fórmula del Art 120 que daba la v1); el veredicto sigue correcto. Para un
fundamento más rico convendría el verificador adversarial de 2º paso (opción B), aún pendiente.

**Tiempos (parent-article + Command A, 2026-06-10):** init RAG 74.8s (import torch + embeber 2136
hijos 57.7s + reranker); validación 3 secciones 49.3s; TOTAL 124.1s. Mediana por validación ~7s,
pero la latencia on-demand de OCI mete una cola larga recurrente (XVII = 36.6s vs 5–8s las otras).

## Diagnóstico de latencia — la cola larga es un BUG del chunker (2026-06-10)

¿De dónde salen los ~35s recurrentes? Se midió aislando cada etapa (`rag/diag_latencia_oci.py`,
`rag/diag_latencia_validacion.py`):

```
- OCI puro (8 llamadas idénticas, max_tokens=150): 2.2–3.1s, ESTABLE, 0 colas  → NO es el endpoint
- retrieve (embed query + FAISS + reranker GPU):   1.3–2.0s constante           → NO es el retrieval
- LLM por sección:  X=4.4s (ctx 16k chars)  XVIII=3.5s (ctx 10k)  XVII=35.4s (ctx 516k!) → SÍ, el prefill
```

**Causa raíz:** el chunker `parent-article` (`chunk_jerarquico.py`) devuelve el artículo completo
entre un `Artículo N` y el siguiente. El **padre #389 mide 507.440 chars (44% del documento, 223
tablas)** vs mediana 1.203 chars: el `Artículo 389` (último numerado) se traga TODO el bloque de
anexos/formatos posterior porque no empiezan con "Artículo N" y el regex no corta. La query de
penalidades matchea un hijo de ese mega-padre (los anexos traen tablas con %/montos) → se devuelven
130k tokens → 35s de prefill. **Doble daño:** lento/caro Y degrada el razonamiento (el Art 119/120
real queda ahogado entre los anexos → es justo XVII donde el motivo se desvió).

**FIX APLICADO (causa raíz, fina + cap) — 2026-06-10 ✅:** en `chunk_parent_article` se generalizó
la "unidad-padre": además de `Artículo N`, abren unidad `DISPOSICIONES COMPLEMENTARIA(S)` y `ANEXO`,
y en la zona post-articulado CADA heading markdown (`#…`) abre sub-unidad (con contexto `[ANEXO II]`,
etc.); + **cap de seguridad** `MAX_PARENT=8000` que trocea cualquier padre que exceda (tablas
intactas + párrafos). Bug colateral encontrado y corregido: `_split_parrafos` con `overlap=0`
hacía `a[-0:]` = cadena COMPLETA → duplicaba contenido (hijos 2136→19039); fix: `a[-overlap:] if
overlap else ""`.

Resultado (re-chunkeo + re-embed, sin re-OCR): padre más grande **507.440 → 10.114 chars**;
390→593 padres; hijos 2103 (estable); suma de padres ≈ documento (sin duplicación). Validación
del TDR real: **XVII 36.6s → 4.8s (≈8×)**, validación total **49.3s → 16.5s (3×)**. Además mejoró
la CALIDAD del razonamiento de XVII (contexto limpio sin los anexos ahogando el Art 119/120):
pasó de `NO CUMPLE` con motivo desviado a `PARCIAL` preciso (reconoce la fórmula del Art 120.1 y
señala el tope faltante del 119.2). 0 citas inventadas. Código: `chunk_jerarquico.py`.

## Conexión con el proyecto: TDR Assistant (c:\Proyectos\tdr)
Este RAG del Reglamento es el motor del **Prototipo 2 (Validación Normativa)** del TDR Assistant.
El chunking jerárquico + citas fiables + Command A (OCI) cubren exactamente lo que necesita para
validar TDRs citando el artículo correcto del reglamento.

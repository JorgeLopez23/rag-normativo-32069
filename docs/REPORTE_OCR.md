# Reporte consolidado — Evaluación de motores OCR / extracción para RAG

**Proyecto:** RAG documental (rag-normativo-32069)
**Fecha:** 2026-06-08
**Hardware:** NVIDIA RTX 4070 SUPER (12 GB VRAM) · WSL2
**Objetivo:** elegir el motor de **carga/extracción** de documentos (texto + tablas) para el pipeline RAG, priorizando calidad, ausencia de alucinación y licencia apta para uso comercial.

---

## 1. Resumen ejecutivo

Se evaluaron **6 motores** sobre 3 documentos reales en español (recepción imagen rotada, contrato a 2 columnas con tablas, y reglamento legal a 3 columnas).

> ### 🏆 Recomendación: **MinerU**
> Combina **calidad de tablas nivel-Marker** (recuperó una fila que PP-Structure perdió), **auto-rotación** (mejor que Marker), **licencia libre** (basada en Apache 2.0) y **cero alucinación**.
>
> **Alternativa 100% limpia de licencia:** PP-Structure (Apache 2.0), con una capa de validación determinística para tablas difíciles.

---

## 2. Documentos de prueba

| Documento | Páginas | Tipo / reto | Notas |
|---|---|---|---|
| `recepcion W-13555 (3).pdf` | 1 | **PDF imagen rotado 90°** | Formulario; tablas sin bordes; datos: PROVEEDOR EJEMPLO S.A.C., 580.00, Total 1,160.00 |
| `contrato pagina 3.pdf` | 1 | **2 columnas + 6 tablas** | Tabla "Hito" con 4 filas (la fila 4 es la prueba difícil) |
| `2364207-1-5paginas.pdf` | 5 | **3 columnas** (El Peruano) | Reglamento legal; Art. 1→17; prueba de orden de lectura |

---

## 3. Tiempos de procesamiento (segundos)

| Motor | Recepción (1p img) | Contrato (1p 2-col) | 2364207 (5p 3-col) | Ejecución |
|---|---|---|---|---|
| **Oracle DU** | 2.6 (2.6–22.5 variable) | 3.6 | 11.2 | ☁️ Cloud |
| **MinerU** | ~10–15 (auto-rotó) | ~3 (+7.5 init) | rápido | 🖥️ GPU local |
| **Marker** | 11.5 / 15.4 (enderezado) | 7.4 | 5.6 | 🖥️ GPU local |
| **PP-Structure** | 8.3 (300dpi) | 5.6 | 16.8 | 🖥️ GPU local |
| deepseek-ocr | 19.6 | 7.1 | parcial | 🖥️ GPU local |
| granite-vision | 74.7 | 38.1 | parcial | 🖥️ GPU local |

> Los motores locales tienen **carga inicial de modelos** (one-time): Marker ~5s desde caché (242s la 1ª descarga), MinerU ~7.5s, PP-Structure similar. Oracle es cloud (sin carga local, pero latencia de red variable).

---

## 4. Calidad por característica

| Característica | MinerU | Marker | PP-Structure | Oracle DU | deepseek/granite |
|---|---|---|---|---|---|
| Texto español | ✅ | ✅ | ✅ | ✅ 0.97 | 🔴 alucina |
| **Tablas en español** | ✅ | ✅ | ✅ | ❌ **solo inglés** | ❌ |
| **Tabla difícil (Hito 4)** | ✅ **4 filas** | ✅ 4 filas | ❌ perdió fila | ❌ | ❌ |
| Tablas inline (posición) | ✅ | ✅ | manual | ❌ | ❌ |
| Orden multi-columna (3 col) | ✅ | ✅ | ⚠️ | ✅ | ⚠️ |
| **Auto-rotación** | ✅ | ❌ pre-rotar | ❌ | ✅ | ❌ |
| Formato salida | HTML | **Markdown** | HTML | texto plano | texto |
| **¿Alucina datos?** | ✅ No | ✅ No | ✅ No | ✅ No | 🔴 **Sí** |

### Pruebas clave (verdad de terreno)

- **Proveedor real = PROVEEDOR EJEMPLO S.A.C. · Sub Total = 580.00 · Total = 1,160.00**
  - ✅ Acertaron: Oracle, MinerU, Marker, PP-Structure
  - 🔴 Alucinaron: deepseek ("Pavila Wener", 560), granite ("NEVADA", 590)
- **Tabla Hito (4 filas, % suman 100%)**
  - ✅ MinerU y Marker → 4 filas correctas (Hito 4: Cierre de Proyecto, 10%, 1,130)
  - ❌ PP-Structure → fusionó filas 3-4 ("4,520 1,130"), perdió el Hito 4 (no se arregló ni a 300 DPI; es el modelo de estructura, no la resolución)
- **3 columnas** → MinerU y Marker mantuvieron el orden de lectura (Art. 1→17)

---

## 5. Licencias (factor decisivo para uso comercial)

| Motor | Licencia | Comercial libre | Notas |
|---|---|---|---|
| **MinerU** | MinerU Open Source License (basada Apache 2.0) | ✅ Sí | *Custom* — leer términos exactos |
| **PP-Structure** | Apache 2.0 | ✅ **Sí, sin restricción** | La más limpia, sin copyleft |
| **Marker** | Modelos: Rail-M · Código: GPL-3.0 | 🔴 **Restringido** | Gratis solo <$2M revenue/funding; cláusula de no-competencia; atribución obligatoria; código copyleft |
| Oracle DU | Servicio cloud de pago | 💲 Sí (de pago) | **Table extraction NO soporta español** (limitación oficial) |
| deepseek/granite | Libres (vía Ollama) | ✅ Sí | Pero **alucinan** → descartados |

### Hallazgos de licencia importantes
- **Oracle Table Extraction = solo inglés** (confirmado en [docs oficiales](https://docs.oracle.com/en-us/iaas/Content/document-understanding/using/pretrained_doc_table_extraction.htm); error `FEATURE_NOT_SUPPORTED` en español).
- **Marker** tiene umbral contradictorio en sus propios docs ($2M en README vs $5M en MODEL_LICENSE) + cláusula de **no-competencia** que aplica sin importar el revenue. Alojar en local **NO** exime de la licencia.
- **PyMuPDF / PyMuPDF4LLM** son **AGPL** (también restrictivo) — relevante porque `pymupdf` se usa en los scripts auxiliares.

---

## 6. Veredicto

```
┌─────────────────┬──────────┬───────────┬─────────────┬──────────────────┐
│ Motor           │ Calidad  │ Rotación  │ Licencia    │ Veredicto        │
├─────────────────┼──────────┼───────────┼─────────────┼──────────────────┤
│ MinerU          │ ⭐⭐⭐    │ auto ✅   │ libre ✅    │ ⭐ GANADOR       │
│ Marker          │ ⭐⭐⭐    │ manual    │ 🔴 restring.│ calidad, licencia│
│ PP-Structure    │ ⭐⭐     │ manual    │ Apache ✅   │ alt. libre limpia│
│ Oracle DU       │ ⭐⭐     │ auto ✅   │ 💲 + idioma │ texto, no tablas │
│ deepseek/granite│ 🔴       │ —         │ libre       │ alucinan ❌      │
└─────────────────┴──────────┴───────────┴─────────────┴──────────────────┘
```

**Decisión recomendada:**
1. **MinerU** como motor principal (mejor calidad + libre + auto-rotación).
2. **PP-Structure** como respaldo 100% Apache 2.0 (+ validación determinística para tablas difíciles).
3. **Oracle DU** solo si se necesita su OCR de texto en español de muy alta confianza (no para tablas).
4. **Evitar** deepseek/granite (alucinan montos — inaceptable en documentos financieros/legales).

---

## 7. Estructura de archivos (`DOCS/carga/`)

```
carga/
├── REPORTE_OCR.md            ← este reporte
├── mineru_out/               ← resultados MinerU (motor ganador)
├── marker_out/               ← resultados Marker
├── paddle_out/               ← resultados PP-Structure
├── oci_out/                  ← resultados Oracle DU (texto + layout)
├── ocr_out/                  ← resultados deepseek / granite (VLM)
├── hybrid_out/               ← híbrido Oracle+PP-Structure (tablas inline)
└── recepcion_enderezada.pdf  ← artefacto (recepción pre-rotada para Marker)
```

### Scripts de prueba (en `dev/rag/`)
| Script | Motor |
|---|---|
| `ocr_bench.py` | deepseek-ocr / granite-vision (Ollama VLM) |
| `oci_ocr.py` | Oracle DU — extracción de texto |
| `oci_layout.py` | Oracle DU — layout analysis (clasificación, KV, tablas) |
| `paddle_struct.py` | PP-StructureV3 (PaddleOCR) |
| `marker_test.py` | Marker |
| `hybrid_ocr.py` | Pipeline híbrido Oracle + PP-Structure (tablas inline por coordenadas) |
| *(MinerU vía CLI)* | `mineru -p <pdf> -o <out> -b pipeline -l latin` |

### Entornos virtuales
| venv | Motor / uso |
|---|---|
| `v` | RAG base + Oracle SDK (`oci`) + pypdf/pymupdf |
| `v_paddle` | PaddleOCR / PP-Structure |
| `v_marker` | Marker (marker-pdf + surya) |
| `v_mineru` | MinerU |

---

## 8. Próximos pasos sugeridos

1. Montar el **loader RAG sobre MinerU** (PDF → markdown MinerU → chunking → FAISS).
2. Añadir **validación determinística de tablas** (regla "% suman 100%", split de celdas multi-valor) como red de seguridad.
3. Definir paso de **auto-rotación** previo para documentos escaneados (MinerU ya lo hace; verificar casos límite).

"""
ocr_bench.py — Compara modelos OCR/visión sobre PDFs: TIEMPO + CALIDAD.

Para cada modelo:
  PDF --[PyMuPDF: rasteriza página a PNG]--> imagen --[Ollama VLM]--> texto

- Mide el tiempo de cada página y calcula tokens/s.
- Guarda el texto extraído en  DOCS/ocr_out/<modelo>/<pdf>_pN.txt  para revisar la calidad.
- Itera por MODELO (no por página) para no recargar el VLM en VRAM constantemente.

Ejecutar:  python rag/ocr_bench.py
"""
import base64, json, os, time, urllib.request
from pathlib import Path

import fitz  # PyMuPDF

OLLAMA = "http://localhost:11434"
MODELOS = ["deepseek-ocr:3b", "granite3.2-vision:latest"]
DPI = 200  # resolución del render (más alto = más nítido pero más lento)
PROMPT = ("Extrae y transcribe TODO el texto de este documento exactamente como "
          "aparece, respetando el orden de lectura. No añadas comentarios.")
_DOCS_DIR = Path(os.environ.get("RAG_DOCS_DIR", Path(__file__).resolve().parent.parent.parent / "data" / "docs"))
OUT = _DOCS_DIR / "ocr_out"

# (ruta, páginas 0-indexed o None = todas)
DOCS = [
    (str(_DOCS_DIR / "recepcion W-13555 (3).pdf"), None),
    (str(_DOCS_DIR / "contrato pagina 3.pdf"), None),
    (str(_DOCS_DIR / "2364207-1-5paginas.pdf"), [0, 1]),  # muestra de 2 págs
]


def paginas_png(ruta, sel):
    """Devuelve [(n_pagina, png_base64), ...] de un PDF."""
    doc = fitz.open(ruta)
    nums = range(len(doc)) if sel is None else sel
    out = []
    for n in nums:
        pix = doc[n].get_pixmap(dpi=DPI)
        out.append((n, base64.b64encode(pix.tobytes("png")).decode()))
    return out


def ocr(modelo, img_b64):
    payload = {
        "model": modelo, "prompt": PROMPT, "images": [img_b64],
        "stream": False, "options": {"temperature": 0}, "keep_alive": "5m",
    }
    req = urllib.request.Request(
        f"{OLLAMA}/api/generate", data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    t = time.perf_counter()
    d = json.load(urllib.request.urlopen(req, timeout=600))
    dt = time.perf_counter() - t
    return d.get("response", ""), dt, d


def main():
    # Pre-rasterizar todas las páginas una sola vez (igual para ambos modelos)
    tareas = []
    for ruta, sel in DOCS:
        for n, b64 in paginas_png(ruta, sel):
            tareas.append((Path(ruta).stem, n, b64))
    print(f"Páginas a procesar: {len(tareas)} | modelos: {len(MODELOS)} | DPI={DPI}\n")

    filas = []
    for modelo in MODELOS:
        print(f"\n{'='*64}\n MODELO: {modelo}\n{'='*64}")
        ocr(modelo, tareas[0][2])  # warmup: cargar VLM en VRAM (no se mide)
        carpeta = OUT / modelo.replace(":", "_").replace("/", "_")
        carpeta.mkdir(parents=True, exist_ok=True)
        for doc, n, b64 in tareas:
            try:
                texto, dt, meta = ocr(modelo, b64)
            except Exception as e:
                print(f"  ⚠️ {doc} p{n}: error {e}")
                filas.append((modelo, doc, n, None, None, None)); continue
            toks = meta.get("eval_count", 0)
            tps = toks / (meta.get("eval_duration", 1) / 1e9) if meta.get("eval_duration") else 0
            (carpeta / f"{doc}_p{n}.txt").write_text(texto, encoding="utf-8")
            filas.append((modelo, doc, n, dt, len(texto), tps))
            print(f"  ✓ {doc[:28]:28} p{n}: {dt:6.1f}s | {len(texto):5} chars | {tps:5.1f} tok/s")

    # Resumen
    print(f"\n{'='*78}\n RESUMEN (tiempo + volumen de texto detectado)\n{'='*78}")
    print(f"{'MODELO':<26}{'DOCUMENTO':<22}{'pág':>4}{'seg':>8}{'chars':>8}{'tok/s':>8}")
    print("-" * 78)
    for m, doc, n, dt, ch, tps in filas:
        if dt is None:
            print(f"{m:<26}{doc[:20]:<22}{n:>4}   ERROR"); continue
        print(f"{m:<26}{doc[:20]:<22}{n:>4}{dt:>8.1f}{ch:>8}{tps:>8.1f}")
    print("-" * 78)
    print(f"\nTextos completos guardados en: {OUT}")


if __name__ == "__main__":
    main()

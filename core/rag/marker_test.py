"""
marker_test.py — Prueba Marker (datalab-to/marker) sobre los PDFs.

Marker usa los modelos Surya (deep learning) para layout + OCR + tablas y produce
Markdown. SIN --use_llm => determinista (no alucina como un LLM generativo).

Salida en  DOCS/marker_out/<doc>.md . Mide el tiempo por documento.

Ejecutar:  TORCH_DEVICE=cuda v_marker/bin/python rag/marker_test.py
"""
import time, os, re
from pathlib import Path

os.environ.setdefault("TORCH_DEVICE", "cuda")  # usar GPU

from marker.converters.pdf import PdfConverter
from marker.models import create_model_dict
from marker.output import text_from_rendered

_DOCS_DIR = Path(os.environ.get("RAG_DOCS_DIR", Path(__file__).resolve().parent.parent.parent / "data" / "docs"))
OUT = _DOCS_DIR / "marker_out"
DOCS = [
    str(_DOCS_DIR / "recepcion W-13555 (3).pdf"),
    str(_DOCS_DIR / "contrato pagina 3.pdf"),
    str(_DOCS_DIR / "2364207-1-5paginas.pdf"),
]


def contar_tablas(md: str) -> int:
    html = len(re.findall(r"<table", md))
    # tablas markdown: líneas separadoras tipo |---|---|
    mark = len(re.findall(r"\n\s*\|[\s:|-]+\|\s*\n", md))
    return html + mark


def main():
    import torch
    print(f"GPU disponible: {torch.cuda.is_available()} | device={os.environ.get('TORCH_DEVICE')}")
    print("Cargando modelos Surya... (descarga la 1ª vez, puede tardar)")
    t0 = time.perf_counter()
    converter = PdfConverter(artifact_dict=create_model_dict())
    print(f"Modelos listos en {time.perf_counter()-t0:.1f}s\n")

    OUT.mkdir(parents=True, exist_ok=True)
    filas = []
    for ruta in DOCS:
        p = Path(ruta)
        t = time.perf_counter()
        rendered = converter(str(ruta))
        text, _, images = text_from_rendered(rendered)
        dt = time.perf_counter() - t
        (OUT / f"{p.stem}.md").write_text(text, encoding="utf-8")
        nt = contar_tablas(text)
        filas.append((p.name, dt, len(text), nt, len(images or {})))
        print(f"  ✓ {p.name[:30]:30} {dt:6.1f}s | {len(text):6} chars | ~{nt} tablas | {len(images or {})} imgs")

    print(f"\n{'='*70}\n RESUMEN — Marker (Surya, sin LLM)\n{'='*70}")
    print(f"{'DOCUMENTO':<34}{'seg':>8}{'chars':>8}{'tablas':>8}")
    print("-" * 70)
    for name, dt, ch, nt, ni in filas:
        print(f"{name[:32]:<34}{dt:>8.1f}{ch:>8}{nt:>8}")
    print(f"\nResultados en: {OUT}")


if __name__ == "__main__":
    main()

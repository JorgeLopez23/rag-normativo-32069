"""
paddle_struct.py — PP-StructureV3 (PaddleOCR) sobre los PDFs, a DPI configurable.

Rasteriza cada página con PyMuPDF a DPI alto (300 por defecto) ANTES de pasarla a
PP-Structure -> separadores de fila más nítidos -> mejor segmentación de tablas.

Salida en  DOCS/paddle_out/<doc>/  (json + markdown). Un *_res.json por página,
en orden (pX) para que el pipeline híbrido los alinee con las páginas de Oracle.

Ejecutar:  v_paddle/bin/python rag/paddle_struct.py [--cpu] [DPI]
"""
import os, sys, time
from pathlib import Path

import fitz  # PyMuPDF
from paddleocr import PPStructureV3

_DOCS_DIR = Path(os.environ.get("RAG_DOCS_DIR", Path(__file__).resolve().parent.parent.parent / "data" / "docs"))
OUT = _DOCS_DIR / "paddle_out"
DOCS = [
    str(_DOCS_DIR / "recepcion W-13555 (3).pdf"),
    str(_DOCS_DIR / "contrato pagina 3.pdf"),
    str(_DOCS_DIR / "2364207-1-5paginas.pdf"),
]
DPI = next((int(a) for a in sys.argv[1:] if a.isdigit()), 300)


def contar(res_json: dict):
    if isinstance(res_json.get("res"), dict):
        res_json = res_json["res"]
    tablas = res_json.get("table_res_list") or []
    boxes = (res_json.get("layout_det_res") or {}).get("boxes") or []
    labs = {}
    for b in boxes:
        labs[b.get("label", "?")] = labs.get(b.get("label", "?"), 0) + 1
    return len(tablas), len(boxes), labs


def main():
    dev = "cpu" if "--cpu" in sys.argv else "gpu"
    print(f"PP-StructureV3 device={dev} | DPI={DPI} (descarga modelos la 1ª vez)\n")
    pipeline = PPStructureV3(
        device=dev, use_doc_orientation_classify=True, use_doc_unwarping=False,
    )
    OUT.mkdir(parents=True, exist_ok=True)

    filas = []
    for ruta in DOCS:
        p = Path(ruta)
        carpeta = OUT / p.stem
        # limpiar resultados previos para no mezclar DPIs
        if carpeta.exists():
            for f in carpeta.glob("*"):
                if f.is_file():
                    f.unlink()
        carpeta.mkdir(parents=True, exist_ok=True)

        doc = fitz.open(ruta)
        t = time.perf_counter()
        tot_tab = tot_reg = 0
        labels = {}
        for i in range(len(doc)):
            pix = doc[i].get_pixmap(dpi=DPI)
            img_path = f"/tmp/{p.stem}_p{i}.png"
            pix.save(img_path)
            for res in pipeline.predict(input=img_path):
                res.save_to_json(save_path=str(carpeta))
                res.save_to_markdown(save_path=str(carpeta))
                nt, nr, labs = contar(res.json)
                tot_tab += nt; tot_reg += nr
                for k, v in labs.items():
                    labels[k] = labels.get(k, 0) + v
        dt = time.perf_counter() - t
        filas.append((p.name, dt, len(doc), tot_tab, tot_reg, labels))
        print(f"  ✓ {p.name[:30]:30} {dt:6.1f}s | {len(doc)} pág | {tot_tab} tablas | {tot_reg} regiones")

    print(f"\n{'='*72}\n RESUMEN — PP-StructureV3 @ {DPI} DPI\n{'='*72}")
    for name, dt, npag, nt, nr, labs in filas:
        print(f"{name[:32]:<34}{dt:>6.1f}s  {npag}p  {nt} tablas  {nr} regiones")
    print(f"\nResultados en: {OUT}")


if __name__ == "__main__":
    main()

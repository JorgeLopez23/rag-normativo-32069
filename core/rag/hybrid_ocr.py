"""
hybrid_ocr.py — Pipeline HÍBRIDO Oracle DU (texto) + PP-Structure (tablas),
con TABLAS INLINE (Enfoque A: fusión por coordenadas).

Idea: Oracle entrega las líneas de texto en orden de lectura (respeta columnas).
Cada tabla de PP-Structure tiene su caja de coordenadas. Recorremos las líneas de
Oracle en orden e INSERTAMOS cada tabla justo donde Oracle entra en su región ->
la tabla queda en su posición real, sin doble lectura (las líneas internas se omiten).

Estrategia de venvs: Oracle corre aquí (venv `v`); de PP-Structure se reutiliza el
JSON generado antes en `v_paddle` (table_res_list: pred_html + cell_box_list).

Ejecutar:  python rag/hybrid_ocr.py ["ruta.pdf"]
"""
import base64, configparser, glob, json, os, sys, time
from pathlib import Path

import oci

_REPO_ROOT = Path(__file__).resolve().parent.parent.parent
_DOCS_DIR = Path(os.environ.get("RAG_DOCS_DIR", _REPO_ROOT / "data" / "docs"))
_OCI_DIR = Path(os.environ.get("OCI_CONFIG_DIR", _REPO_ROOT / "oci" / "config"))

DOC = sys.argv[1] if len(sys.argv) > 1 else str(_DOCS_DIR / "recepcion W-13555 (3).pdf")
PADDLE_DIR = _DOCS_DIR / "paddle_out"
OUT = _DOCS_DIR / "hybrid_out"
OCI_CONFIG = str(_OCI_DIR / "config")
OCI_KEY = str(_OCI_DIR / "key.pem")
ENV_FILE = str(_OCI_DIR / ".env")
MARGEN = 0.015  # tolerancia al comparar coordenadas normalizadas


def oracle_lineas(ruta):
    """OCR Oracle -> {page_idx: [(texto, cx, cy)]} con centro normalizado, conf, seg."""
    parser = configparser.ConfigParser(); parser.read(OCI_CONFIG)
    config = dict(parser["DEFAULT"]); config["key_file"] = OCI_KEY
    env = {l.split("=", 1)[0].strip(): l.split("=", 1)[1].strip().strip('"')
           for l in Path(ENV_FILE).read_text().splitlines()
           if "=" in l and not l.strip().startswith("#")}
    client = oci.ai_document.AIServiceDocumentClient(config)
    data = base64.b64encode(Path(ruta).read_bytes()).decode()
    det = oci.ai_document.models.AnalyzeDocumentDetails(
        features=[oci.ai_document.models.DocumentTextExtractionFeature()],
        document=oci.ai_document.models.InlineDocumentDetails(data=data),
        compartment_id=env["COMPARTMENT_ID"])
    t = time.perf_counter()
    r = client.analyze_document(analyze_document_details=det).data
    dt = time.perf_counter() - t
    paginas, confs = {}, []
    for pi, p in enumerate(r.pages or []):
        filas = []
        for ln in (p.lines or []):
            vs = ln.bounding_polygon.normalized_vertices
            cx = sum(v.x for v in vs) / len(vs)
            cy = sum(v.y for v in vs) / len(vs)
            filas.append((ln.text, cx, cy)); confs.append(ln.confidence)
        paginas[pi] = filas
    conf = sum(confs) / len(confs) if confs else 0
    return paginas, conf, dt


def paddle_tablas(stem):
    """{page_idx: [ {'html':..., 'caja':(x1,y1,x2,y2) normalizada} ]} desde table_res_list."""
    out = {}
    for pi, jf in enumerate(sorted(glob.glob(f"{PADDLE_DIR}/{stem}/*_res.json"))):
        d = json.load(open(jf))
        W, H = d.get("width") or 1, d.get("height") or 1
        tablas = []
        for t in (d.get("table_res_list") or []):
            cells = t.get("cell_box_list") or []
            if cells:
                x1 = min(c[0] for c in cells) / W
                y1 = min(c[1] for c in cells) / H
                x2 = max(c[2] for c in cells) / W
                y2 = max(c[3] for c in cells) / H
            else:
                x1, y1, x2, y2 = 0, 0, 1, 1
            tablas.append({"html": t.get("pred_html", ""), "caja": (x1, y1, x2, y2)})
        out[pi] = tablas
    return out


def tabla_de(cx, cy, cajas):
    """Índice de la tabla cuya caja contiene el punto, o None."""
    for i, (x1, y1, x2, y2) in enumerate(cajas):
        if x1 - MARGEN <= cx <= x2 + MARGEN and y1 - MARGEN <= cy <= y2 + MARGEN:
            return i
    return None


def main():
    p = Path(DOC); stem = p.stem
    print(f"📄 {p.name}\n")
    print("① Oracle DU (texto)...")
    oracle, conf, dt_ora = oracle_lineas(DOC)
    print(f"   ✓ confianza {conf:.3f} | {dt_ora:.1f}s")
    print("② PP-Structure (tablas + coordenadas)...")
    paddle = paddle_tablas(stem)
    n_tab = sum(len(v) for v in paddle.values())
    print(f"   ✓ {n_tab} tabla(s)")

    OUT.mkdir(parents=True, exist_ok=True)
    partes = [f"# {stem} — híbrido con tablas INLINE (Oracle DU + PP-Structure)\n"]
    tot_txt = tot_inline = 0
    for pi in sorted(oracle):
        tablas = paddle.get(pi, [])
        cajas = [t["caja"] for t in tablas]
        if len(oracle) > 1:
            partes.append(f"\n## Página {pi+1}\n")
        emitidas = set()
        for (txt, cx, cy) in oracle[pi]:
            idx = tabla_de(cx, cy, cajas)
            if idx is None:
                partes.append(txt); tot_txt += 1
            elif idx not in emitidas:
                partes.append(f"\n{tablas[idx]['html']}\n")  # tabla EN SU POSICIÓN
                emitidas.add(idx); tot_inline += 1
            # línea dentro de tabla ya emitida -> se omite (sin duplicar)
        # tablas sin ninguna línea de Oracle dentro -> al final de la página
        for i, t in enumerate(tablas):
            if i not in emitidas:
                partes.append(f"\n{t['html']}\n")
    salida = "\n".join(partes)
    (OUT / f"{stem}.md").write_text(salida, encoding="utf-8")

    print(f"\n✅ Híbrido con tablas inline -> {OUT / (stem + '.md')}")
    print(f"   líneas de texto: {tot_txt} | tablas insertadas en su posición: {tot_inline}/{n_tab}")


if __name__ == "__main__":
    main()

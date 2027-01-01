"""
oci_layout.py — Oracle Document Understanding con LAYOUT ANALYSIS.

Además del texto (OCR), activa:
  • Clasificación del documento (tipo: RECEIPT, INVOICE, ...)
  • Key-Value extraction (campos semánticos: Proveedor, Total, ...)
  • Table extraction (estructura de tablas)
  • Document Elements (layout/regiones)
y reporta la geometría (bounding boxes) + confianza por línea.

Genera  DOCS/oci_out/<doc>_layout.txt  con el análisis estructural.

Ejecutar:  python rag/oci_layout.py
"""
import base64, configparser, json, os, time
from pathlib import Path

import oci

_REPO_ROOT = Path(__file__).resolve().parent.parent.parent
_DOCS_DIR = Path(os.environ.get("RAG_DOCS_DIR", _REPO_ROOT / "data" / "docs"))
_OCI_DIR = Path(os.environ.get("OCI_CONFIG_DIR", _REPO_ROOT / "oci" / "config"))

OCI_CONFIG = str(_OCI_DIR / "config")
OCI_KEY = str(_OCI_DIR / "key.pem")
ENV_FILE = str(_OCI_DIR / ".env")
OUT = _DOCS_DIR / "oci_out"

DOCS = [
    str(_DOCS_DIR / "recepcion W-13555 (3).pdf"),
    str(_DOCS_DIR / "contrato pagina 3.pdf"),
    str(_DOCS_DIR / "2364207-1-5paginas.pdf"),
]


def load_env(path):
    env = {}
    for line in Path(path).read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            env[k.strip()] = v.strip().strip('"')
    return env


def cliente():
    parser = configparser.ConfigParser()
    parser.read(OCI_CONFIG)
    config = dict(parser["DEFAULT"])
    config["key_file"] = OCI_KEY
    oci.config.validate_config(config)
    return oci.ai_document.AIServiceDocumentClient(config), config


def features_layout():
    """Features de layout que SÍ se pueden combinar en una sola llamada.
    OJO: KeyValueExtraction da error 500 si se combina con otras -> va aparte."""
    import oci.ai_document.models as M
    nombres = [
        "DocumentTextExtractionFeature",
        "DocumentTableExtractionFeature",
        "DocumentClassificationFeature",
        "DocumentElementsExtractionFeature",
    ]
    return [getattr(M, n)() for n in nombres if hasattr(M, n)]


def analizar_layout(d: dict) -> str:
    """Construye un reporte de LAYOUT a partir del resultado (dict)."""
    out = []
    # Clasificación del documento
    tipos = d.get("detected_document_types") or []
    if tipos:
        t = tipos[0]
        out.append(f"📋 Tipo detectado : {t.get('document_type')}  (conf {t.get('confidence',0):.2f})")
    langs = d.get("detected_languages") or []
    if langs:
        out.append(f"🌐 Idioma         : {langs[0].get('language_code')}")

    pages = d.get("pages") or []
    n_lines = sum(len(p.get("lines") or []) for p in pages)
    n_words = sum(len(p.get("words") or []) for p in pages)
    n_tables = sum(len(p.get("tables") or []) for p in pages)
    n_fields = sum(len(p.get("document_fields") or []) for p in pages)
    n_marks = sum(len(p.get("selection_marks") or []) for p in pages)
    out.append(f"🧱 Elementos      : {len(pages)} pág · {n_lines} líneas · {n_words} words · "
               f"{n_tables} tablas · {n_fields} campos kv · {n_marks} casillas")

    # Confianza media del OCR
    confs = [ln.get("confidence", 0) for p in pages for ln in (p.get("lines") or [])]
    if confs:
        out.append(f"📐 Confianza OCR  : media {sum(confs)/len(confs):.3f} · mín {min(confs):.3f}")

    # Campos clave-valor (lo semántico del layout)
    out.append("\n🔑 CAMPOS CLAVE-VALOR (key-value):")
    hubo = False
    for p in pages:
        for f in (p.get("document_fields") or []):
            label = (f.get("field_label") or {}).get("name", "")
            val = (f.get("field_value") or {}).get("value") or (f.get("field_value") or {}).get("text", "")
            if label or val:
                out.append(f"   • {label}: {val}")
                hubo = True
    if not hubo:
        out.append("   (sin campos clave-valor detectados para este tipo de documento)")

    # Tablas
    for p in pages:
        for ti, tb in enumerate(p.get("tables") or []):
            out.append(f"\n📊 TABLA {ti+1}: {tb.get('row_count')} filas × {tb.get('column_count')} columnas")

    return "\n".join(out)


def analizar(client, compartment, data, feats):
    """Una llamada analyze_document; devuelve (dict_resultado, segundos) o (None, err)."""
    details = oci.ai_document.models.AnalyzeDocumentDetails(
        features=feats,
        document=oci.ai_document.models.InlineDocumentDetails(data=data),
        compartment_id=compartment,
    )
    t = time.perf_counter()
    resp = client.analyze_document(analyze_document_details=details)
    return oci.util.to_dict(resp.data), time.perf_counter() - t


def main():
    import oci.ai_document.models as M
    env = load_env(ENV_FILE)
    compartment = env["COMPARTMENT_ID"]
    client, config = cliente()
    print(f"OCI listo | region={config['region']}\n")
    feats = features_layout()
    print("Layout (1 llamada):", ", ".join(type(f).__name__.replace("Document", "").replace("Feature", "") for f in feats))
    print("Key-Value: llamada aparte (no combina)\n")

    OUT.mkdir(parents=True, exist_ok=True)
    for ruta in DOCS:
        p = Path(ruta)
        data = base64.b64encode(p.read_bytes()).decode()
        try:
            dd, dt = analizar(client, compartment, data, feats)
        except Exception as e:
            print(f"\n{'='*64}\n📄 {p.name}\n  ⚠️ ERROR layout: {str(e)[:140]}")
            continue
        # Key-Value en llamada separada (tolera fallo)
        kv_dt = 0.0
        try:
            kv, kv_dt = analizar(client, compartment, data, [M.DocumentKeyValueExtractionFeature()])
            # fusionar document_fields del resultado KV dentro del dict de layout
            for pl, pk in zip(dd.get("pages") or [], kv.get("pages") or []):
                pl["document_fields"] = pk.get("document_fields") or pl.get("document_fields")
        except Exception:
            pass
        reporte = analizar_layout(dd)
        (OUT / f"{p.stem}_layout.txt").write_text(reporte, encoding="utf-8")
        print(f"\n{'='*64}\n📄 {p.name}   (layout {dt:.1f}s + kv {kv_dt:.1f}s)\n{'='*64}")
        print(reporte)


if __name__ == "__main__":
    main()

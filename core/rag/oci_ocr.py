"""
oci_ocr.py — Prueba Oracle Document Understanding (OCI AI Document) sobre los PDFs.

Usa analyze_document (síncrono, inline) con extracción de TEXTO y TABLAS.
Mide el tiempo por documento y guarda resultados en DOCS/oci_out/.

Ejecutar:  python rag/oci_ocr.py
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


def texto_de_resultado(result) -> str:
    """Concatena el texto de todas las líneas, página por página."""
    partes = []
    for i, page in enumerate(result.pages or []):
        partes.append(f"--- Página {i+1} ---")
        for line in (page.lines or []):
            partes.append(line.text)
    return "\n".join(partes)


def main():
    env = load_env(ENV_FILE)
    compartment = env["COMPARTMENT_ID"]

    # Construir el config a mano: el key_file en el archivo es relativo y from_file()
    # lo valida antes de poder corregirlo. Lo leemos y forzamos la ruta absoluta.
    parser = configparser.ConfigParser()
    parser.read(OCI_CONFIG)
    config = dict(parser["DEFAULT"])
    config["key_file"] = OCI_KEY  # ruta absoluta a key.pem
    oci.config.validate_config(config)
    client = oci.ai_document.AIServiceDocumentClient(config)
    print(f"OCI listo | region={config['region']} | compartment=...{compartment[-12:]}\n")

    OUT.mkdir(parents=True, exist_ok=True)
    filas = []
    for ruta in DOCS:
        p = Path(ruta)
        data = base64.b64encode(p.read_bytes()).decode()
        details = oci.ai_document.models.AnalyzeDocumentDetails(
            features=[
                oci.ai_document.models.DocumentTextExtractionFeature(),
                oci.ai_document.models.DocumentTableExtractionFeature(),
            ],
            document=oci.ai_document.models.InlineDocumentDetails(data=data),
            compartment_id=compartment,
        )
        try:
            t = time.perf_counter()
            resp = client.analyze_document(analyze_document_details=details)
            dt = time.perf_counter() - t
            result = resp.data
            texto = texto_de_resultado(result)
            n_pag = len(result.pages or [])
            n_tablas = sum(len(pg.tables or []) for pg in (result.pages or []))
            # guardar texto + json completo
            (OUT / f"{p.stem}.txt").write_text(texto, encoding="utf-8")
            (OUT / f"{p.stem}.json").write_text(
                json.dumps(oci.util.to_dict(result), indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
            filas.append((p.name, dt, n_pag, len(texto), n_tablas))
            print(f"  ✓ {p.name[:30]:30} {dt:6.1f}s | {n_pag} pág | {len(texto):5} chars | {n_tablas} tablas")
        except Exception as e:
            filas.append((p.name, None, None, None, None))
            print(f"  ⚠️ {p.name[:30]:30} ERROR: {str(e)[:120]}")

    print(f"\n{'='*70}\n RESUMEN — Oracle Document Understanding\n{'='*70}")
    print(f"{'DOCUMENTO':<34}{'seg':>8}{'pág':>5}{'chars':>8}{'tablas':>8}")
    print("-" * 70)
    for name, dt, npag, ch, nt in filas:
        if dt is None:
            print(f"{name[:32]:<34}   ERROR")
        else:
            print(f"{name[:32]:<34}{dt:>8.1f}{npag:>5}{ch:>8}{nt:>8}")
    print("-" * 70)
    print(f"\nResultados guardados en: {OUT}")


if __name__ == "__main__":
    main()

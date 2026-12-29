"""
Carga de PDFs + reparación del texto.

Los PDFs de DOCS/ son slides con 'letter-spacing' a nivel de glifo:
el texto se extrae como "L o a d i n g  d o c s" en lugar de "Loading docs".
Patrón detectado: 1 espacio = separa letras, 2+ espacios = separa palabras.
Sin reparar esto, los embeddings y el retrieval serían basura.
"""
import re
from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document


def reparar_espaciado(texto: str) -> str:
    """Reconstruye palabras: colapsa los espacios entre letras, conserva los de palabras."""
    lineas = []
    for linea in texto.split("\n"):
        l = re.sub(r" {2,}", "\x00", linea)  # 2+ espacios -> marcador temporal (frontera de palabra)
        l = l.replace(" ", "")               # 1 espacio (entre letras) -> se elimina
        l = l.replace("\x00", " ")           # restaurar fronteras de palabra
        lineas.append(l)
    return "\n".join(lineas)


def cargar_pdfs(docs_dir: Path) -> list[Document]:
    """Carga todos los PDFs de un directorio como Documents (1 por página), ya reparados."""
    documentos: list[Document] = []
    for pdf in sorted(docs_dir.glob("*.pdf")):
        for pagina in PyPDFLoader(str(pdf)).load():
            pagina.page_content = reparar_espaciado(pagina.page_content)
            documentos.append(pagina)
    return documentos

"""
chunk_bench.py — FASE A: métricas ESTRUCTURALES de estrategias de chunking.

Sobre los markdown de MinerU (documentos de negocio). Mide, por estrategia:
  • nº de chunks
  • tamaño en tokens (medio / máx)
  • % de chunks que EXCEDEN 512 tokens  (nomic los truncaría -> pérdida silenciosa)
  • tablas partidas (una tabla nunca debería quedar cortada entre 2 chunks)

Las estrategias que usan embeddings (SemanticChunker) van en la Fase B.

Ejecutar:  python rag/chunk_bench.py
"""
import glob
import os
import re
from pathlib import Path

import tiktoken
from langchain_text_splitters import (
    CharacterTextSplitter,
    RecursiveCharacterTextSplitter,
    TokenTextSplitter,
    MarkdownHeaderTextSplitter,
)

ENC = tiktoken.get_encoding("cl100k_base")  # proxy para contar tokens
LIMIT = 512                                 # context window de nomic
TARGET_TOK = 400                            # objetivo por chunk (margen bajo 512)
TARGET_CHARS = 1600                         # ~400 tokens en español
OVERLAP_CHARS = 200
OVERLAP_TOK = 50


def ntok(s: str) -> int:
    return len(ENC.encode(s))


def cargar_docs():
    docs = {}
    docs_dir = Path(os.environ.get("RAG_DOCS_DIR", Path(__file__).resolve().parent.parent.parent / "data" / "docs"))
    for f in glob.glob(str(docs_dir / "carga" / "mineru_out" / "**" / "*.md"), recursive=True):
        nombre = Path(f).stem
        docs[nombre] = Path(f).read_text(encoding="utf-8")
    return docs


def metricas(chunks, total_tablas_doc):
    toks = [ntok(c) for c in chunks] or [0]
    excede = sum(1 for t in toks if t > LIMIT)
    # tabla "partida": chunk con nº de <table> distinto a nº de </table>
    partidas = sum(1 for c in chunks if c.count("<table") != c.count("</table>"))
    return {
        "n": len(chunks),
        "tok_medio": sum(toks) // len(toks),
        "tok_max": max(toks),
        "excede_512": excede,
        "pct_excede": round(100 * excede / len(chunks)),
        "tablas_partidas": partidas,
    }


def estrategias(texto):
    """Devuelve {nombre: [chunks]} para las estrategias estructurales."""
    out = {}
    # 1. Character (naive)
    out["1.Character"] = CharacterTextSplitter(
        separator="\n\n", chunk_size=TARGET_CHARS, chunk_overlap=OVERLAP_CHARS
    ).split_text(texto)
    # 2. Recursive (estándar)
    out["2.Recursive"] = RecursiveCharacterTextSplitter(
        chunk_size=TARGET_CHARS, chunk_overlap=OVERLAP_CHARS
    ).split_text(texto)
    # 3. Token (respeta 512)
    out["3.Token"] = TokenTextSplitter(
        chunk_size=TARGET_TOK, chunk_overlap=OVERLAP_TOK
    ).split_text(texto)
    # 4. Markdown-header (structure-aware) + recursive de respaldo en bloques grandes
    headers = [("#", "h1"), ("##", "h2"), ("###", "h3"), ("####", "h4")]
    md_docs = MarkdownHeaderTextSplitter(headers, strip_headers=False).split_text(texto)
    sub = RecursiveCharacterTextSplitter(chunk_size=TARGET_CHARS, chunk_overlap=OVERLAP_CHARS)
    md_chunks = []
    for d in md_docs:
        md_chunks += sub.split_text(d.page_content) if ntok(d.page_content) > LIMIT else [d.page_content]
    out["4.MarkdownHdr"] = md_chunks
    # 5. Custom: tablas intactas + texto recursivo
    out["5.Tablas-intactas"] = chunk_tablas_intactas(texto)
    # 6. Custom: tablas CON contexto (header de sección + intro previa)
    out["6.Tablas-contexto"] = chunk_tablas_con_contexto(texto)
    return out


def chunk_tablas_con_contexto(texto):
    """Como tablas-intactas, pero antepone a cada tabla su CONTEXTO:
    header de sección activo + las 3 líneas de texto inmediatamente anteriores."""
    partes = re.split(r"(<table.*?</table>)", texto, flags=re.DOTALL)
    sub = RecursiveCharacterTextSplitter(chunk_size=TARGET_CHARS, chunk_overlap=OVERLAP_CHARS)
    chunks, header_activo, texto_previo = [], "", ""
    for p in partes:
        if not p.strip():
            continue
        if p.strip().startswith("<table"):
            prev = [l.strip() for l in texto_previo.split("\n") if l.strip()]
            intro = " ".join(prev[-3:]) if prev else ""
            ctx = "\n".join(x for x in [header_activo, intro] if x)
            chunks.append((ctx + "\n" if ctx else "") + p.strip())
        else:
            hs = re.findall(r'^#{1,6}\s+.+$', p, re.M)
            if hs:
                header_activo = hs[-1].strip()
            texto_previo = p
            chunks += sub.split_text(p)
    return chunks


def chunk_tablas_intactas(texto):
    """Separa las tablas HTML como chunks propios; el resto se trocea recursivo."""
    partes = re.split(r"(<table.*?</table>)", texto, flags=re.DOTALL)
    sub = RecursiveCharacterTextSplitter(chunk_size=TARGET_CHARS, chunk_overlap=OVERLAP_CHARS)
    chunks = []
    for p in partes:
        if not p.strip():
            continue
        if p.strip().startswith("<table"):
            chunks.append(p.strip())          # tabla entera = 1 chunk
        else:
            chunks += sub.split_text(p)
    return chunks


def main():
    docs = cargar_docs()
    print(f"Documentos: {list(docs.keys())}")
    print(f"Límite nomic: {LIMIT} tokens | objetivo/chunk: ~{TARGET_TOK} tok\n")

    # agregamos por estrategia sobre todos los documentos
    acum = {}
    for doc, texto in docs.items():
        tablas_doc = texto.count("<table")
        print(f"\n{'='*72}\n📄 {doc[:40]}  ({ntok(texto)} tok, {tablas_doc} tablas)\n{'='*72}")
        print(f"{'estrategia':<20}{'chunks':>7}{'tok medio':>10}{'tok max':>9}{'>512':>7}{'tablas rotas':>14}")
        print("-" * 72)
        for nombre, chunks in estrategias(texto).items():
            m = metricas(chunks, tablas_doc)
            flag = "⚠️" if m["excede_512"] else "  "
            trota = "🔴" if m["tablas_partidas"] else "✅"
            print(f"{nombre:<20}{m['n']:>7}{m['tok_medio']:>10}{m['tok_max']:>9}"
                  f"{str(m['excede_512'])+flag:>9}{str(m['tablas_partidas'])+' '+trota:>15}")
            acum.setdefault(nombre, []).append(m)

    print(f"\n{'='*72}\n RESUMEN GLOBAL (suma de los 3 documentos)\n{'='*72}")
    print(f"{'estrategia':<20}{'chunks':>8}{'>512 tot':>10}{'tablas rotas':>14}")
    print("-" * 72)
    for nombre, ms in acum.items():
        tot_n = sum(m["n"] for m in ms)
        tot_ex = sum(m["excede_512"] for m in ms)
        tot_tr = sum(m["tablas_partidas"] for m in ms)
        print(f"{nombre:<20}{tot_n:>8}{tot_ex:>10}{tot_tr:>14}")


if __name__ == "__main__":
    main()

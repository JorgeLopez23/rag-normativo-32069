"""
chunk_jerarquico.py — Chunking JERÁRQUICO por artículos + tablas intactas.

Cada artículo es una unidad, con su CONTEXTO jerárquico antepuesto:
   [TÍTULO X > CAPÍTULO Y] Artículo N. Nombre
   <cuerpo del artículo>
Si un artículo excede el tamaño, se trocea repitiendo el encabezado; las tablas
internas se mantienen intactas. Mejora la recuperación de artículos puntuales.
"""
import re

MAX_CHARS = 1500
OVERLAP = 150


def _split_parrafos(texto, max_chars, overlap=OVERLAP):
    ps = [x.strip() for x in re.split(r"\n\s*\n", texto) if x.strip()]
    ch, a = [], ""
    for p in ps:
        if len(p) > max_chars:
            if a: ch.append(a); a = ""
            for i in range(0, len(p), max_chars - overlap): ch.append(p[i:i + max_chars])
        elif not a: a = p
        elif len(a) + len(p) + 1 <= max_chars: a += "\n" + p
        else: ch.append(a); a = (a[-overlap:] + "\n" if overlap else "") + p
    if a: ch.append(a)
    return ch


def _trocear_articulo(encabezado, cuerpo, max_chars):
    """Un chunk si cabe; si no, tablas intactas + texto por párrafos, repitiendo encabezado."""
    cuerpo = cuerpo.strip()
    if len(encabezado) + len(cuerpo) <= max_chars:
        return [f"{encabezado}\n{cuerpo}".strip()]
    chunks = []
    for parte in re.split(r"(<table.*?</table>)", cuerpo, flags=re.DOTALL):
        if not parte.strip():
            continue
        if parte.strip().startswith("<table"):
            chunks.append(f"{encabezado}\n{parte.strip()}")
        else:
            for sub in _split_parrafos(parte, max_chars):
                chunks.append(f"{encabezado}\n{sub}")
    return chunks


def chunk_jerarquico(texto, max_chars=MAX_CHARS):
    titulo = capitulo = ""
    chunks = []
    art_enc, art_cuerpo = None, []

    def flush():
        nonlocal art_enc, art_cuerpo
        if art_enc is not None:
            chunks.extend(_trocear_articulo(art_enc, "\n".join(art_cuerpo), max_chars))
        art_enc, art_cuerpo = None, []

    for ln in texto.split("\n"):
        t = ln.strip()
        mt = re.match(r'#{0,6}\s*(T[ÍI]TULO\s+[IVXLC]+\b.*)', t)
        mc = re.match(r'#{0,6}\s*(CAP[ÍI]TULO\s+[IVXLC]+\b.*)', t)
        ma = re.match(r'#{0,6}\s*(Art[íi]culo\s+\d+[.\- ].*)', t)
        if mt:
            flush(); titulo = mt.group(1).strip()[:80]; capitulo = ""
        elif mc:
            flush(); capitulo = mc.group(1).strip()[:80]
        elif ma:
            flush()
            ctx = " > ".join(x for x in [titulo, capitulo] if x)
            art_enc = (f"[{ctx}]\n" if ctx else "") + ma.group(1).strip()
        else:
            if art_enc is not None:
                art_cuerpo.append(ln)
    flush()
    return chunks


def _split_hijos(cuerpo, child_max=600):
    """Sub-fragmentos pequeños del cuerpo (tablas intactas + texto por párrafos)."""
    hijos = []
    for parte in re.split(r"(<table.*?</table>)", cuerpo, flags=re.DOTALL):
        if not parte.strip():
            continue
        if parte.strip().startswith("<table"):
            hijos.append(parte.strip())
        else:
            hijos += _split_parrafos(parte, child_max, overlap=50)
    return hijos


MAX_PARENT = 8000   # cap de seguridad: ningún artículo-padre supera esto (evita mega-padres)


def _trocear_cuerpo(cuerpo, max_chars):
    """Parte un cuerpo grande en trozos <= max_chars (tablas intactas + párrafos).
    Red de seguridad para bloques sin sub-encabezados (anexos con muchas tablas)."""
    if len(cuerpo) <= max_chars:
        return [cuerpo]
    piezas = []
    for parte in re.split(r"(<table.*?</table>)", cuerpo, flags=re.DOTALL):
        parte = parte.strip()
        if not parte:
            continue
        if parte.startswith("<table"):
            piezas.append(parte)                       # una tabla no se parte (se mantiene intacta)
        else:
            piezas += _split_parrafos(parte, max_chars, overlap=0)
    out, act = [], ""                                  # reagrupa piezas pequeñas hasta max_chars
    for p in piezas:
        if not act:
            act = p
        elif len(act) + len(p) + 1 <= max_chars:
            act += "\n" + p
        else:
            out.append(act); act = p
    if act:
        out.append(act)
    return out


def chunk_parent_article(texto, child_max=600, max_parent=MAX_PARENT):
    """Parent-article: embebe HIJOS pequeños (precisión) que apuntan a la UNIDAD completa
    (padre, contexto). Devuelve (parents, children, child_to_parent).

    UNIDAD-PADRE = un Artículo del articulado, O —en la zona post-articulado (Disposiciones
    Complementarias / Anexos / Formularios)— cada sección con encabezado markdown propio.
    Cap de seguridad: ninguna unidad supera max_parent chars (si no, se trocea). Esto evita
    el bug del "Artículo 389" que se tragaba todos los anexos (507k chars)."""
    titulo = capitulo = seccion = ""
    parents, children, child_parent = [], [], []
    enc, cuerpo_acc = None, []
    modo_anexo = False

    def flush():
        nonlocal enc, cuerpo_acc
        if enc is not None:
            cuerpo = "\n".join(cuerpo_acc).strip()
            for parte in _trocear_cuerpo(cuerpo, max(max_parent - len(enc) - 1, 1000)):
                pidx = len(parents)
                parents.append(f"{enc}\n{parte}".strip())          # padre = unidad (o trozo)
                for sub in _split_hijos(parte, child_max):
                    children.append(f"{enc}\n{sub}")                # hijo = encabezado + sub
                    child_parent.append(pidx)
        enc, cuerpo_acc = None, []

    def abrir(nuevo_enc):
        nonlocal enc, cuerpo_acc
        flush()
        enc, cuerpo_acc = nuevo_enc, []

    for ln in texto.split("\n"):
        t = ln.strip()
        mt = re.match(r'#{0,6}\s*(T[ÍI]TULO\s+[IVXLC]+\b.*)', t)
        mc = re.match(r'#{0,6}\s*(CAP[ÍI]TULO\s+[IVXLC]+\b.*)', t)
        ma = re.match(r'#{0,6}\s*(Art[íi]culo\s+\d+[.\- ].*)', t)
        mdisp = re.match(r'#{0,6}\s*(DISPOSICI[ÓO]N(?:ES)?\s+COMPLEMENTARIA.*)', t, re.I)
        manex = re.match(r'#{0,6}\s*(ANEXO\b.*)', t, re.I)
        mhead = re.match(r'#{1,6}\s+(\S.*)', t)                     # heading markdown genérico
        if mt:
            flush(); titulo = mt.group(1).strip()[:80]; capitulo = ""
        elif mc:
            flush(); capitulo = mc.group(1).strip()[:80]
        elif ma and not modo_anexo:                                # artículo del articulado
            ctx = " > ".join(x for x in [titulo, capitulo] if x)
            abrir((f"[{ctx}]\n" if ctx else "") + ma.group(1).strip())
        elif mdisp or manex:                                       # inicio de zona post-articulado
            modo_anexo = True
            titulo = capitulo = ""
            seccion = (mdisp or manex).group(1).strip()[:80]
            abrir(seccion)
        elif modo_anexo and mhead:                                 # cada heading abre sub-unidad
            abrir((f"[{seccion}]\n" if seccion else "") + mhead.group(1).strip()[:90])
        else:
            if enc is not None:
                cuerpo_acc.append(ln)
    flush()
    return parents, children, child_parent

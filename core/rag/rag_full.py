"""
rag_full.py — Pipeline RAG COMPLETO con la configuración ganadora del benchmark.

  Carga (markdown MinerU) → Chunking (Tablas-intactas) → Embeddings (nomic) → FAISS
  → Retrieval (denso top-20 + re-rank bge-v2-m3 → top-5) → Generación (LLM).

Uso como módulo:
    from rag_full import RAG
    rag = RAG("ruta/al/documento.md")
    respuesta, fuentes = rag.ask("¿...?")
"""
import sys, re, json, time, urllib.request
sys.path.insert(0, "rag")
from pathlib import Path

from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate
from sentence_transformers import CrossEncoder


def embed_batch(textos, base_url, model, batch=64):
    """Embebe en LOTES vía /api/embed (1 request por lote) → mucho más rápido
    que OllamaEmbeddings de a uno. nomic procesa cada lote en GPU."""
    vecs = []
    for i in range(0, len(textos), batch):
        lote = textos[i:i + batch]
        req = urllib.request.Request(
            f"{base_url}/api/embed",
            data=json.dumps({"model": model, "input": lote}).encode(),
            headers={"Content-Type": "application/json"})
        d = json.load(urllib.request.urlopen(req, timeout=600))
        vecs.extend(d["embeddings"])
    return vecs

MAX_CHARS = 1600
OVERLAP_CHARS = 200


def split_texto(texto, max_chars=MAX_CHARS, overlap=OVERLAP_CHARS):
    """Troceo O(n) por párrafos. Evita el O(n²) del RecursiveCharacterTextSplitter
    sobre secciones grandes (clave para documentos extensos)."""
    parrafos = [p.strip() for p in re.split(r"\n\s*\n", texto) if p.strip()]
    chunks, actual = [], ""
    for p in parrafos:
        if len(p) > max_chars:                       # párrafo gigante → cortar duro
            if actual:
                chunks.append(actual); actual = ""
            for i in range(0, len(p), max_chars - overlap):
                chunks.append(p[i:i + max_chars])
        elif not actual:
            actual = p
        elif len(actual) + len(p) + 1 <= max_chars:
            actual += "\n" + p
        else:
            chunks.append(actual)
            actual = (actual[-overlap:] + "\n" + p) if overlap else p
    if actual:
        chunks.append(actual)
    return chunks


def chunk_tablas_intactas(texto):
    """Tablas como chunks propios; el texto restante con el troceador O(n)."""
    chunks = []
    for p in re.split(r"(<table.*?</table>)", texto, flags=re.DOTALL):
        if not p.strip():
            continue
        if p.strip().startswith("<table"):
            chunks.append(p.strip())
        else:
            chunks += split_texto(p)
    return chunks

OLLAMA = "http://localhost:11434"
EMBED = "nomic-embed-text-v2-moe:latest"
LLM_MODEL = "qwen3.5:2b"
RERANKER = "BAAI/bge-reranker-v2-m3"
POOL = 20   # candidatos del denso
K = 5       # chunks finales tras re-rank

# Etiquetas legibles por documento (fallback al nombre/stem si no está mapeado).
DOC_LABELS = {
    "2300373-1": "Ley N° 32069",
    "2364207-1": "Reglamento (DS 009-2025-EF)",
}


def doc_label(nombre):
    return DOC_LABELS.get(nombre, nombre)

PROMPT_TMPL = (
    "Eres un asistente jurídico experto en contrataciones públicas. El usuario plantea un CASO o "
    "pregunta. Tu tarea es RAZONAR aplicando las reglas del contexto:\n"
    "1) Identifica en el contexto la(s) regla(s) o definición(es) APLICABLE(S) al caso "
    "(aunque el caso use palabras distintas a la norma).\n"
    "2) APLICA esa regla al caso concreto.\n"
    "3) Concluye con claridad (Sí/No/el valor) y cita el artículo del contexto que la respalda.\n\n"
    "Usa SOLO la información del contexto. Si tras revisarlo NINGUNA regla del contexto permite "
    "responder, di exactamente: 'No está en el documento'. NO inventes artículos ni cifras.\n\n"
    "Contexto:\n{context}\n\n"
    "Caso/pregunta: {question}\n\n"
    "Análisis y conclusión (en español, conciso):"
)
PROMPT = ChatPromptTemplate.from_template(PROMPT_TMPL)

# Modo "Validación Normativa de TDR": recibe la SECCIÓN redactada + la INDICACIÓN exigida
# (DGA) como contexto previo, y los ARTÍCULOS del Reglamento recuperados, y juzga cumplimiento.
PROMPT_VALIDACION = (
    "Eres un validador normativo experto en la Ley de Contrataciones del Estado del Perú "
    "(Ley 32069) y su Reglamento. Debes determinar si una SECCIÓN redactada de un Términos de "
    "Referencia (TDR) cumple con la INDICACIÓN exigida y con el Reglamento.\n\n"
    "Procede así:\n"
    "1) Lee la INDICACIÓN (lo que esa sección DEBE cumplir según la normativa/DGA).\n"
    "2) Identifica en los ARTÍCULOS DEL REGLAMENTO la(s) regla(s) aplicable(s).\n"
    "3) Contrasta lo REDACTADO en la sección del TDR contra esa indicación y esas reglas.\n"
    "4) CHEQUEO DE CUANTIFICADORES Y ALCANCE (obligatorio antes de concluir). Para cada límite "
    "o requisito de la regla verifica EXACTAMENTE, sin asumir:\n"
    "   - ÁMBITO DEL LÍMITE: ¿el límite aplica a la SUMA/TOTAL de varios conceptos, o a CADA "
    "concepto por separado? Si la regla topa el TOTAL (p.ej. 'la suma de la penalidad por mora "
    "Y de otras penalidades no debe exceder el 10%') pero la sección solo limita UN subconjunto "
    "(p.ej. topa solo 'otras penalidades' al 10% y deja la mora aparte), la sección NO garantiza "
    "el tope exigido → el veredicto es NO CUMPLE o PARCIAL, nunca CUMPLE.\n"
    "   - SENTIDO: ¿es máximo o mínimo? ¿la condición es conjuntiva ('y') o disyuntiva ('o')?\n"
    "   - COBERTURA: ¿la sección cubre TODO el alcance exigido o deja fuera algún supuesto?\n"
    "   Coincidir en la cifra (10% = 10%) NO basta: lo decisivo es que coincida el ÁMBITO sobre "
    "el que se aplica esa cifra.\n"
    "5) Emite el veredicto, señalando el incumplimiento concreto si lo hay.\n\n"
    "Usa SOLO los artículos del contexto. NO inventes artículos ni cifras. Si el contexto NO "
    "contiene la regla aplicable, dilo en el MOTIVO y pon ARTÍCULO: ninguno.\n\n"
    "Responde EXACTAMENTE en este formato (3 líneas):\n"
    "VEREDICTO: <CUMPLE|NO CUMPLE|PARCIAL>\n"
    "MOTIVO: <1 a 3 frases concretas, citando qué exige la regla y qué dice la sección>\n"
    "ARTÍCULO: <el Art N del contexto que respalda; o 'ninguno'>\n\n"
    "=== INDICACIÓN (lo exigido) ===\n{indicacion}\n\n"
    "=== SECCIÓN DEL TDR (lo redactado) ===\n{seccion}\n\n"
    "=== ARTÍCULOS DEL REGLAMENTO (contexto recuperado) ===\n{context}\n\n"
    "Validación:"
)


class RAG:
    def __init__(self, md_path, llm_model=LLM_MODEL, chunking="tablas", backend="ollama"):
        print(f"  Inicializando RAG sobre {Path(md_path).name} (chunking={chunking}, backend={backend})...")
        self.emb = OllamaEmbeddings(model=EMBED, base_url=OLLAMA)
        self.backend = backend
        if backend == "oci":
            from oci_genai import OCIGenAI            # Cohere Command A en OCI Generative AI
            self.llm = OCIGenAI(temperature=0)
        else:
            self.llm = ChatOllama(model=llm_model, base_url=OLLAMA, temperature=0, reasoning=False)
        self.reranker = CrossEncoder(RERANKER, device="cuda")
        texto = Path(md_path).read_text(encoding="utf-8")
        self.modo_parent = (chunking == "parent")
        self.documents = []          # registro de documentos indexados (multi-doc)
        self.parent_doc = []         # documento de cada artículo-padre (paralelo a self.parents)
        t = time.perf_counter()
        if self.modo_parent:
            from chunk_jerarquico import chunk_parent_article
            self.parents, children, self.child_parent = chunk_parent_article(texto)
            vecs = embed_batch(children, OLLAMA, EMBED)
            self.vs = FAISS.from_embeddings(list(zip(children, vecs)), self.emb,
                                            metadatas=[{"pidx": p} for p in self.child_parent])
            self.parent_doc = [Path(md_path).stem] * len(self.parents)
            self.documents.append({"nombre": Path(md_path).stem,
                                   "parents": len(self.parents), "children": len(children)})
            print(f"  ✓ {len(children)} hijos embebidos → {len(self.parents)} artículos-padre "
                  f"({time.perf_counter()-t:.1f}s) + re-ranker listo.")
        else:
            if chunking == "jerarquico":
                from chunk_jerarquico import chunk_jerarquico
                self.chunks = chunk_jerarquico(texto)
            else:
                self.chunks = chunk_tablas_intactas(texto)
            vecs = embed_batch(self.chunks, OLLAMA, EMBED)
            self.vs = FAISS.from_embeddings(list(zip(self.chunks, vecs)), self.emb)
            print(f"  ✓ {len(self.chunks)} chunks embebidos en batch ({time.perf_counter()-t:.1f}s) + re-ranker listo.")

    def _gen(self, prompt_text, max_tokens=800):
        """Generación unificada: OCI Command A o Ollama local. Devuelve texto plano."""
        if self.backend == "oci":
            return self.llm.chat(prompt_text, max_tokens=max_tokens).strip()
        return self.llm.invoke(prompt_text).content.strip()

    def reescribir(self, escenario):
        """Traduce un CASO a términos de búsqueda conceptuales (sin citar artículos).
        Anti-invención: el LLM solo produce keywords temáticas, nunca citas."""
        prompt = (
            "Convierte el siguiente CASO en una consulta de búsqueda para un reglamento de "
            "contrataciones públicas. Devuelve SOLO de 5 a 12 palabras clave o frases "
            "conceptuales (temas, requisitos, sujetos, acciones). "
            "NO menciones números de artículo. NO inventes citas. NO respondas el caso. "
            "Solo los términos separados por espacios.\n\n"
            f"Caso: {escenario}\n\nTérminos de búsqueda:"
        )
        return self._gen(prompt, max_tokens=60).replace("\n", " ")

    def verificar_citas(self, respuesta, fuentes):
        """Guardrail determinístico: devuelve los 'Artículo N' citados en la respuesta
        que NO aparecen en los chunks recuperados (citas no respaldadas = posible invención)."""
        citados = set(re.findall(r'[Aa]rt[íi]culos?\s+(\d+)', respuesta))
        ctx = " ".join(fuentes)
        return [c for c in citados if not re.search(rf'[Aa]rt[íi]culos?\s+{c}\b', ctx)]

    def retrieve(self, q, rewrite=False):
        if self.modo_parent:
            return self._retrieve_parent(q)
        queries = [q]
        if rewrite:
            queries.append(self.reescribir(q))   # consulta extra en lenguaje legal
        cands = []
        for query in queries:
            cands += [d.page_content for d in self.vs.similarity_search(query, k=POOL)]
        cands = list(dict.fromkeys(cands))        # dedup preservando orden
        # re-rank SIEMPRE con la pregunta original (la reescrita es solo para recall)
        scores = self.reranker.predict([[q, c[:1000]] for c in cands])
        ranked = [c for _, c in sorted(zip(scores, cands), key=lambda x: x[0], reverse=True)]
        return ranked[:K]

    def _retrieve_parent(self, q):
        """Parent-article: busca HIJOS (precisión), re-rankea, y devuelve los ARTÍCULOS
        PADRE completos deduplicados (contexto íntegro). Un padre puede ser votado por
        varios hijos → se queda con el mejor score de hijo de cada padre."""
        cand = self.vs.similarity_search(q, k=POOL * 2)   # más hijos: varios caen al mismo padre
        textos = [d.page_content for d in cand]
        scores = self.reranker.predict([[q, t[:1000]] for t in textos])
        orden = sorted(zip(scores, cand), key=lambda x: x[0], reverse=True)
        seen, out = set(), []
        for _, d in orden:
            pidx = d.metadata["pidx"]
            if pidx in seen:
                continue
            seen.add(pidx)
            doc = doc_label(self.parent_doc[pidx]) if pidx < len(self.parent_doc) else "?"
            out.append(f"[Documento: {doc}]\n{self.parents[pidx]}")
            if len(out) >= K:
                break
        return out

    def ask(self, q, rewrite=False):
        fuentes = self.retrieve(q, rewrite=rewrite)
        contexto = "\n\n".join(f"[{i+1}] {c}" for i, c in enumerate(fuentes))
        prompt_text = PROMPT_TMPL.format(context=contexto, question=q)
        respuesta = self._gen(prompt_text)
        citas_no_respaldadas = self.verificar_citas(respuesta, fuentes)  # guardrail
        return respuesta, fuentes, citas_no_respaldadas

    def validar(self, seccion_tdr, indicacion_dga, query=None):
        """Validación normativa de una sección de TDR. La INDICACIÓN (lo exigido por la DGA)
        y la SECCIÓN redactada entran como contexto previo; el retrieval trae los artículos
        del Reglamento. Devuelve veredicto CUMPLE/NO CUMPLE/PARCIAL + justificación citada.
        `query` permite forzar el texto de búsqueda (por defecto se usa la indicación)."""
        fuentes = self.retrieve(query or indicacion_dga)
        contexto = "\n\n".join(f"[{i+1}] {c}" for i, c in enumerate(fuentes))
        prompt_text = PROMPT_VALIDACION.format(
            indicacion=indicacion_dga, seccion=seccion_tdr, context=contexto)
        respuesta = self._gen(prompt_text, max_tokens=400)
        citas = self.verificar_citas(respuesta, fuentes)
        m = re.search(r"VEREDICTO:\s*(NO\s+CUMPLE|CUMPLE|PARCIAL)", respuesta, re.I)
        veredicto = re.sub(r"\s+", " ", m.group(1)).upper() if m else "?"
        return {"veredicto": veredicto, "texto": respuesta,
                "fuentes": fuentes, "citas_no_respaldadas": citas}

    def add_document(self, md_path, nombre=None):
        """Añade un documento al índice EN CALIENTE (solo modo parent-article): chunkea,
        embebe y agrega los vectores al FAISS existente sin reconstruir todo el índice."""
        if not self.modo_parent:
            raise RuntimeError("add_document requiere chunking='parent'")
        from chunk_jerarquico import chunk_parent_article
        nombre = nombre or Path(md_path).stem
        texto = Path(md_path).read_text(encoding="utf-8")
        new_parents, new_children, new_cp = chunk_parent_article(texto)
        offset = len(self.parents)
        self.parents.extend(new_parents)
        self.parent_doc.extend([nombre] * len(new_parents))
        metadatas = [{"pidx": offset + p} for p in new_cp]
        vecs = embed_batch(new_children, OLLAMA, EMBED)
        self.vs.add_embeddings(list(zip(new_children, vecs)), metadatas=metadatas)
        info = {"nombre": nombre, "parents": len(new_parents), "children": len(new_children)}
        self.documents.append(info)
        return info


if __name__ == "__main__":
    md = sys.argv[1] if len(sys.argv) > 1 else None
    if not md:
        print("uso: python rag/rag_full.py <ruta.md> ['pregunta']")
        sys.exit(1)
    rag = RAG(md)
    pregunta = " ".join(sys.argv[2:]) or "¿Cuál es el objeto del reglamento?"
    resp, fuentes, citas = rag.ask(pregunta)
    print(f"\n❓ {pregunta}\n\n🤖 {resp}\n")
    if citas:
        print(f"🛡️ citas no respaldadas: {citas}")

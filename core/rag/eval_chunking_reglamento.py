"""
eval_chunking_reglamento.py — Evaluación de RECUPERACIÓN (hit@k / MRR) de los embeddings
generados por cada CHUNKING sobre el Reglamento (196 págs), con ground-truth distintivo.

Compara 3 chunkings sobre el MISMO corpus y las MISMAS preguntas:
  - tablas-intactas (ganador del benchmark previo)
  - jerárquico (por artículo, con encabezado TÍTULO>CAPÍTULO)
  - parent-article (embebe hijos finos → recupera el ARTÍCULO completo)

Y bajo 2 pipelines:
  - Denso (top-5)
  - Denso (top-20) + Re-rank bge-reranker-v2-m3 (top-5)   ← pipeline real

Hit = el substring GT aparece en alguno de los top-k textos recuperados (lo que ve el LLM).
Nota: parent recupera artículos completos → más texto por chunk; se reporta como contexto.

Ejecutar:  python -u rag/eval_chunking_reglamento.py
"""
import json
import os
import sys
import time
sys.path.insert(0, "rag")
from pathlib import Path
from langchain_ollama import OllamaEmbeddings
from langchain_community.vectorstores import FAISS
from sentence_transformers import CrossEncoder

from rag_full import embed_batch, chunk_tablas_intactas, OLLAMA, EMBED, RERANKER, POOL, K
from chunk_jerarquico import chunk_jerarquico, chunk_parent_article

_DOCS_DIR = Path(os.environ.get("RAG_DOCS_DIR", Path(__file__).resolve().parent.parent.parent / "data" / "docs"))
MD = os.environ.get("RAG_BASE_MD", str(_DOCS_DIR / "test_avanzado" / "2364207-1" / "auto" / "2364207-1.md"))
OUT = str(_DOCS_DIR / "test_avanzado" / "eval_chunking_retrieval.json")

# Preguntas factuales del reglamento con substring distintivo (verificado único/casi-único)
PREGUNTAS = [
    {"q": "¿Qué significa la sigla DGA?", "gt": "Dirección General de Abastecimiento"},
    {"q": "¿Qué significa OECE?", "gt": "Organismo Especializado para las Contrataciones Públicas Eficientes"},
    {"q": "¿Qué nivel de certificación se requiere para integrar un comité de selección o ser oficial de compra?",
     "gt": "nivel intermedio o nivel avanzado"},
    {"q": "¿Qué título mínimo deben tener los compradores públicos?",
     "gt": "título profesional técnico o bachiller universitario"},
    {"q": "¿A través de qué sistema se realiza la certificación de los compradores?",
     "gt": "Sistema Informático de Certificación"},
    {"q": "¿Qué nivel de certificación debe tener el responsable de la DEC?", "gt": "responsable de la DEC"},
    {"q": "¿En qué mes aprueba el OECE el Plan Anual de Supervisión?", "gt": "enero de cada año"},
    {"q": "¿Cuál es el límite máximo total de penalidades en un contrato?", "gt": "no debe exceder el 10%"},
    {"q": "¿Cuál es la fórmula de cálculo de la penalidad por mora?", "gt": "0.10 x monto F x plazo"},
    {"q": "¿A partir de cuántos contratos se considera actividad empresarial habitual?", "gt": "más de dos"},
    {"q": "¿Cuál es el plazo para presentar el recurso de apelación?", "gt": "cinco días hábiles"},
]


def metricas(nombre, recuperar):
    h1 = h3 = h5 = 0
    rr = 0.0
    fallos = []
    for p in PREGUNTAS:
        docs = recuperar(p["q"])
        rank = None
        for i, t in enumerate(docs):
            if p["gt"].lower() in t.lower():
                rank = i + 1
                break
        if rank:
            h1 += rank <= 1
            h3 += rank <= 3
            h5 += rank <= 5
            rr += 1.0 / rank
        else:
            fallos.append(p["q"][:45])
    n = len(PREGUNTAS)
    print(f"{nombre:<26}{h1/n:>7.2f}{h3/n:>7.2f}{h5/n:>7.2f}{rr/n:>8.3f}")
    return {"chunking": nombre, "hit@1": round(h1/n, 3), "hit@3": round(h3/n, 3),
            "hit@5": round(h5/n, 3), "MRR": round(rr/n, 3), "fallos": fallos}


def main():
    emb = OllamaEmbeddings(model=EMBED, base_url=OLLAMA)
    texto = Path(MD).read_text(encoding="utf-8")

    # Validar GT
    corpus = texto.lower()
    print("Validación de ground truths:")
    for p in PREGUNTAS:
        if p["gt"].lower() not in corpus:
            print(f"  ⚠️ GT ausente del corpus: {p['gt']!r}")
    print(f"  {sum(1 for p in PREGUNTAS if p['gt'].lower() in corpus)}/{len(PREGUNTAS)} GT válidos\n")

    # --- Construir los 3 índices ---
    t = time.perf_counter()
    ch_tab = chunk_tablas_intactas(texto)
    vs_tab = FAISS.from_embeddings(list(zip(ch_tab, embed_batch(ch_tab, OLLAMA, EMBED))), emb)
    ch_jer = chunk_jerarquico(texto)
    vs_jer = FAISS.from_embeddings(list(zip(ch_jer, embed_batch(ch_jer, OLLAMA, EMBED))), emb)
    parents, children, cp = chunk_parent_article(texto)
    vs_par = FAISS.from_embeddings(list(zip(children, embed_batch(children, OLLAMA, EMBED))), emb,
                                   metadatas=[{"pidx": x} for x in cp])
    reranker = CrossEncoder(RERANKER, device="cuda")
    print(f"Índices: tablas={len(ch_tab)} · jerárquico={len(ch_jer)} · "
          f"parent={len(children)} hijos→{len(parents)} padres ({time.perf_counter()-t:.1f}s)\n")

    # --- Funciones de recuperación ---
    def denso(vs):
        return lambda q: [d.page_content for d in vs.similarity_search(q, k=K)]

    def denso_rr(vs):
        def f(q):
            cands = [d.page_content for d in vs.similarity_search(q, k=POOL)]
            sc = reranker.predict([[q, c[:1000]] for c in cands])
            return [c for _, c in sorted(zip(sc, cands), key=lambda x: x[0], reverse=True)][:K]
        return f

    def denso_parent(q):                       # hijos → padres dedup (denso)
        cand = vs_par.similarity_search(q, k=POOL)
        seen, out = set(), []
        for d in cand:
            pi = d.metadata["pidx"]
            if pi not in seen:
                seen.add(pi); out.append(parents[pi])
            if len(out) >= K:
                break
        return out

    def denso_rr_parent(q):                     # hijos → rerank → padres dedup
        cand = vs_par.similarity_search(q, k=POOL * 2)
        textos = [d.page_content for d in cand]
        sc = reranker.predict([[q, t[:1000]] for t in textos])
        orden = sorted(zip(sc, cand), key=lambda x: x[0], reverse=True)
        seen, out = set(), []
        for _, d in orden:
            pi = d.metadata["pidx"]
            if pi not in seen:
                seen.add(pi); out.append(parents[pi])
            if len(out) >= K:
                break
        return out

    res = {"denso": [], "denso_rerank": []}
    print("══ DENSO (top-5) ══")
    print(f"{'chunking':<26}{'hit@1':>7}{'hit@3':>7}{'hit@5':>7}{'MRR':>8}")
    print("-" * 55)
    res["denso"].append(metricas("tablas-intactas", denso(vs_tab)))
    res["denso"].append(metricas("jerárquico", denso(vs_jer)))
    res["denso"].append(metricas("parent-article", denso_parent))

    print("\n══ DENSO (top-20) + RE-RANK → top-5 ══")
    print(f"{'chunking':<26}{'hit@1':>7}{'hit@3':>7}{'hit@5':>7}{'MRR':>8}")
    print("-" * 55)
    res["denso_rerank"].append(metricas("tablas-intactas", denso_rr(vs_tab)))
    res["denso_rerank"].append(metricas("jerárquico", denso_rr(vs_jer)))
    res["denso_rerank"].append(metricas("parent-article", denso_rr_parent))

    json.dump(res, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(f"\nGuardado en: {OUT}")


if __name__ == "__main__":
    main()

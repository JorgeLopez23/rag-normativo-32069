"""
chunk_retrieval.py — FASE B: retrieval real de las estrategias de chunking.

Para cada estrategia:
  chunkea los 3 docs -> embebe con nomic -> FAISS -> recupera top-k por pregunta.
Mide hit@1 / hit@3 / hit@5 y MRR sobre un set de preguntas con ground truth.

Ejecutar:  python rag/chunk_retrieval.py
"""
import sys
sys.path.insert(0, "rag")

from langchain_ollama import OllamaEmbeddings
from langchain_community.vectorstores import FAISS

from chunk_bench import estrategias, cargar_docs

OLLAMA = "http://localhost:11434"
EMBED = "nomic-embed-text-v2-moe:latest"
K = 5

# Set de preguntas con ground truth (substring distintivo que DEBE estar en el chunk correcto)
PREGUNTAS = [
    # CONTRATO — tablas (la prueba clave del contexto)
    {"q": "¿Cuál es el monto del Hito 4, Cierre de Proyecto?", "gt": "1,130"},
    {"q": "¿Cuánto cuesta el Desarrollo de Monitor de Pagos?", "gt": "6,800"},
    {"q": "¿Cuánto cuesta la Implementación del Portal de carga de CPEs?", "gt": "7,600"},
    {"q": "¿Cuánto cuesta la bolsa de 100 horas de desarrollo a demanda?", "gt": "3,600"},
    # CONTRATO — texto
    {"q": "¿Cuál es el número de cuenta corriente del proveedor en el Banco de Crédito?", "gt": "193-2596392"},
    {"q": "¿Cuántos días dura la garantía tras la salida en vivo?", "gt": "salida en vivo"},
    # RECEPCIÓN
    {"q": "¿Quién es el proveedor de la recepción W-13555?", "gt": "PROVEEDOR EJEMPLO"},
    {"q": "¿Cuál es el monto total de la recepción?", "gt": "1,160.00"},
    {"q": "¿Quién es el usuario que figura en la recepción?", "gt": "CHRISTIAN ALFREDO VERA"},
    # REGLAMENTO
    {"q": "¿Qué significa la sigla DGA?", "gt": "Dirección General de Abastecimiento"},
    {"q": "¿Qué nivel de certificación requiere el responsable de la DEC?", "gt": "nivel avanzado"},
    {"q": "¿En qué mes aprueba el OECE el Plan Anual de Supervisión?", "gt": "enero de cada año"},
]


def main():
    emb = OllamaEmbeddings(model=EMBED, base_url=OLLAMA)
    docs = cargar_docs()

    # Verificar que cada GT existe en el corpus (si no, la pregunta es inválida)
    corpus = "\n".join(docs.values()).lower()
    print("Validación de ground truths:")
    for p in PREGUNTAS:
        ok = p["gt"].lower() in corpus
        if not ok:
            print(f"  ⚠️ GT no encontrado en el corpus: {p['gt']!r}")
    print(f"  {sum(1 for p in PREGUNTAS if p['gt'].lower() in corpus)}/{len(PREGUNTAS)} GT válidos\n")

    # Reunir chunks por estrategia (de los 3 docs)
    por_estrategia = {}
    for doc, texto in docs.items():
        for nombre, chunks in estrategias(texto).items():
            por_estrategia.setdefault(nombre, []).extend(chunks)

    print(f"Embebiendo con {EMBED} y evaluando {len(PREGUNTAS)} preguntas (top-{K})...\n")
    print(f"{'estrategia':<20}{'hit@1':>8}{'hit@3':>8}{'hit@5':>8}{'MRR':>8}")
    print("-" * 52)

    fallos = {}
    for nombre, chunks in por_estrategia.items():
        vs = FAISS.from_texts(chunks, emb)
        h1 = h3 = h5 = 0
        rr = 0.0
        no_hit = []
        for p in PREGUNTAS:
            res = vs.similarity_search(p["q"], k=K)
            rank = None
            for i, d in enumerate(res):
                if p["gt"].lower() in d.page_content.lower():
                    rank = i + 1
                    break
            if rank:
                h1 += rank <= 1
                h3 += rank <= 3
                h5 += rank <= 5
                rr += 1.0 / rank
            else:
                no_hit.append(p["gt"])
        n = len(PREGUNTAS)
        print(f"{nombre:<20}{h1/n:>8.2f}{h3/n:>8.2f}{h5/n:>8.2f}{rr/n:>8.3f}")
        fallos[nombre] = no_hit

    print("\nPreguntas NO recuperadas (top-5) por estrategia:")
    for nombre, nh in fallos.items():
        print(f"  {nombre:<20} {len(nh)} fallos" + (f" → {nh}" if nh else " ✅"))


if __name__ == "__main__":
    main()

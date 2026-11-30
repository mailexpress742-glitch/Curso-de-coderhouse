from rag_fakes import FixedRetriever, make_chunk

from app.rag.retriever import KnowledgeBase, tokenize

CHUNKS = [
    make_chunk("garantia.md", "La garantía cubre defectos de fabricación durante doce meses."),
    make_chunk(
        "calidad.md", "El código P1 indica un riesgo de seguridad que se escala en 4 horas."
    ),
    make_chunk("bluetooth.md", "Con el firmware 1.8 los auriculares se desconectan del celular."),
    make_chunk("estilo.md", "Las respuestas a clientes deben ser empáticas y breves."),
    make_chunk("brisa.md", "El parlante Brisa Mini resiste el agua con certificación IPX7."),
]


def base(vector_docs, *, k=3, bm25_weight=0.5) -> KnowledgeBase:
    return KnowledgeBase(FixedRetriever(docs=vector_docs), CHUNKS, k=k, bm25_weight=bm25_weight)


def test_tokenize_drops_accents_and_stopwords():
    assert tokenize("¿Cómo es la garantía?") == ["garantia"]


async def test_bm25_finds_an_exact_term_that_the_vector_search_missed():
    kb = base([CHUNKS[3], CHUNKS[4]])
    passages = await kb.search("IPX7")
    assert "brisa.md" in [p.fuente for p in passages]


async def test_vector_results_are_kept_in_the_combination():
    kb = base([CHUNKS[3], CHUNKS[0]])
    passages = await kb.search("IPX7")
    assert {"estilo.md", "garantia.md"} & {p.fuente for p in passages}


async def test_a_chunk_found_by_both_retrievers_comes_first_and_is_not_repeated():
    kb = base([CHUNKS[2], CHUNKS[3], CHUNKS[4]])
    passages = await kb.search("firmware 1.8")
    sources = [p.fuente for p in passages]
    assert sources[0] == "bluetooth.md"
    assert len(sources) == len(set(sources))


async def test_the_search_returns_at_most_k_passages():
    kb = base([CHUNKS[0], CHUNKS[1], CHUNKS[2]], k=2)
    assert len(await kb.search("garantía")) <= 2


async def test_passages_carry_the_metadata_needed_to_cite_them():
    kb = base([CHUNKS[2]])
    passage = (await kb.search("firmware"))[0]
    assert passage.fuente == "bluetooth.md"
    assert passage.seccion == 1
    assert passage.categoria == "prueba"
    assert passage.texto.startswith("Con el firmware")


def test_the_knowledge_base_reports_how_many_chunks_it_has():
    assert base([]).indexed_chunks == 5


class FakeStore:
    """Imita el cliente sincrónico de Pinecone, y falla si lo usan desde el event loop."""

    def __init__(self) -> None:
        self.calls = 0

    def similarity_search(self, query: str, k: int):
        import asyncio

        try:
            asyncio.get_running_loop()
        except RuntimeError:
            self.calls += 1
            return [make_chunk("bluetooth.md", f"resultado para {query}")][:k]
        raise AssertionError("la búsqueda sincrónica corrió dentro del event loop")


async def test_the_pinecone_search_runs_in_a_thread_and_supports_concurrent_calls():
    import asyncio

    from app.rag.retriever import ThreadedPineconeRetriever

    store = FakeStore()
    retriever = ThreadedPineconeRetriever(store=store, k=3)
    results = await asyncio.gather(*[retriever.ainvoke(f"consulta {n}") for n in range(10)])
    assert store.calls == 10
    assert all(len(docs) == 1 for docs in results)

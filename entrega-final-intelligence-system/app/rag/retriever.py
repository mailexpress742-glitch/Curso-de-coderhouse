"""Recuperador híbrido: BM25 (léxico) + Pinecone (semántico) combinados con un EnsembleRetriever.

BM25 acierta con términos exactos y nombres propios (un código de error, el nombre de un
producto); la búsqueda vectorial acierta con paráfrasis. El `EnsembleRetriever` combina las
dos listas con Reciprocal Rank Fusion ponderado.
"""

import asyncio
import logging
import re
import unicodedata
from typing import Any, Protocol, Self

from langchain_classic.retrievers import EnsembleRetriever
from langchain_community.retrievers import BM25Retriever
from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from langchain_pinecone import PineconeVectorStore
from pinecone import Pinecone

from app.config import Settings
from app.rag.documents import build_chunks
from app.rag.embeddings import build_embeddings, embedding_dimension
from app.rag.store import IngestReport, ensure_index, ingest
from app.schemas import Passage

logger = logging.getLogger(__name__)

STOPWORDS = {
    "a", "al", "con", "como", "cómo", "de", "del", "el", "en", "es", "la", "las", "lo", "los",
    "me", "para", "por", "que", "qué", "se", "su", "un", "una", "y",
}  # fmt: skip


def tokenize(text: str) -> list[str]:
    """Minúsculas, sin tildes y sin palabras vacías."""
    text = unicodedata.normalize("NFKD", text.lower())
    text = "".join(char for char in text if not unicodedata.combining(char))
    return [word for word in re.findall(r"\w+", text) if word not in STOPWORDS]


class ThreadedPineconeRetriever(BaseRetriever):
    """Busca en Pinecone con el cliente sincrónico, en un hilo.

    El cliente asíncrono de `langchain-pinecone` comparte una sesión HTTP entre búsquedas y,
    con varias tareas a la vez, una la cierra mientras otra la usa ("Session is closed"). Con
    esta clase cada búsqueda va a un hilo con el cliente sincrónico, que es seguro entre hilos
    y no bloquea el event loop: `ainvoke` ejecuta `_get_relevant_documents` en un executor.
    """

    store: Any
    k: int = 4

    def _get_relevant_documents(
        self, query: str, *, run_manager: CallbackManagerForRetrieverRun
    ) -> list[Document]:
        return self.store.similarity_search(query, k=self.k)


class KnowledgeSearch(Protocol):
    """Lo que necesitan las herramientas de una base de conocimiento."""

    @property
    def indexed_chunks(self) -> int: ...

    async def search(self, query: str, max_results: int | None = None) -> list[Passage]: ...


def to_passage(doc: Document) -> Passage:
    meta = doc.metadata
    return Passage(
        fuente=meta["source"],
        seccion=max(1, int(meta.get("page", 1))),  # Pinecone devuelve los números como float
        categoria=meta.get("categoria", "sin-categoria"),
        etiquetas=list(meta.get("etiquetas", [])),
        texto=doc.page_content,
    )


class KnowledgeBase:
    """La base de conocimiento: documentos de `knowledge/` indexados en Pinecone."""

    def __init__(
        self,
        vector_retriever: BaseRetriever,
        chunks: list[Document],
        *,
        k: int = 4,
        bm25_weight: float = 0.4,
        report: IngestReport | None = None,
    ) -> None:
        self.k = k
        self.chunks = chunks
        self.report = report
        self.vector_retriever = vector_retriever
        self.bm25_retriever = BM25Retriever.from_documents(chunks, k=k, preprocess_func=tokenize)
        self.ensemble = EnsembleRetriever(
            retrievers=[self.bm25_retriever, vector_retriever],
            weights=[bm25_weight, 1 - bm25_weight],
            id_key="chunk_id",
        )

    @property
    def indexed_chunks(self) -> int:
        return len(self.chunks)

    @classmethod
    async def create(cls, settings: Settings) -> Self:
        """Prepara el índice (lo crea si falta), sincroniza los documentos y arma el recuperador."""
        return await asyncio.to_thread(cls._build, settings)

    @classmethod
    def _build(cls, settings: Settings) -> Self:
        embeddings = build_embeddings(settings)
        pc = Pinecone(api_key=settings.pinecone_api_key.get_secret_value())
        ensure_index(
            pc,
            settings.index_name,
            embedding_dimension(embeddings),
            cloud=settings.cloud,
            region=settings.region,
        )
        index = pc.Index(settings.index_name)
        # El texto de cada fragmento se guarda en la metadata, así que al recuperar no hace
        # falta consultar ninguna otra base de datos.
        store = PineconeVectorStore(
            index=index, embedding=embeddings, text_key="text", namespace=settings.namespace
        )
        chunks = build_chunks(settings.knowledge_dir, settings.chunk_size, settings.chunk_overlap)
        report = ingest(index, store, chunks, settings.namespace)
        logger.info(
            "base de conocimiento lista: %d fragmentos (%d nuevos, %d sin cambios, %d borrados)",
            report.chunks,
            report.added,
            report.unchanged,
            report.deleted,
        )
        retriever = ThreadedPineconeRetriever(store=store, k=settings.top_k)
        return cls(
            retriever, chunks, k=settings.top_k, bm25_weight=settings.bm25_weight, report=report
        )

    async def search(self, query: str, max_results: int | None = None) -> list[Passage]:
        """Los fragmentos más relevantes, combinando resultados léxicos y semánticos."""
        docs = await self.ensemble.ainvoke(query)
        return [to_passage(doc) for doc in docs[: max_results or self.k]]

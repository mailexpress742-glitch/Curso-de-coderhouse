"""Índice de Pinecone: crearlo si falta y sincronizarlo con los documentos de knowledge/.

Estas funciones son sincrónicas (el SDK de Pinecone lo es). Se llaman siempre desde un hilo
(`asyncio.to_thread`) para no bloquear el event loop.
"""

import logging
from dataclasses import dataclass
from typing import Any

from langchain_core.documents import Document
from pinecone import ServerlessSpec

logger = logging.getLogger(__name__)

DELETE_BATCH = 500


class IndexDimensionError(Exception):
    """El índice existente tiene otra dimensión que los embeddings configurados."""


@dataclass
class IngestReport:
    chunks: int = 0
    added: int = 0
    unchanged: int = 0
    deleted: int = 0


def ensure_index(pc: Any, name: str, dimension: int, *, cloud: str, region: str) -> bool:
    """Verifica que el índice exista y lo crea (Serverless) si falta. Devuelve True si lo creó."""
    if pc.has_index(name):
        existing = pc.describe_index(name).dimension
        if existing != dimension:
            raise IndexDimensionError(
                f"el índice '{name}' tiene dimensión {existing} pero los embeddings generan "
                f"vectores de {dimension}. Usá otro INDEX_NAME o borrá el índice desde Pinecone."
            )
        logger.info("el índice '%s' ya existe (dimensión %d)", name, existing)
        return False

    logger.info(
        "creando el índice serverless '%s' (%s/%s, dimensión %d)", name, cloud, region, dimension
    )
    pc.create_index(
        name=name,
        dimension=dimension,
        metric="cosine",
        spec=ServerlessSpec(cloud=cloud, region=region),
    )
    return True


def list_ids(index: Any, namespace: str) -> list[str]:
    return [id_ for page in index.list(namespace=namespace) for id_ in page]


def ingest(index: Any, vector_store: Any, chunks: list[Document], namespace: str) -> IngestReport:
    """Sincroniza el namespace con los fragmentos calculados desde la carpeta.

    Solo calcula embeddings de los fragmentos que todavía no están en el índice, y borra los de
    archivos que cambiaron o que ya no existen. Volver a correrlo no cuesta nada.
    """
    report = IngestReport(chunks=len(chunks))
    wanted = {chunk.id for chunk in chunks}
    existing = set(list_ids(index, namespace))

    stale = sorted(existing - wanted)
    for start in range(0, len(stale), DELETE_BATCH):
        index.delete(ids=stale[start : start + DELETE_BATCH], namespace=namespace)
    report.deleted = len(stale)

    new = [chunk for chunk in chunks if chunk.id not in existing]
    report.unchanged = len(chunks) - len(new)
    if new:
        vector_store.add_documents(new, ids=[chunk.id for chunk in new])
        report.added = len(new)
    return report

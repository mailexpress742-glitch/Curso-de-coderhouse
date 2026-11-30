"""Los servicios que usa la API: Redis, la base de conocimiento, el grafo y los workers."""

from collections.abc import AsyncIterator, Callable
from contextlib import AbstractAsyncContextManager, asynccontextmanager
from dataclasses import dataclass

from langgraph.checkpoint.redis.aio import AsyncRedisSaver
from redis.asyncio import Redis

from app.agents.supervisor import Limits
from app.config import Settings
from app.graph import Models, build_graph, build_model
from app.hitl import Outbox
from app.jobs import JobStore
from app.outbox import RedisOutbox
from app.rag.retriever import KnowledgeBase, KnowledgeSearch
from app.worker import JobRunner


@dataclass
class Services:
    redis: Redis
    store: JobStore
    runner: JobRunner
    outbox: Outbox
    knowledge: KnowledgeSearch
    # Si está definida, la API exige este valor en el header X-API-Key.
    api_key: str | None = None


ServicesFactory = Callable[[], AbstractAsyncContextManager[Services]]


def default_services(settings: Settings) -> ServicesFactory:
    """Servicios de producción: Redis para el estado y los checkpoints, Pinecone para el RAG y
    el modelo de lenguaje real."""

    @asynccontextmanager
    async def factory() -> AsyncIterator[Services]:
        redis = Redis.from_url(settings.redis_url, decode_responses=True)
        store = JobStore(redis, ttl_s=settings.job_ttl_s)
        outbox = RedisOutbox(redis)
        # Crea el índice si falta y sube los documentos nuevos. Es idempotente.
        knowledge = await KnowledgeBase.create(settings)

        async with AsyncRedisSaver.from_conn_string(settings.redis_url) as checkpointer:
            await checkpointer.asetup()
            graph = build_graph(
                Models.same(build_model(settings)),
                knowledge,
                outbox,
                checkpointer,
                Limits(max_steps=settings.max_steps, max_attempts=settings.max_attempts),
            )
            runner = JobRunner(
                graph,
                store,
                concurrency=settings.worker_concurrency,
                recursion_limit=settings.recursion_limit,
                timeout_s=settings.job_timeout_s,
            )
            await runner.start()
            api_key = (
                settings.api_key_secret.get_secret_value() if settings.api_key_secret else None
            )
            try:
                yield Services(redis, store, runner, outbox, knowledge, api_key)
            finally:
                await runner.stop()
                await redis.aclose()

    return factory

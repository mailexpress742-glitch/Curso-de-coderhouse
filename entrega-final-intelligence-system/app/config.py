"""Configuración del sistema. Todo sale de variables de entorno: no hay nombres de índices,
modelos ni claves escritos en el código."""

import os
from pathlib import Path
from typing import Self

from pydantic import BaseModel, Field, SecretStr, model_validator

BASE_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseModel):
    # --- Modelo de lenguaje ---
    provider: str = Field(default="openai", pattern="^(openai|anthropic)$")
    openai_api_key: SecretStr | None = None
    anthropic_api_key: SecretStr | None = None
    openai_model: str = "gpt-5-mini"
    anthropic_model: str = "claude-opus-5-5"

    # --- Redis: estado de los jobs y checkpoints del grafo ---
    # Hace falta Redis con RediSearch y RedisJSON (la imagen redis/redis-stack-server los trae).
    redis_url: str = "redis://localhost:6379/0"
    job_ttl_s: int = Field(default=7 * 24 * 3600, ge=60)

    # --- RAG: base de conocimiento en Pinecone ---
    pinecone_api_key: SecretStr
    index_name: str = Field(default="intelligence-kb", min_length=1)
    namespace: str = "soporte"
    cloud: str = "aws"
    region: str = "us-east-1"
    knowledge_dir: Path = BASE_DIR / "knowledge"
    # Con "local" los embeddings se calculan en la máquina y no hace falta ninguna key.
    embeddings_provider: str = Field(default="local", pattern="^(local|openai)$")
    local_embedding_model: str = "jinaai/jina-embeddings-v2-base-es"
    openai_embedding_model: str = "text-embedding-3-small"
    chunk_size: int = Field(default=500, ge=100, le=2000)
    chunk_overlap: int = Field(default=50, ge=0)
    top_k: int = Field(default=4, ge=1, le=10)
    # Peso de BM25 en la combinación; el de la búsqueda vectorial es el complemento.
    bm25_weight: float = Field(default=0.4, ge=0, le=1)

    # --- Workers y límites ---
    worker_concurrency: int = Field(default=5, ge=1, le=50)
    job_timeout_s: int = Field(default=300, ge=10)
    max_steps: int = Field(default=10, ge=3, le=30)
    max_attempts: int = Field(default=2, ge=1, le=5)
    recursion_limit: int = Field(default=60, ge=10, le=200)

    # --- API ---
    # Si se define, todos los endpoints (salvo /health) exigen el header X-API-Key.
    api_key_secret: SecretStr | None = None
    log_level: str = Field(default="INFO", pattern="^(DEBUG|INFO|WARNING|ERROR)$")

    # --- Observabilidad (Arize Phoenix). Sin endpoint no se envían trazas. ---
    phoenix_endpoint: str | None = None
    phoenix_project: str = "intelligence-system"

    @model_validator(mode="after")
    def check_consistency(self) -> Self:
        if self.api_key is None:
            raise ValueError(f"falta {self.provider.upper()}_API_KEY para usar {self.provider}")
        if self.embeddings_provider == "openai" and self.openai_api_key is None:
            raise ValueError("falta OPENAI_API_KEY para usar embeddings de OpenAI")
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("el overlap tiene que ser menor que el tamaño de los fragmentos")
        return self

    @property
    def api_key(self) -> SecretStr | None:
        return self.openai_api_key if self.provider == "openai" else self.anthropic_api_key

    @property
    def model(self) -> str:
        return self.openai_model if self.provider == "openai" else self.anthropic_model

    @classmethod
    def from_env(cls) -> Self:
        env = os.getenv
        values = {
            "provider": env("LLM_PROVIDER"),
            "openai_api_key": env("OPENAI_API_KEY"),
            "anthropic_api_key": env("ANTHROPIC_API_KEY"),
            "openai_model": env("OPENAI_MODEL"),
            "anthropic_model": env("ANTHROPIC_MODEL"),
            "redis_url": env("REDIS_URL"),
            "job_ttl_s": env("JOB_TTL_S"),
            "pinecone_api_key": env("PINECONE_API_KEY"),
            "index_name": env("INDEX_NAME"),
            "namespace": env("PINECONE_NAMESPACE"),
            "cloud": env("PINECONE_CLOUD"),
            "region": env("PINECONE_REGION"),
            "knowledge_dir": env("KNOWLEDGE_DIR"),
            "embeddings_provider": env("EMBEDDINGS_PROVIDER"),
            "local_embedding_model": env("LOCAL_EMBEDDING_MODEL"),
            "openai_embedding_model": env("OPENAI_EMBEDDING_MODEL"),
            "chunk_size": env("RAG_CHUNK_SIZE"),
            "chunk_overlap": env("RAG_CHUNK_OVERLAP"),
            "top_k": env("RAG_TOP_K"),
            "bm25_weight": env("BM25_WEIGHT"),
            "worker_concurrency": env("WORKER_CONCURRENCY"),
            "job_timeout_s": env("JOB_TIMEOUT_S"),
            "max_steps": env("SUPERVISOR_MAX_STEPS"),
            "max_attempts": env("SUPERVISOR_MAX_ATTEMPTS"),
            "recursion_limit": env("GRAPH_RECURSION_LIMIT"),
            "api_key_secret": env("API_KEY"),
            "log_level": env("LOG_LEVEL"),
            "phoenix_endpoint": env("PHOENIX_COLLECTOR_ENDPOINT"),
            "phoenix_project": env("PHOENIX_PROJECT_NAME"),
        }
        # Las variables vacías del .env cuentan como no definidas.
        return cls.model_validate({key: value for key, value in values.items() if value})

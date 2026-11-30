"""The Intelligence System: API REST de un sistema de agentes con RAG.

    POST /tasks                encola una tarea y devuelve un job_id (no espera el resultado)
    GET  /tasks/{id}           estado del job y flujo completo del grafo de agentes
    POST /tasks/{id}/approve   aprueba o rechaza una acción crítica en pausa
    POST /knowledge/search     búsqueda híbrida directa en la base de conocimiento
    GET  /health               estado de Redis y de la base de conocimiento

La documentación interactiva está en /docs.
"""

import logging
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from dotenv import load_dotenv
from fastapi import FastAPI, Request

from app.api.routes import protected, public
from app.config import Settings
from app.observability import setup_observability
from app.services import ServicesFactory, default_services

logger = logging.getLogger(__name__)

DESCRIPTION = """
Sistema de inteligencia con **RAG**, **agentes con supervisor** y **trazabilidad completa**.

Una tarea compleja recorre un grafo de agentes: el *investigador* consulta el catálogo y las
reseñas, el agente de *conocimiento* busca en la base de conocimiento (RAG híbrido sobre
Pinecone), el *analista* calcula, el *sintetizador* redacta y, si hace falta una acción con
efectos secundarios, una persona la aprueba antes de ejecutarse.
"""

TAGS = [
    {
        "name": "Tareas",
        "description": "Encolar tareas, seguir su avance y aprobar acciones críticas.",
    },
    {"name": "Base de conocimiento", "description": "Búsqueda híbrida sobre los documentos."},
    {"name": "Acciones", "description": "Acciones con efectos secundarios ya aprobadas."},
    {"name": "Sistema", "description": "Salud del sistema."},
]


def configure_logging(level: str) -> None:
    logging.basicConfig(
        level=level,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        force=True,
    )
    # Los clientes HTTP imprimen cada request y taparían los logs del sistema.
    for noisy in ("httpx", "httpx2", "httpcore", "urllib3"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


def create_app(services_factory: ServicesFactory | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        factory = services_factory
        if factory is None:
            load_dotenv()
            settings = Settings.from_env()
            configure_logging(settings.log_level)
            setup_observability(settings)
            factory = default_services(settings)
        async with factory() as services:
            app.state.services = services
            logger.info("sistema listo")
            yield

    # FastAPI trae trazado nativo de OpenTelemetry: con Phoenix configurado traza cada request
    # HTTP. El polling del cliente llenaría el dashboard de trazas irrelevantes, así que se
    # apaga; lo que interesa son las trazas del grafo (nodos, herramientas y llamadas al modelo).
    app = FastAPI(
        title="The Intelligence System",
        version="1.0.0",
        description=DESCRIPTION,
        openapi_tags=TAGS,
        lifespan=lifespan,
        telemetry={"tracing": False},
    )

    @app.middleware("http")
    async def request_id(request: Request, call_next):  # type: ignore[no-untyped-def]
        """Cada respuesta lleva un X-Request-ID (el que mandó el cliente o uno nuevo)."""
        rid = request.headers.get("x-request-id") or uuid.uuid4().hex[:12]
        response = await call_next(request)
        response.headers["X-Request-ID"] = rid
        return response

    app.include_router(protected)
    app.include_router(public)
    return app


app = create_app()

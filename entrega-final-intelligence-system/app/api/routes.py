"""Endpoints de la API. Todo lo que entra y sale está validado con modelos de Pydantic."""

from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Request, Response, status

from app.api.security import require_api_key
from app.jobs import Job, JobStatus
from app.schemas import (
    Approval,
    HealthStatus,
    KnowledgeSearchRequest,
    Passage,
    TaskAccepted,
    TaskCreate,
)
from app.services import Services

protected = APIRouter(dependencies=[Depends(require_api_key)])
public = APIRouter()


def services(request: Request) -> Services:
    return request.app.state.services


@protected.post(
    "/tasks",
    status_code=status.HTTP_202_ACCEPTED,
    response_model=TaskAccepted,
    tags=["Tareas"],
    summary="Encolar una tarea",
    description=(
        "Valida la tarea, la encola y responde enseguida con un `job_id`: **no espera** al "
        "agente. Se consulta el avance con `GET /tasks/{job_id}`. Con `conversation_id` la tarea "
        "continúa una conversación anterior."
    ),
)
async def create_task(body: TaskCreate, request: Request, response: Response) -> TaskAccepted:
    svc = services(request)
    job = await svc.store.create(body.pregunta, body.conversation_id)
    await svc.runner.submit(job.id)
    response.headers["Location"] = f"/tasks/{job.id}"
    return TaskAccepted(job_id=job.id, conversation_id=job.conversation_id, status=job.status)


@protected.get(
    "/tasks",
    response_model=list[Job],
    tags=["Tareas"],
    summary="Tareas recientes",
)
async def list_tasks(request: Request, limit: int = 20) -> list[Job]:
    return await services(request).store.list_recent(max(1, min(limit, 100)))


@protected.get(
    "/tasks/{job_id}",
    response_model=Job,
    tags=["Tareas"],
    summary="Estado de una tarea",
    description=(
        "Estados: `PENDING`, `RUNNING`, `WAITING_APPROVAL` (espera a una persona), `DONE` y "
        "`FAILED`. Incluye el flujo completo del grafo: cada decisión del supervisor y cada "
        "aporte de los agentes."
    ),
    responses={404: {"description": "No existe esa tarea"}},
)
async def get_task(job_id: str, request: Request) -> Job:
    job = await services(request).store.get(job_id)
    if job is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "no existe esa tarea")
    return job


@protected.post(
    "/tasks/{job_id}/approve",
    status_code=status.HTTP_202_ACCEPTED,
    response_model=TaskAccepted,
    tags=["Tareas"],
    summary="Aprobar o rechazar una acción crítica",
    description=(
        "Reanuda una tarea que quedó en `WAITING_APPROVAL`. Si se aprueba, se ejecuta la acción "
        "con efectos secundarios (por ejemplo, enviar un email); si se rechaza, no se ejecuta."
    ),
    responses={
        404: {"description": "No existe esa tarea"},
        409: {"description": "La tarea no está esperando una aprobación"},
    },
)
async def approve_task(job_id: str, body: Approval, request: Request) -> TaskAccepted:
    svc = services(request)
    job = await svc.store.get(job_id)
    if job is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "no existe esa tarea")
    # El cambio de estado es atómico: dos aprobaciones a la vez no reanudan el job dos veces.
    moved = await svc.store.transition(job_id, JobStatus.WAITING_APPROVAL, JobStatus.PENDING)
    if not moved:
        raise HTTPException(status.HTTP_409_CONFLICT, "la tarea no está esperando una aprobación")
    await svc.runner.submit(job_id, {"aprobado": body.aprobado, "comentario": body.comentario})
    return TaskAccepted(
        job_id=job_id, conversation_id=job.conversation_id, status=JobStatus.PENDING
    )


@protected.get(
    "/conversations/{conversation_id}",
    response_model=list[Job],
    tags=["Tareas"],
    summary="Los turnos de una conversación",
    responses={404: {"description": "No existe esa conversación"}},
)
async def get_conversation(conversation_id: str, request: Request) -> list[Job]:
    jobs = await services(request).store.conversation_jobs(conversation_id)
    if not jobs:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "no existe esa conversación")
    return jobs


@protected.post(
    "/knowledge/search",
    response_model=list[Passage],
    tags=["Base de conocimiento"],
    summary="Buscar en la base de conocimiento",
    description=(
        "Búsqueda híbrida (BM25 + vectorial en Pinecone) directa, sin pasar por los agentes. "
        "Es la misma que usa el agente de conocimiento."
    ),
)
async def search_knowledge(body: KnowledgeSearchRequest, request: Request) -> list[Passage]:
    return await services(request).knowledge.search(body.consulta, body.max_resultados)


@protected.get(
    "/outbox",
    tags=["Acciones"],
    summary="Emails enviados por el sistema",
    description="Evidencia de las acciones críticas que una persona aprobó.",
)
async def get_outbox(request: Request) -> list[dict[str, Any]]:
    return await services(request).outbox.list()  # type: ignore[attr-defined]


@public.get(
    "/health",
    response_model=HealthStatus,
    tags=["Sistema"],
    summary="Estado del sistema",
)
async def health(request: Request) -> HealthStatus:
    svc = services(request)
    try:
        redis_ok = bool(await svc.redis.ping())
    except Exception:
        redis_ok = False
    chunks = svc.knowledge.indexed_chunks
    ready = chunks > 0
    return HealthStatus(
        status="ok" if redis_ok and ready else "degradado",
        redis=redis_ok,
        base_de_conocimiento=ready,
        fragmentos_indexados=chunks,
    )

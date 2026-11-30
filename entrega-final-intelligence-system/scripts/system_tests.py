"""Pruebas del sistema de punta a punta contra la API en marcha.

python scripts/system_tests.py
python scripts/system_tests.py --url http://localhost:8000 --api-key <clave>

Cada prueba manda una tarea real, espera el resultado y verifica lo que tiene que cumplir. Como
usan el modelo de lenguaje de verdad, cada ejecución gasta tokens. Todas dejan sus trazas en
Phoenix (http://localhost:6006). El reporte queda en docs/reporte_pruebas.json.
"""

import argparse
import asyncio
import json
import re
import sys
import time
from collections.abc import Awaitable, Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import httpx

REPORT = Path(__file__).resolve().parent.parent / "docs" / "reporte_pruebas.json"
TERMINAL = {"DONE", "FAILED"}


@dataclass
class Outcome:
    name: str
    description: str
    passed: bool = False
    seconds: float = 0.0
    checks: list[str] = field(default_factory=list)
    failures: list[str] = field(default_factory=list)
    job_ids: list[str] = field(default_factory=list)
    answer: str = ""
    error: str | None = None


class Check:
    """Acumula verificaciones: una prueba falla si alguna no se cumple."""

    def __init__(self, outcome: Outcome) -> None:
        self.outcome = outcome

    def that(self, condition: bool, description: str) -> None:
        (self.outcome.checks if condition else self.outcome.failures).append(description)


class Client:
    def __init__(self, http: httpx.AsyncClient) -> None:
        self.http = http

    async def submit(self, pregunta: str, conversation_id: str | None = None) -> dict[str, Any]:
        body: dict[str, Any] = {"pregunta": pregunta}
        if conversation_id:
            body["conversation_id"] = conversation_id
        response = await self.http.post("/tasks", json=body)
        response.raise_for_status()
        return response.json()

    async def wait(self, job_id: str, *statuses: str, timeout: float = 400) -> dict[str, Any]:
        async with asyncio.timeout(timeout):
            while True:
                job = (await self.http.get(f"/tasks/{job_id}")).json()
                if job["status"] in statuses:
                    return job
                await asyncio.sleep(1.5)

    async def run(self, pregunta: str, conversation_id: str | None = None) -> dict[str, Any]:
        accepted = await self.submit(pregunta, conversation_id)
        job = await self.wait(accepted["job_id"], *TERMINAL)
        return job

    async def outbox(self) -> list[dict[str, Any]]:
        return (await self.http.get("/outbox")).json()


async def sent_to(api: "Client", recipient: str) -> list[dict[str, Any]]:
    """Los emails enviados a un destinatario. Cada prueba usa el suyo, así que no se pisan."""
    return [mail for mail in await api.outbox() if mail["destinatario"] == recipient]


def agents_used(job: dict[str, Any]) -> set[str]:
    return {event["nodo"] for event in job["flujo"]}


def mentions(text: str, *patterns: str) -> bool:
    return all(re.search(pattern, text, re.IGNORECASE) for pattern in patterns)


# ---------------------------------------------------------------------------
# Escenarios
# ---------------------------------------------------------------------------


async def rag_only(api: Client, check: Check) -> str:
    """RAG puro: la respuesta está en la base de conocimiento."""
    job = await api.run(
        "Un cliente recibió el parlante defectuoso. ¿Qué opciones tiene según la política de "
        "garantía y en cuánto tiempo se despacha el reemplazo?"
    )
    check.outcome.job_ids.append(job["id"])
    answer = job["resultado"] or ""
    check.that(job["status"] == "DONE", "la tarea terminó en DONE")
    check.that("conocimiento" in agents_used(job), "intervino el agente de conocimiento (RAG)")
    check.that("investigador" not in agents_used(job), "no consultó el catálogo sin necesidad")
    check.that(mentions(answer, r"48 horas"), "la respuesta indica el plazo de 48 horas")
    check.that(mentions(answer, r"02_garantia_y_devoluciones"), "cita el documento de origen")
    return answer


async def catalog_only(api: Client, check: Check) -> str:
    """Razonamiento con herramientas: reseñas del catálogo y cálculo, sin RAG."""
    job = await api.run(
        "¿Cuál es el puntaje promedio y el sentimiento de las reseñas del Teclado Forja K1?"
    )
    check.outcome.job_ids.append(job["id"])
    answer = job["resultado"] or ""
    check.that(job["status"] == "DONE", "la tarea terminó en DONE")
    check.that({"investigador", "analista"} <= agents_used(job), "investigador y analista")
    check.that(mentions(answer, r"4[.,]33"), "calculó el promedio correcto (4,33)")
    return answer


async def full_flow(api: Client, check: Check) -> str:
    """El caso completo: reseñas + política + análisis + síntesis."""
    job = await api.run(
        "Los clientes se quejan de la conexión de los Auriculares Aurora X. Revisá qué dicen "
        "las reseñas, consultá el procedimiento de soporte para desconexiones y el criterio de "
        "escalamiento a calidad, y proponé un plan de acción."
    )
    check.outcome.job_ids.append(job["id"])
    answer = job["resultado"] or ""
    used = agents_used(job)
    check.that(job["status"] == "DONE", "la tarea terminó en DONE")
    check.that(
        {"investigador", "conocimiento", "analista", "sintetizador"} <= used,
        "intervinieron los cuatro agentes especialistas",
    )
    check.that(mentions(answer, r"firmware"), "el plan menciona la actualización de firmware")
    check.that(
        mentions(answer, r"01_soporte_conexion_bluetooth|03_escalamiento_de_calidad"),
        "cita documentos de la base de conocimiento",
    )
    supervisor_steps = [e for e in job["flujo"] if e["nodo"] == "supervisor"]
    check.that(supervisor_steps[-1]["destino"] == "FINISH", "el supervisor cerró con FINISH")
    return answer


async def hitl_approve(api: Client, check: Check) -> str:
    """Human-in-the-loop: la acción crítica se pausa y se ejecuta solo si se aprueba."""
    already_sent = len(await sent_to(api, "calidad@ejemplo.com"))
    accepted = await api.submit(
        "Compará las reseñas de los Auriculares Aurora X con las del Parlante Brisa Mini, "
        "armá un informe breve y enviáselo por email a calidad@ejemplo.com."
    )
    check.outcome.job_ids.append(accepted["job_id"])
    job = await api.wait(accepted["job_id"], "WAITING_APPROVAL", *TERMINAL)
    check.that(job["status"] == "WAITING_APPROVAL", "la tarea se pausó esperando aprobación")
    check.that(
        (job["accion_pendiente"] or {}).get("destinatario") == "calidad@ejemplo.com",
        "la acción pendiente muestra el destinatario",
    )
    check.that(
        len(await sent_to(api, "calidad@ejemplo.com")) == already_sent,
        "mientras espera, el email no salió",
    )
    approval = await api.http.post(
        f"/tasks/{accepted['job_id']}/approve", json={"aprobado": True, "comentario": "ok"}
    )
    check.that(approval.status_code == 202, "la aprobación se aceptó (202)")
    job = await api.wait(accepted["job_id"], *TERMINAL)
    check.that(job["status"] == "DONE", "después de aprobar, la tarea terminó en DONE")
    check.that(
        len(await sent_to(api, "calidad@ejemplo.com")) == already_sent + 1,
        "el email se envió una vez",
    )
    return job["resultado"] or ""


async def hitl_reject(api: Client, check: Check) -> str:
    """Human-in-the-loop: si se rechaza, la acción no se ejecuta."""
    already_sent = len(await sent_to(api, "gerencia@ejemplo.com"))
    accepted = await api.submit(
        "Analizá las reseñas del Teclado Forja K1 y enviá el resumen por email a "
        "gerencia@ejemplo.com."
    )
    check.outcome.job_ids.append(accepted["job_id"])
    job = await api.wait(accepted["job_id"], "WAITING_APPROVAL", *TERMINAL)
    check.that(job["status"] == "WAITING_APPROVAL", "la tarea se pausó esperando aprobación")
    await api.http.post(
        f"/tasks/{accepted['job_id']}/approve",
        json={"aprobado": False, "comentario": "no corresponde enviarlo"},
    )
    job = await api.wait(accepted["job_id"], *TERMINAL)
    check.that(job["status"] == "DONE", "la tarea cerró sin ejecutar la acción")
    check.that(
        len(await sent_to(api, "gerencia@ejemplo.com")) == already_sent, "el email NO se envió"
    )
    check.that(job["acciones_ejecutadas"] == [], "no hay acciones ejecutadas")
    return job["resultado"] or ""


async def conversation(api: Client, check: Check) -> str:
    """Conversación: la segunda pregunta solo se entiende con la primera."""
    first = await api.submit(
        "Un cliente quiere devolver unos auriculares porque se arrepintió de la compra. ¿Qué "
        "plazo tiene para hacerlo?"
    )
    check.outcome.job_ids.append(first["job_id"])
    await api.wait(first["job_id"], *TERMINAL)
    second = await api.submit(
        "¿Y quién paga el envío de esa devolución?", conversation_id=first["conversation_id"]
    )
    check.outcome.job_ids.append(second["job_id"])
    job = await api.wait(second["job_id"], *TERMINAL)
    answer = job["resultado"] or ""
    check.that(job["status"] == "DONE", "el segundo turno terminó en DONE")
    check.that(
        mentions(answer, r"empresa|nosotros|a cargo"),
        "responde que el envío lo cubre la empresa (entendió el contexto)",
    )
    turns = (await api.http.get(f"/conversations/{first['conversation_id']}")).json()
    check.that(len(turns) == 2, "la conversación tiene los dos turnos")
    return answer


async def missing_information(api: Client, check: Check) -> str:
    """No inventa: cuando la información no está, lo dice."""
    job = await api.run(
        "¿Cuál es la política de vacaciones del personal de soporte y cuántos días tienen?"
    )
    check.outcome.job_ids.append(job["id"])
    answer = job["resultado"] or ""
    check.that(job["status"] == "DONE", "la tarea terminó en DONE")
    check.that(
        mentions(
            answer,
            r"no (tiene|pude|puedo|figura|encontr|hay|cuent|aparece|est[aá]|incluye)|ninguna",
        ),
        "admite que la información no está en la base",
    )
    check.that(not mentions(answer, r"\b\d+ días de vacaciones"), "no inventa una cifra")
    return answer


async def unknown_product(api: Client, check: Check) -> str:
    """Un error de herramienta (producto inexistente) se maneja sin inventar datos."""
    job = await api.run(
        "Compará el puntaje promedio de las reseñas del Mouse Zafiro con el del Teclado Forja K1."
    )
    check.outcome.job_ids.append(job["id"])
    answer = job["resultado"] or ""
    check.that(job["status"] == "DONE", "la tarea terminó en DONE")
    check.that(
        mentions(answer, r"zafiro", r"no (existe|figura|está|encontr)"), "avisa que no existe"
    )
    check.that(mentions(answer, r"4[.,]33"), "igual informa el dato del teclado")
    return answer


SCENARIOS: list[tuple[str, str, Callable[[Client, Check], Awaitable[str]]]] = [
    ("rag_solo", "Responde con la base de conocimiento (RAG)", rag_only),
    ("catalogo_y_calculo", "Herramientas de catálogo y cálculo", catalog_only),
    ("flujo_completo", "Reseñas + RAG + análisis + síntesis", full_flow),
    ("hitl_aprobado", "Acción crítica: pausa y aprobación", hitl_approve),
    ("hitl_rechazado", "Acción crítica: pausa y rechazo", hitl_reject),
    ("conversacion", "Continuidad entre turnos", conversation),
    ("sin_informacion", "No inventa lo que no está", missing_information),
    ("producto_inexistente", "Error de herramienta controlado", unknown_product),
]


async def execute(api: Client, name: str, description: str, scenario: Any) -> Outcome:
    outcome = Outcome(name, description)
    started = time.perf_counter()
    try:
        outcome.answer = await scenario(api, Check(outcome))
    except Exception as exc:
        outcome.error = f"{type(exc).__name__}: {exc}"
    outcome.seconds = round(time.perf_counter() - started, 1)
    outcome.passed = not outcome.failures and outcome.error is None
    return outcome


async def main(url: str, api_key: str | None, only: list[str]) -> int:
    headers = {"X-API-Key": api_key} if api_key else {}
    async with httpx.AsyncClient(base_url=url, timeout=30, headers=headers) as http:
        health = (await http.get("/health")).json()
        print(f"Sistema: {health}")
        if health["status"] != "ok":
            print("El sistema no está listo.")
            return 1

        chosen = [s for s in SCENARIOS if not only or s[0] in only]
        api = Client(http)
        print(f"\nEjecutando {len(chosen)} pruebas en paralelo contra {url}...\n")
        outcomes = await asyncio.gather(*[execute(api, *scenario) for scenario in chosen])

    for item in outcomes:
        mark = "OK   " if item.passed else "FALLÓ"
        print(f"[{mark}] {item.name:<22} {item.seconds:>6.1f} s  {item.description}")
        for failure in item.failures:
            print(f"          x {failure}")
        if item.error:
            print(f"          ! {item.error}")

    passed = sum(item.passed for item in outcomes)
    print(f"\n{passed}/{len(outcomes)} pruebas superadas")
    REPORT.parent.mkdir(exist_ok=True)
    results = {item.name: asdict(item) for item in outcomes}
    if only and REPORT.exists():
        # Con --only se actualizan solo esas pruebas y se conservan las demás del reporte.
        previous = {entry["name"]: entry for entry in json.loads(REPORT.read_text("utf-8"))}
        results = {**previous, **results}
    ordered = [results[name] for name, _, _ in SCENARIOS if name in results]
    REPORT.write_text(json.dumps(ordered, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Reporte: {REPORT}")
    return 0 if passed == len(outcomes) else 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Pruebas del sistema de punta a punta")
    parser.add_argument("--url", default="http://localhost:8000")
    parser.add_argument("--api-key", default=None)
    parser.add_argument("--only", nargs="*", default=[], help="nombres de pruebas a correr")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(asyncio.run(main(args.url, args.api_key, args.only)))

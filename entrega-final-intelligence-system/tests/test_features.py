"""Lo que suma el sistema final: RAG en el flujo, conversaciones, autenticación y documentación."""

import fakeredis
import pytest

from app.config import Settings
from app.jobs import JobStore
from app.observability import setup_observability
from conftest import Env, running_client, team, wait_for
from fakes import ScriptedModel, answer

QUESTION = "Los clientes se quejan de la conexión de los Auriculares Aurora X. ¿Qué hacemos?"


# --- RAG dentro del flujo de agentes ---


async def test_the_knowledge_agent_searches_the_knowledge_base_and_keeps_the_passages(env: Env):
    async with running_client(env, team()) as client:
        job_id = (await client.post("/tasks", json={"pregunta": QUESTION})).json()["job_id"]
        job = await wait_for(client, job_id, "DONE", "FAILED")

    assert job["status"] == "DONE"
    assert env.knowledge.queries == ["desconexiones bluetooth"]
    knowledge_events = [e for e in job["flujo"] if e["nodo"] == "conocimiento"]
    assert knowledge_events[0]["herramientas"] == ["buscar_en_base_de_conocimiento"]


async def test_the_synthesizer_receives_the_raw_passages_with_their_source(env: Env):
    synthesizer = ScriptedModel.with_script(answer("Plan de acción."))
    async with running_client(env, team(sintetizador=synthesizer)) as client:
        job_id = (await client.post("/tasks", json={"pregunta": QUESTION})).json()["job_id"]
        await wait_for(client, job_id, "DONE", "FAILED")

    prompt = str(synthesizer.seen[0])
    assert "01_soporte_conexion_bluetooth.md" in prompt
    assert "firmware 1.8" in prompt


async def test_the_search_endpoint_returns_validated_passages(env: Env):
    async with running_client(env, team()) as client:
        response = await client.post(
            "/knowledge/search", json={"consulta": "cuándo escalar", "max_resultados": 1}
        )
    assert response.status_code == 200
    assert response.json()[0]["fuente"] == "01_soporte_conexion_bluetooth.md"
    assert len(response.json()) == 1


@pytest.mark.parametrize(
    "body", [{"consulta": "ab"}, {"consulta": "garantía", "max_resultados": 99}]
)
async def test_the_search_endpoint_validates_its_input(env: Env, body):
    async with running_client(env, team()) as client:
        assert (await client.post("/knowledge/search", json=body)).status_code == 422


# --- Conversaciones ---


async def test_a_task_in_the_same_conversation_receives_the_previous_answers(env: Env):
    models = team()
    async with running_client(env, models) as client:
        first = (await client.post("/tasks", json={"pregunta": QUESTION})).json()
        await wait_for(client, first["job_id"], "DONE")

        second = (
            await client.post(
                "/tasks",
                json={
                    "pregunta": "¿Y si el cliente no usa Android?",
                    "conversation_id": first["conversation_id"],
                },
            )
        ).json()
        assert second["conversation_id"] == first["conversation_id"]
        await wait_for(client, second["job_id"], "DONE", "FAILED")

        turns = (await client.get(f"/conversations/{first['conversation_id']}")).json()

    assert [t["id"] for t in turns] == [first["job_id"], second["job_id"]]
    first_prompt = str(models.supervisor.seen[0])
    assert "Contexto de la conversación previa" not in first_prompt
    # El segundo turno arranca con la pregunta y la respuesta del primero.
    second_turn_prompt = str(models.supervisor.seen[5])
    assert "Contexto de la conversación previa" in second_turn_prompt
    assert "Recomiendo actualizar el firmware." in second_turn_prompt


async def test_a_new_task_gets_its_own_conversation(env: Env):
    async with running_client(env, team()) as client:
        a = (await client.post("/tasks", json={"pregunta": QUESTION})).json()
        b = (await client.post("/tasks", json={"pregunta": QUESTION})).json()
    assert a["conversation_id"] != b["conversation_id"]


async def test_an_unknown_conversation_is_404(env: Env):
    async with running_client(env, team()) as client:
        assert (await client.get("/conversations/no-existe")).status_code == 404


@pytest.mark.parametrize("conversation_id", ["corto", "tiene espacios!", "x" * 65])
async def test_the_conversation_id_is_validated(env: Env, conversation_id):
    async with running_client(env, team()) as client:
        response = await client.post(
            "/tasks", json={"pregunta": QUESTION, "conversation_id": conversation_id}
        )
    assert response.status_code == 422


async def test_recent_tasks_are_listed_newest_first(env: Env):
    async with running_client(env, team()) as client:
        ids = []
        for _ in range(3):
            ids.append((await client.post("/tasks", json={"pregunta": QUESTION})).json()["job_id"])
        listed = (await client.get("/tasks?limit=2")).json()
    assert [job["id"] for job in listed] == [ids[2], ids[1]]


async def test_the_conversation_survives_a_restart(env: Env):
    async with running_client(env, team()) as client:
        first = (await client.post("/tasks", json={"pregunta": QUESTION})).json()
        await wait_for(client, first["job_id"], "DONE")

    redis = fakeredis.FakeAsyncRedis(server=env.server, decode_responses=True)
    store = JobStore(redis)
    context = await store.conversation_context(
        await store.create("otra pregunta", first["conversation_id"])
    )
    assert "Recomiendo actualizar el firmware." in context


# --- Autenticación ---


async def test_without_an_api_key_configured_everything_is_open(env: Env):
    async with running_client(env, team()) as client:
        assert (await client.get("/tasks")).status_code == 200


async def test_requests_without_the_key_are_rejected(env: Env):
    async with running_client(env, team(), api_key="secreto-de-prueba") as client:
        assert (await client.get("/tasks")).status_code == 401
        assert (await client.post("/tasks", json={"pregunta": QUESTION})).status_code == 401
        bad = await client.get("/tasks", headers={"X-API-Key": "otra"})
        assert bad.status_code == 401


async def test_requests_with_the_right_key_are_accepted(env: Env):
    headers = {"X-API-Key": "secreto-de-prueba"}
    async with running_client(env, team(), api_key="secreto-de-prueba") as client:
        response = await client.post("/tasks", json={"pregunta": QUESTION}, headers=headers)
        assert response.status_code == 202


async def test_health_does_not_need_the_key(env: Env):
    async with running_client(env, team(), api_key="secreto-de-prueba") as client:
        assert (await client.get("/health")).status_code == 200


# --- Documentación de la API ---


async def test_the_openapi_schema_documents_every_endpoint(env: Env):
    async with running_client(env, team()) as client:
        spec = (await client.get("/openapi.json")).json()
    paths = spec["paths"]
    for path in ("/tasks", "/tasks/{job_id}", "/tasks/{job_id}/approve", "/knowledge/search"):
        assert path in paths
    assert spec["info"]["title"] == "The Intelligence System"
    assert "X-API-Key" in str(spec["components"]["securitySchemes"])
    assert paths["/tasks"]["post"]["summary"] == "Encolar una tarea"


async def test_every_response_carries_a_request_id(env: Env):
    async with running_client(env, team()) as client:
        response = await client.get("/health", headers={"X-Request-ID": "abc123"})
        assert response.headers["x-request-id"] == "abc123"
        assert len((await client.get("/health")).headers["x-request-id"]) == 12


# --- Configuración y observabilidad ---


def settings(**values) -> Settings:
    return Settings(anthropic_api_key="x", provider="anthropic", pinecone_api_key="p", **values)


def test_nothing_is_hardcoded_the_index_and_the_models_come_from_the_environment(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "anthropic")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "x")
    monkeypatch.setenv("PINECONE_API_KEY", "p")
    monkeypatch.setenv("INDEX_NAME", "mi-indice")
    monkeypatch.setenv("ANTHROPIC_MODEL", "otro-modelo")
    loaded = Settings.from_env()
    assert loaded.index_name == "mi-indice"
    assert loaded.model == "otro-modelo"


def test_the_pinecone_key_is_required(monkeypatch):
    monkeypatch.delenv("PINECONE_API_KEY", raising=False)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "x")
    monkeypatch.setenv("LLM_PROVIDER", "anthropic")
    with pytest.raises(ValueError, match="pinecone_api_key"):
        Settings.from_env()


def test_the_llm_key_of_the_provider_is_required():
    with pytest.raises(ValueError, match="OPENAI_API_KEY"):
        Settings(provider="openai", pinecone_api_key="p")


def test_observability_is_off_without_an_endpoint():
    assert setup_observability(settings()) is False

from collections.abc import Sequence
from typing import Any

from langchain_core.language_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.runnables import RunnableLambda
from pydantic import Field

from app.schemas import Passage


def call(name: str, args: dict[str, Any], call_id: str = "call_1") -> AIMessage:
    """Respuesta del modelo pidiendo usar una herramienta."""
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": call_id}])


def answer(text: str) -> AIMessage:
    return AIMessage(content=text)


class ScriptedModel(GenericFakeChatModel):
    """Modelo falso que devuelve respuestas de un guion, en orden, y guarda lo que recibió.

    Sirve para probar el grafo sin usar la API: el guion decide cuándo pide herramientas.
    """

    seen: list[list[BaseMessage]] = Field(default_factory=list)

    @classmethod
    def with_script(cls, *script: AIMessage) -> "ScriptedModel":
        return cls(messages=iter(script))

    def bind_tools(self, tools: Sequence[Any], **kwargs: Any) -> "ScriptedModel":
        return self

    def _generate(self, messages: list[BaseMessage], *args: Any, **kwargs: Any) -> Any:
        self.seen.append(list(messages))
        return super()._generate(messages, *args, **kwargs)


class ScriptedSupervisor:
    """Modelo con salida estructurada falso: devuelve las decisiones de un guion, en orden.

    Si el guion se termina repite la última, como haría un modelo atascado en un bucle.
    """

    def __init__(self, *decisions: Any) -> None:
        self.decisions = list(decisions)
        self.calls = 0
        self.seen: list[Any] = []

    def with_structured_output(self, schema: type, **kwargs: Any) -> RunnableLambda:
        def respond(messages: Any) -> Any:
            self.seen.append(messages)
            decision = self.decisions[min(self.calls, len(self.decisions) - 1)]
            self.calls += 1
            return decision

        return RunnableLambda(respond)


PASSAGES = [
    Passage(
        fuente="01_soporte_conexion_bluetooth.md",
        seccion=1,
        categoria="soporte-tecnico",
        etiquetas=["bluetooth"],
        texto="Si el cliente tiene firmware 1.8 debe actualizar a la versión 2.0.",
    ),
    Passage(
        fuente="03_escalamiento_de_calidad.md",
        seccion=2,
        categoria="calidad",
        etiquetas=["escalamiento"],
        texto="Se escala a calidad cuando hay tres o más reclamos del mismo problema.",
    ),
]


class FakeKnowledge:
    """Base de conocimiento falsa: devuelve siempre los mismos pasajes."""

    def __init__(self, passages: list[Passage] | None = None) -> None:
        self.passages = PASSAGES if passages is None else passages
        self.queries: list[str] = []

    @property
    def indexed_chunks(self) -> int:
        return 12

    async def search(self, query: str, max_results: int | None = None) -> list[Passage]:
        self.queries.append(query)
        return self.passages[: max_results or len(self.passages)]

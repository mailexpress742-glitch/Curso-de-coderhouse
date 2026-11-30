"""Agente sintetizador: redacta la respuesta final a partir de lo que aportaron los demás.
No tiene herramientas: solo puede usar los aportes que recibe."""

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage

from app.agents.common import build_specialist_input, text_of
from app.state import Contribucion

SYSTEM_PROMPT = """Sos el redactor de un equipo. Escribís la respuesta final para el usuario \
usando únicamente los aportes del investigador, del agente de conocimiento y del analista.

- No agregues datos que no estén en los aportes. Si algo no está, decilo.
- Usá las cifras tal como las calculó el analista, sin recalcularlas.
- Si dos aportes se contradicen, mencioná la diferencia en vez de elegir uno en silencio.
- Respondé en español, con una comparación clara y una recomendación fundamentada. Si hace \
falta un plan de acción, armalo con los procedimientos del agente de conocimiento. Citá de \
dónde sale cada dato: el agente ("(analista)", "(investigador)") o, para las políticas, el \
archivo ("(02_garantia_y_devoluciones.md)")."""


async def synthesize(
    model: BaseChatModel, question: str, instruction: str, contributions: list[Contribucion]
) -> str:
    prompt = build_specialist_input(question, instruction, contributions)
    response = await model.ainvoke([SystemMessage(SYSTEM_PROMPT), HumanMessage(prompt)])
    return text_of(response)

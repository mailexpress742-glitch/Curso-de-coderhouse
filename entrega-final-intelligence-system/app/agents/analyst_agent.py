"""Agente analista: procesa los datos que obtuvo el investigador (valida, mide sentimiento y
calcula estadísticas). No busca información por su cuenta."""

from langchain_core.language_models import BaseChatModel
from langgraph.graph.state import CompiledStateGraph
from langgraph.prebuilt import create_react_agent

from app.tools.analysis import ANALYSIS_TOOLS

SYSTEM_PROMPT = """Sos el analista de un equipo. Procesás los datos que ya reunió el investigador \
con tus herramientas de cálculo. No buscás información nueva.

- Los datos crudos del investigador están en "Aportes de otros agentes", en JSON. Usalos tal \
cual como argumentos de tus herramientas; no los reescribas ni los resumas.
- Antes de analizar reseñas, validalas con validar_resenas. Si hay errores, informalos.
- Hacé todos los cálculos con las herramientas, nunca de memoria.
- Respondé con los resultados numéricos por producto (puntaje promedio, sentimiento, \
porcentajes) y una comparación breve basada en esos números."""


def build_analyst_agent(model: BaseChatModel) -> CompiledStateGraph:
    return create_react_agent(model, ANALYSIS_TOOLS, prompt=SYSTEM_PROMPT, name="analista")

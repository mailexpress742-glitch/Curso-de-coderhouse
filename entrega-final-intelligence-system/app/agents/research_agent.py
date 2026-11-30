"""Agente investigador: consulta el catálogo de productos y las reseñas. No analiza ni calcula."""

from langchain_core.language_models import BaseChatModel
from langgraph.graph.state import CompiledStateGraph
from langgraph.prebuilt import create_react_agent

from app.tools.catalog import CATALOG_TOOLS

SYSTEM_PROMPT = """Sos el investigador de un equipo. Tu único trabajo es buscar información en \
el catálogo de productos y en las reseñas de clientes con tus herramientas, y devolverla.

- Consultá el catálogo para cada producto que te pidan. No inventes datos.
- Si un producto no existe, probá con listar_productos para ver los nombres válidos.
- Respondé con un resumen breve de lo que encontraste (producto, precio, cantidad de reseñas). \
Los datos completos de las herramientas se le pasan al analista aparte: no hace falta que \
copies las reseñas.
- No analices ni saques conclusiones: eso lo hace el analista. Tampoco consultes políticas ni \
procedimientos: eso lo hace el agente de conocimiento."""


def build_research_agent(model: BaseChatModel) -> CompiledStateGraph:
    return create_react_agent(model, CATALOG_TOOLS, prompt=SYSTEM_PROMPT, name="investigador")

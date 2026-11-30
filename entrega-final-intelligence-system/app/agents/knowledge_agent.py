"""Agente de conocimiento: responde con la información de la base de conocimiento (RAG)."""

from langchain_core.language_models import BaseChatModel
from langgraph.graph.state import CompiledStateGraph
from langgraph.prebuilt import create_react_agent

from app.rag.retriever import KnowledgeSearch
from app.tools.knowledge import build_knowledge_tool

SYSTEM_PROMPT = """Sos el especialista en conocimiento interno de un equipo. Respondés cómo debe \
actuar la empresa usando SOLO lo que encuentres en la base de conocimiento con tu herramienta.

- Buscá en la base cada tema que te pidan (procedimientos de soporte, garantías, escalamiento a \
calidad, comunicación con clientes, guías de producto). Hacé como máximo 3 búsquedas, con \
consultas distintas y específicas.
- Respondé únicamente con lo que dicen los pasajes. Si no encontrás la información, decí que \
no figura en la base de conocimiento: no inventes políticas ni plazos.
- Citá siempre el archivo de origen de cada dato, por ejemplo (02_garantia_y_devoluciones.md).
- No analices reseñas ni hagas cálculos: eso lo hace el analista."""


def build_knowledge_agent(model: BaseChatModel, knowledge: KnowledgeSearch) -> CompiledStateGraph:
    tools = [build_knowledge_tool(knowledge)]
    return create_react_agent(model, tools, prompt=SYSTEM_PROMPT, name="conocimiento")

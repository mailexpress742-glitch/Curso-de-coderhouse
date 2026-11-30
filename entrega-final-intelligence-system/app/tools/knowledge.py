"""Herramienta del agente de conocimiento: busca en la base de conocimiento (RAG)."""

from typing import Any

from langchain_core.tools import BaseTool, tool

from app.rag.retriever import KnowledgeSearch
from app.schemas import KnowledgeQuery, KnowledgeResult, ToolError


def build_knowledge_tool(knowledge: KnowledgeSearch) -> BaseTool:
    """Crea la herramienta de búsqueda sobre una base de conocimiento ya inicializada."""

    @tool(args_schema=KnowledgeQuery)
    async def buscar_en_base_de_conocimiento(
        consulta: str, max_resultados: int = 4
    ) -> dict[str, Any]:
        """Busca en la base de conocimiento interna: políticas, procedimientos y guías de producto.

        Usala para saber cómo debe actuar la empresa: el procedimiento de soporte ante un
        problema, la política de garantía y devoluciones, cuándo escalar un caso a calidad, cómo
        responder a un cliente o los problemas conocidos de un producto. Devuelve
        {"consulta", "pasajes": [{"fuente", "seccion", "categoria", "etiquetas", "texto"}]}.
        Cada pasaje trae el archivo del que sale, para poder citarlo. Si no hay nada relevante
        devuelve {"error": ...}: en ese caso no inventes la política, decí que no la encontraste.
        """
        passages = await knowledge.search(consulta, max_resultados)
        if not passages:
            return ToolError(
                error="no se encontraron pasajes relevantes en la base de conocimiento",
                sugerencia="Probá con otras palabras o con una consulta más específica.",
            ).model_dump()
        return KnowledgeResult(consulta=consulta, pasajes=passages).model_dump()

    return buscar_en_base_de_conocimiento

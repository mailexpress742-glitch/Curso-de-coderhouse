"""Las herramientas validan lo que reciben y lo que devuelven con Pydantic."""

import pytest
from pydantic import ValidationError

from app.schemas import KnowledgeResult, ProductReviews, Statistics, ToolError
from app.tools.analysis import (
    analizar_sentimiento,
    calcular_estadisticas,
    label_for,
    score_text,
    validar_resenas,
)
from app.tools.catalog import buscar_ficha_producto, buscar_resenas, listar_productos
from app.tools.knowledge import build_knowledge_tool
from fakes import FakeKnowledge

# --- Entradas inválidas: se rechazan antes de ejecutar la herramienta ---


@pytest.mark.parametrize("producto", ["a", "x" * 81])
async def test_product_tools_reject_invalid_names(producto):
    with pytest.raises(ValidationError):
        await buscar_resenas.ainvoke({"producto": producto})


async def test_sentiment_rejects_an_empty_list():
    with pytest.raises(ValidationError):
        await analizar_sentimiento.ainvoke({"textos": []})


async def test_statistics_reject_non_numeric_values():
    with pytest.raises(ValidationError):
        await calcular_estadisticas.ainvoke({"valores": ["muchos"]})


async def test_knowledge_tool_rejects_a_too_short_query():
    tool = build_knowledge_tool(FakeKnowledge())
    with pytest.raises(ValidationError):
        await tool.ainvoke({"consulta": "ab"})


async def test_knowledge_tool_rejects_too_many_results():
    tool = build_knowledge_tool(FakeKnowledge())
    with pytest.raises(ValidationError):
        await tool.ainvoke({"consulta": "garantía", "max_resultados": 50})


# --- Salidas: tienen la forma declarada ---


async def test_reviews_output_matches_its_schema():
    result = await buscar_resenas.ainvoke({"producto": "aurora"})
    reviews = ProductReviews.model_validate(result)
    assert reviews.producto == "Auriculares Aurora X"
    assert reviews.cantidad == len(reviews.resenas) == 6


async def test_unknown_product_returns_a_structured_error():
    result = await buscar_ficha_producto.ainvoke({"producto": "Mouse Zafiro"})
    error = ToolError.model_validate(result)
    assert "Mouse Zafiro" in error.error
    assert "listar_productos" in error.sugerencia


async def test_product_listing_has_every_product():
    result = await listar_productos.ainvoke({})
    assert len(result["productos"]) == 3


async def test_statistics_output_matches_its_schema():
    result = await calcular_estadisticas.ainvoke({"valores": [5, 4, 3, 4]})
    stats = Statistics.model_validate(result)
    assert (stats.promedio, stats.mediana, stats.minimo, stats.maximo) == (4.0, 4, 3, 5)


async def test_knowledge_tool_returns_passages_with_their_source():
    knowledge = FakeKnowledge()
    tool = build_knowledge_tool(knowledge)
    result = KnowledgeResult.model_validate(
        await tool.ainvoke({"consulta": "desconexiones del auricular"})
    )
    assert result.pasajes[0].fuente == "01_soporte_conexion_bluetooth.md"
    assert knowledge.queries == ["desconexiones del auricular"]


async def test_knowledge_tool_reports_when_nothing_is_found():
    tool = build_knowledge_tool(FakeKnowledge(passages=[]))
    result = await tool.ainvoke({"consulta": "algo que no existe"})
    assert "no se encontraron" in ToolError.model_validate(result).error


def test_validar_resenas_reports_each_problem():
    result = validar_resenas.invoke(
        {
            "resenas": [
                {"id": "A-1", "puntaje": 9, "texto": "Muy bueno"},
                {"id": "A-2", "puntaje": 3},
                {"id": "A-3", "puntaje": 4, "texto": "Ok bien"},
            ]
        }
    )
    assert (result["validas"], result["invalidas"]) == (1, 2)


# --- Cálculo de sentimiento ---


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Excelente sonido, muy recomiendo", "positivo"),
        ("Horrible, llegó defectuoso y pésima atención", "negativo"),
        ("Es un parlante", "neutro"),
    ],
)
def test_sentiment_labels(text, expected):
    assert label_for(score_text(text)) == expected


def test_a_negation_flips_the_word_it_precedes():
    assert score_text("es perfecto") > 0
    assert score_text("no es perfecto") < 0
    assert score_text("sin problemas") > 0


async def test_sentiment_output_aggregates_percentages():
    result = await analizar_sentimiento.ainvoke(
        {"textos": ["Excelente producto", "Horrible, muy malo", "Es un parlante", "Perfecto"]}
    )
    assert (result["porcentaje_positivo"], result["porcentaje_negativo"]) == (50, 25)

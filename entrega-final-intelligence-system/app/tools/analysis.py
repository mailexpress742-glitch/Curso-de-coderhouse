"""Herramientas del analista: validan datos y hacen cálculos deterministas.

Son funciones sincrónicas y rápidas (cálculo puro, sin entrada y salida): LangGraph las corre
en un hilo, así que no bloquean el event loop.
"""

import statistics
from typing import Any

from langchain_core.tools import tool
from pydantic import ValidationError

from app.catalog import normalize
from app.schemas import (
    NumberBatch,
    Resena,
    ReviewValidation,
    SentimentDetail,
    SentimentResult,
    Statistics,
    TextBatch,
)

POSITIVE_WORDS = {
    "excelente", "excelentes", "bueno", "buena", "buenos", "buenas", "mejor", "mejores",
    "fantastica", "fantastico", "increible", "maravilla", "perfecto", "perfecta", "impecable",
    "hermosa", "hermoso", "lindo", "linda", "comodo", "comodos", "estable", "potente",
    "recomiendo", "vale", "pena", "facil", "simple", "solida", "solido", "silencioso", "rinde",
    "bonitos", "bonito", "dura", "resiste", "correcto", "cumple",
}  # fmt: skip
NEGATIVE_WORDS = {
    "malo", "mala", "malos", "malas", "horrible", "pesima", "pesimo", "decepciono", "defectuoso",
    "distorsiona", "traba", "fragil", "rayo", "caro", "pesado", "ensucian", "tarda",
    "desconectan", "tardo", "peor", "problema", "problemas",
}  # fmt: skip
POSITIVE = {normalize(word) for word in POSITIVE_WORDS}
NEGATIVE = {normalize(word) for word in NEGATIVE_WORDS}
NEGATIONS = {"no", "nunca", "jamas", "sin", "ni"}


def score_text(text: str) -> float:
    """Sentimiento de un texto entre -1 (muy negativo) y 1 (muy positivo), con un léxico simple.

    Una negación ("no", "nunca", "sin") invierte el signo de una de las dos palabras que siguen.
    """
    words = normalize(text).replace(",", " ").replace(".", " ").split()
    positive = negative = 0
    for index, word in enumerate(words):
        if word in POSITIVE:
            polarity = 1
        elif word in NEGATIVE:
            polarity = -1
        else:
            continue
        if any(previous in NEGATIONS for previous in words[max(0, index - 2) : index]):
            polarity = -polarity
        if polarity > 0:
            positive += 1
        else:
            negative += 1
    total = positive + negative
    return 0.0 if total == 0 else round((positive - negative) / total, 2)


def label_for(score: float) -> str:
    if score > 0.2:
        return "positivo"
    if score < -0.2:
        return "negativo"
    return "neutro"


@tool
def validar_resenas(resenas: list[dict[str, Any]]) -> dict[str, Any]:
    """Valida que una lista de reseñas tenga el formato correcto antes de analizarla.

    Usala primero, con las reseñas que trajo el investigador. Cada reseña debe tener "id",
    "puntaje" (entero de 1 a 5) y "texto". Devuelve {"validas": N, "invalidas": M,
    "errores": [...]} para que sepas si podés confiar en los datos.
    """
    errors = []
    valid = 0
    for index, item in enumerate(resenas):
        try:
            Resena.model_validate(item)
            valid += 1
        except ValidationError as exc:
            first = exc.errors()[0]
            errors.append(f"reseña {index}: {first['loc']} {first['msg']}")
    return ReviewValidation(validas=valid, invalidas=len(errors), errores=errors).model_dump()


@tool(args_schema=TextBatch)
def analizar_sentimiento(textos: list[str]) -> dict[str, Any]:
    """Mide el sentimiento (positivo, negativo o neutro) de una lista de textos en español.

    Usala con los textos de las reseñas de UN producto a la vez. Devuelve el puntaje de
    sentimiento promedio entre -1 y 1, el porcentaje de textos positivos, negativos y
    neutros, y el detalle por texto. Es un cálculo con un léxico fijo: el mismo texto siempre
    da el mismo resultado.
    """
    scores = [score_text(text) for text in textos]
    labels = [label_for(score) for score in scores]
    return SentimentResult(
        sentimiento_promedio=round(statistics.mean(scores), 2),
        porcentaje_positivo=round(100 * labels.count("positivo") / len(labels)),
        porcentaje_negativo=round(100 * labels.count("negativo") / len(labels)),
        porcentaje_neutro=round(100 * labels.count("neutro") / len(labels)),
        detalle=[
            SentimentDetail(puntaje=s, etiqueta=e) for s, e in zip(scores, labels, strict=True)
        ],
    ).model_dump()


@tool(args_schema=NumberBatch)
def calcular_estadisticas(valores: list[float]) -> dict[str, Any]:
    """Calcula estadísticas básicas de una lista de números.

    Usala, por ejemplo, con los puntajes de 1 a 5 de las reseñas de un producto. Devuelve
    cantidad, promedio, mediana, mínimo, máximo y desvío estándar.
    """
    return Statistics(
        cantidad=len(valores),
        promedio=round(statistics.mean(valores), 2),
        mediana=statistics.median(valores),
        minimo=min(valores),
        maximo=max(valores),
        desvio=round(statistics.pstdev(valores), 2),
    ).model_dump()


ANALYSIS_TOOLS = [validar_resenas, analizar_sentimiento, calcular_estadisticas]

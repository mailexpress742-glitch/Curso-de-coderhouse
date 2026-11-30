"""Herramientas del investigador: consultan el catálogo de productos y las reseñas.

Cada herramienta valida su entrada con un modelo de Pydantic (`args_schema`) y su salida con
otro: si el modelo de lenguaje manda argumentos inválidos, la validación falla antes de ejecutar
y el error vuelve al agente; y lo que devuelve la herramienta siempre tiene la forma declarada.
"""

import asyncio
from typing import Any

from langchain_core.tools import tool

from app.catalog import find_product, load_products
from app.schemas import (
    ProductList,
    ProductQuery,
    ProductReviews,
    ProductSheet,
    ProductSummary,
    Resena,
    ToolError,
)

LATENCY_S = 0.05  # simula la latencia de una consulta real a una base de datos


def not_found(producto: str) -> dict[str, Any]:
    return ToolError(
        error=f"no existe el producto '{producto}'", sugerencia="Probá con listar_productos."
    ).model_dump()


@tool
async def listar_productos() -> dict[str, Any]:
    """Lista los productos que existen en el catálogo, con su categoría y precio en pesos.

    Usala cuando no estés seguro del nombre exacto de un producto o cuando una búsqueda
    devuelva un error. Devuelve {"productos": [{"producto", "categoria", "precio_ars"}]}.
    """
    await asyncio.sleep(LATENCY_S)
    products = [
        ProductSummary(producto=p["producto"], categoria=p["categoria"], precio_ars=p["precio_ars"])
        for p in load_products()
    ]
    return ProductList(productos=products).model_dump()


@tool(args_schema=ProductQuery)
async def buscar_ficha_producto(producto: str) -> dict[str, Any]:
    """Devuelve la ficha técnica y el precio de un producto a partir de su nombre.

    Usala para conocer las características de un producto (batería, conectividad, peso) y su
    precio en pesos argentinos. Acepta nombres parciales como "aurora". Devuelve
    {"producto", "categoria", "precio_ars", "ficha"} o {"error", "sugerencia"} si no existe.
    """
    await asyncio.sleep(LATENCY_S)
    found = find_product(producto)
    if found is None:
        return not_found(producto)
    return ProductSheet(
        producto=found["producto"],
        categoria=found["categoria"],
        precio_ars=found["precio_ars"],
        ficha=found["ficha"],
    ).model_dump()


@tool(args_schema=ProductQuery)
async def buscar_resenas(producto: str) -> dict[str, Any]:
    """Devuelve todas las reseñas de clientes de un producto, cada una con su puntaje de 1 a 5.

    Usala cuando haya que conocer la opinión de los clientes sobre un producto. Acepta nombres
    parciales como "brisa". Devuelve {"producto", "cantidad", "resenas": [{"id", "puntaje",
    "texto"}]} o {"error", "sugerencia"} si el producto no existe.
    """
    await asyncio.sleep(LATENCY_S)
    found = find_product(producto)
    if found is None:
        return not_found(producto)
    reviews = [Resena.model_validate(item) for item in found["resenas"]]
    return ProductReviews(
        producto=found["producto"], cantidad=len(reviews), resenas=reviews
    ).model_dump()


CATALOG_TOOLS = [listar_productos, buscar_ficha_producto, buscar_resenas]

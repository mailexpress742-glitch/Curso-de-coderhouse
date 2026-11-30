"""Contratos de datos del sistema: lo que entra y sale de la API y de las herramientas.

Todo se valida con Pydantic. Los modelos de herramientas cumplen dos funciones: sus campos son
el esquema que ve el modelo de lenguaje al llamar a la herramienta, y validan lo que devuelve.
"""

from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field

# ---------------------------------------------------------------------------
# Herramientas: entradas
# ---------------------------------------------------------------------------

ProductName = Annotated[str, Field(min_length=2, max_length=80)]


class ProductQuery(BaseModel):
    producto: ProductName = Field(description='Nombre del producto, completo o parcial ("aurora").')


class KnowledgeQuery(BaseModel):
    consulta: str = Field(
        min_length=3,
        max_length=300,
        description="Pregunta o tema a buscar en la base de conocimiento interna.",
    )
    max_resultados: int = Field(default=4, ge=1, le=8, description="Pasajes a devolver.")


class Resena(BaseModel):
    """Una reseña de cliente. También valida los datos antes de analizarlos."""

    id: str = Field(min_length=1)
    puntaje: int = Field(ge=1, le=5)
    texto: str = Field(min_length=3)


class ReviewBatch(BaseModel):
    resenas: list[Resena] = Field(min_length=1, max_length=200)


class TextBatch(BaseModel):
    textos: list[str] = Field(min_length=1, max_length=200, description="Textos en español.")


class NumberBatch(BaseModel):
    valores: list[float] = Field(min_length=1, max_length=1000)


# ---------------------------------------------------------------------------
# Herramientas: salidas
# ---------------------------------------------------------------------------


class ToolError(BaseModel):
    """Un error que la herramienta devuelve como dato, para que el agente lo vea y reaccione."""

    error: str
    sugerencia: str | None = None


class ProductSummary(BaseModel):
    producto: str
    categoria: str
    precio_ars: int = Field(gt=0)


class ProductList(BaseModel):
    productos: list[ProductSummary]


class ProductSheet(BaseModel):
    producto: str
    categoria: str
    precio_ars: int = Field(gt=0)
    ficha: dict[str, Any]


class ProductReviews(BaseModel):
    producto: str
    cantidad: int = Field(ge=0)
    resenas: list[Resena]


class ReviewValidation(BaseModel):
    validas: int = Field(ge=0)
    invalidas: int = Field(ge=0)
    errores: list[str]


class SentimentDetail(BaseModel):
    puntaje: float = Field(ge=-1, le=1)
    etiqueta: Literal["positivo", "negativo", "neutro"]


class SentimentResult(BaseModel):
    sentimiento_promedio: float = Field(ge=-1, le=1)
    porcentaje_positivo: int = Field(ge=0, le=100)
    porcentaje_negativo: int = Field(ge=0, le=100)
    porcentaje_neutro: int = Field(ge=0, le=100)
    detalle: list[SentimentDetail]


class Statistics(BaseModel):
    cantidad: int = Field(ge=1)
    promedio: float
    mediana: float
    minimo: float
    maximo: float
    desvio: float = Field(ge=0)


class Passage(BaseModel):
    """Un fragmento de la base de conocimiento, con la información para citarlo."""

    fuente: str = Field(description="Archivo del que sale el fragmento.")
    seccion: int = Field(ge=1)
    categoria: str
    etiquetas: list[str] = Field(default_factory=list)
    texto: str


class KnowledgeResult(BaseModel):
    consulta: str
    pasajes: list[Passage]


# ---------------------------------------------------------------------------
# API: entradas y salidas
# ---------------------------------------------------------------------------


class TaskCreate(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {
                    "pregunta": (
                        "Los clientes se quejan de la conexión de los Auriculares Aurora X. "
                        "Revisá las reseñas, consultá el procedimiento de soporte y proponé "
                        "un plan de acción."
                    )
                }
            ]
        }
    )

    pregunta: str = Field(min_length=5, max_length=2000, description="La tarea o consulta.")
    conversation_id: str | None = Field(
        default=None,
        min_length=8,
        max_length=64,
        pattern=r"^[A-Za-z0-9_-]+$",
        description="Para continuar una conversación: el agente recibe las respuestas previas.",
    )


class TaskAccepted(BaseModel):
    job_id: str
    conversation_id: str
    status: str


class Approval(BaseModel):
    aprobado: bool
    comentario: str = Field(default="", max_length=500)


class KnowledgeSearchRequest(BaseModel):
    consulta: str = Field(min_length=3, max_length=300)
    max_resultados: int = Field(default=4, ge=1, le=8)


class HealthStatus(BaseModel):
    status: Literal["ok", "degradado"]
    redis: bool
    base_de_conocimiento: bool
    fragmentos_indexados: int = Field(ge=0)

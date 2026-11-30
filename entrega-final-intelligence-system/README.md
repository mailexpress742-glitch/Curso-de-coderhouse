# The Intelligence System

Entrega final de AI Engineering (Coderhouse).

Sistema de IA que integra **RAG**, **agentes con supervisor**, una **API profesional** y **trazabilidad completa**. Recibe una tarea compleja, la reparte entre agentes especializados que consultan una base de conocimiento, el catálogo de productos y herramientas de cálculo, y devuelve un informe con las fuentes citadas. Si la tarea incluye una acción con efectos secundarios (enviar un email), una persona la aprueba antes de que se ejecute.

El caso de uso es soporte e inteligencia de producto de una tienda de electrónica (datos de ejemplo, ficticios):

```
POST /tasks
"Los clientes se quejan de la conexión de los Auriculares Aurora X. Revisá qué dicen las
 reseñas, consultá el procedimiento de soporte para desconexiones y el criterio de
 escalamiento a calidad, y proponé un plan de acción."

supervisor -> investigador   reseñas y ficha del producto           (catálogo)
supervisor -> conocimiento   procedimiento de soporte y escalamiento (RAG sobre Pinecone)
supervisor -> analista       puntaje y sentimiento de las reseñas    (cálculo)
supervisor -> sintetizador   plan de acción con las fuentes citadas
supervisor -> FINISH
```

## Levantarlo con una sola instrucción

Hace falta Docker. Copiar `.env.example` como `.env` y completar las keys: la del proveedor del modelo (`LLM_PROVIDER` elige `openai` o `anthropic`) y `PINECONE_API_KEY` (el plan gratuito alcanza).

```bash
docker compose up --build        # o: ./run.sh
```

Levanta Redis Stack, Phoenix y la API. Al arrancar, la API crea el índice de Pinecone si no existe y sube los documentos de `knowledge/` (solo los que no estaban). La primera vez descarga el modelo de embeddings (unos 640 MB, queda en un volumen) y tarda unos minutos.

| Servicio | URL |
|---|---|
| API y documentación interactiva | http://localhost:8000/docs |
| Trazas (Arize Phoenix) | http://localhost:6006 |

```bash
curl -X POST localhost:8000/tasks -H "content-type: application/json" \
     -d '{"pregunta": "¿Qué opciones tiene un cliente que recibió un producto defectuoso?"}'
curl localhost:8000/tasks/<job_id>
```

Pruebas, sin gastar tokens y con las del sistema completo:

```bash
pip install -r requirements-dev.txt
pytest                              # 85 tests, sin Docker ni API keys
python scripts/system_tests.py      # 8 pruebas de punta a punta (usan el modelo de verdad)
```

## Diagrama del grafo de agentes

Generado con `graph.get_graph().draw_mermaid()` (`python scripts/export_graph.py`). Las líneas punteadas son aristas condicionales: las decide el supervisor.

```mermaid
graph TD;
	__start__([<p>__start__</p>]):::first
	supervisor(supervisor)
	investigador(investigador)
	conocimiento(conocimiento)
	analista(analista)
	sintetizador(sintetizador)
	proponer_accion(proponer_accion)
	aprobacion_humana(aprobacion_humana)
	ejecutar_accion(ejecutar_accion)
	__end__([<p>__end__</p>]):::last
	__start__ --> supervisor;
	analista --> supervisor;
	aprobacion_humana -.-> ejecutar_accion;
	aprobacion_humana -.-> supervisor;
	conocimiento --> supervisor;
	ejecutar_accion --> supervisor;
	investigador --> supervisor;
	proponer_accion --> aprobacion_humana;
	sintetizador --> supervisor;
	supervisor -. &nbsp;FINISH&nbsp; .-> __end__;
	supervisor -.-> analista;
	supervisor -.-> conocimiento;
	supervisor -.-> investigador;
	supervisor -. &nbsp;ejecutor&nbsp; .-> proponer_accion;
	supervisor -.-> sintetizador;
	classDef default fill:#f2f0ff,line-height:1.2
	classDef first fill-opacity:0
	classDef last fill:#bfb6fc
```

| Nodo | Qué hace | Herramientas |
|---|---|---|
| `supervisor` | Decide quién interviene, valida cada resultado con una rúbrica y cierra | |
| `investigador` | Consulta el catálogo y las reseñas | `listar_productos`, `buscar_ficha_producto`, `buscar_resenas` |
| `conocimiento` | Responde con la base de conocimiento (RAG) | `buscar_en_base_de_conocimiento` |
| `analista` | Valida datos y calcula | `validar_resenas`, `analizar_sentimiento`, `calcular_estadisticas` |
| `sintetizador` | Redacta el informe, citando de dónde sale cada dato | |
| `proponer_accion` → `aprobacion_humana` → `ejecutar_accion` | Acción crítica con pausa humana | |

## Arquitectura

```mermaid
flowchart LR
    C[Cliente] -- "POST /tasks" --> A[FastAPI]
    A -- "crea el job" --> R[(Redis Stack)]
    A -- "encola" --> W[Workers asíncronos]
    W -- "ejecuta" --> G[Grafo de agentes<br/>LangGraph]
    G -- "checkpoints y estado" --> R
    G -- "RAG híbrido" --> K[BM25 + Pinecone]
    G -- "LLM" --> L[OpenAI / Anthropic]
    G -- "trazas" --> P[Phoenix]
```

```
app/
  main.py, services.py       la API (create_app) y sus servicios
  api/                       endpoints, autenticación
  graph.py, state.py         el grafo y su estado compartido
  agents/                    supervisor y agentes especialistas
  tools/                     herramientas, con entrada y salida validadas (Pydantic)
  rag/                       documentos, chunking, índice de Pinecone, recuperador híbrido
  hitl.py                    aprobación humana
  jobs.py, worker.py         estado de los jobs en Redis y workers
  observability.py           Phoenix / OpenInference
  schemas.py, config.py      contratos de datos y configuración
knowledge/                   documentos de la base de conocimiento
scripts/                     pruebas del sistema, capturas, diagrama
tests/                       85 tests
docs/                        diagrama del grafo y reporte de las pruebas del sistema
screenshots/                 capturas de Phoenix
```

## Cómo cumple cada punto de la entrega

**1. Integración de código.** Reúne el cliente de modelos con proveedor intercambiable (módulo 1), la configuración y validación con Pydantic (módulo 2), el RAG con chunking y recuperación híbrida (módulos 3 y 4), el supervisor y los agentes (módulos 5 y 6) y la API con Redis, aprobación humana y observabilidad (módulo 7), en un solo proyecto.

**2. Todo asíncrono.** Los endpoints, el worker, las llamadas al modelo (`ainvoke`), Redis (`redis.asyncio`) y las herramientas del catálogo son `async`. Pinecone y el modelo de embeddings tienen SDK sincrónico: se usan siempre dentro de un hilo (`asyncio.to_thread`, y `ThreadedPineconeRetriever` en las búsquedas), así que nunca bloquean el event loop. No hay `requests` en ninguna parte. Hay un test que verifica que la API sigue respondiendo mientras un job corre.

**3. Persistencia con checkpointer.** El grafo usa `AsyncRedisSaver`: el estado de cada job se guarda en Redis en cada paso. Los jobs, las conversaciones y los emails enviados también viven en Redis. Hay tests de que, después de reiniciar la API, un job pausado en `WAITING_APPROVAL` se puede aprobar y la conversación se puede continuar.

**4. Validación con Pydantic.**

- *API:* todas las entradas y salidas tienen modelo (`TaskCreate`, `TaskAccepted`, `Job`, `Approval`, `HealthStatus`...). Un cuerpo inválido da `422`.
- *Herramientas:* cada una recibe sus argumentos con un modelo (`args_schema`, con límites de largo y rangos), así que si el modelo de lenguaje manda argumentos inválidos, la validación falla antes de ejecutar y el error vuelve al agente. Cada una devuelve un modelo (`ProductReviews`, `Statistics`, `KnowledgeResult`...). Los errores también son un modelo (`ToolError`).
- *Agentes:* el supervisor devuelve una decisión estructurada (`SupervisorDecision`), validada.
- *Configuración:* `Settings` valida el entorno al arrancar.

**5. Observabilidad.** Ver la sección de Phoenix: 12 trazas de las pruebas del sistema, con los spans de cada agente, herramienta, búsqueda RAG y llamada al modelo.

**6. README con diagrama del grafo.** Arriba.

**7. Despliegue local con una instrucción.** `docker compose up --build` o `./run.sh`.

## RAG: base de conocimiento

Seis documentos de soporte en `knowledge/` (procedimientos de conexión Bluetooth, garantías y devoluciones, escalamiento a calidad, respuesta a reseñas negativas y guías de dos productos), cada uno con categoría y etiquetas.

1. **Ingesta.** Se limpian y se dividen con `RecursiveCharacterTextSplitter`, midiendo en tokens (500 con 50 de overlap). Cada fragmento lleva en la metadata la fuente, la sección, la categoría, las etiquetas y el texto original, y un ID derivado del contenido. Se suben a un namespace de Pinecone con embeddings locales (`jina-embeddings-v2-base-es`, 768 dimensiones) u OpenAI. Sincronizar es idempotente: solo sube lo nuevo y borra lo que cambió o desapareció.
2. **Recuperación híbrida.** `EnsembleRetriever` con `BM25Retriever` (términos exactos, nombres propios, códigos) y la búsqueda vectorial de Pinecone (paráfrasis), combinados con Reciprocal Rank Fusion ponderado.
3. **Citas.** Cada pasaje recuperado trae el archivo del que sale. El agente de conocimiento y el sintetizador los citan, y el prompt les prohíbe inventar políticas que no encuentran.

La búsqueda también se puede usar directo, sin agentes: `POST /knowledge/search`.

## API

| Endpoint | Qué hace |
|---|---|
| `POST /tasks` | Valida y encola la tarea. Responde `202` con un `job_id` sin esperar al agente |
| `GET /tasks/{id}` | Estado (`PENDING`, `RUNNING`, `WAITING_APPROVAL`, `DONE`, `FAILED`) y flujo completo del grafo |
| `GET /tasks` | Tareas recientes |
| `POST /tasks/{id}/approve` | Aprueba o rechaza una acción crítica en pausa |
| `GET /conversations/{id}` | Los turnos de una conversación |
| `POST /knowledge/search` | Búsqueda híbrida directa |
| `GET /outbox` | Emails enviados (las acciones aprobadas) |
| `GET /health` | Estado de Redis y de la base de conocimiento |

- **Conversaciones.** `POST /tasks` acepta un `conversation_id` opcional: la tarea nueva recibe las preguntas y respuestas anteriores como contexto.
- **Autenticación.** Si se define `API_KEY`, todos los endpoints salvo `/health` exigen el header `X-API-Key`.
- **Errores.** Si el agente falla en segundo plano, el worker captura la excepción y deja el job en `FAILED` con el motivo (también ante un timeout o al superar el límite de pasos), para que el cliente no espere para siempre.
- Cada respuesta lleva un `X-Request-ID`. La documentación OpenAPI está en `/docs`.

## Human-in-the-loop

Una acción con efectos secundarios (`enviar_informe_por_email`) nunca se ejecuta sola. El supervisor puede elegirla solo si el usuario la pidió y después de que el informe esté redactado. Entonces `proponer_accion` arma el email exacto, `aprobacion_humana` pausa el grafo con `interrupt` y el job queda en `WAITING_APPROVAL`, con la acción en `accion_pendiente`. Una persona llama a `POST /tasks/{id}/approve` y el grafo se reanuda: si aprueba se envía, si rechaza no se ejecuta nada. El cambio de estado es atómico, así que dos aprobaciones simultáneas reanudan el job una sola vez.

## Observabilidad: Arize Phoenix

Cada ejecución genera una traza con un span por nodo del grafo, por herramienta, por búsqueda del RAG (tipo `RETRIEVER`, con los documentos recuperados y su metadata) y por llamada al modelo, con sus tokens. Los jobs se agrupan en sesiones (`session_id` = `job_id`). Phoenix calcula el costo solo, a partir de los tokens y del modelo.

Resultado de las pruebas del sistema (10 jobs, 12 trazas porque las dos acciones aprobadas generan una traza para ejecutar y otra para reanudar):

| Métrica | Valor |
|---|---|
| Trazas | 12 |
| Tokens | 702.513 (633.090 de entrada, 69.423 de salida) |
| Costo total | US$ 3,92 (modelo `claude-opus-5-5`) |
| Latencia p50 / p95 | 50,5 s / 131,3 s |

Dónde se va el gasto, sumando los tokens de las llamadas al modelo por nodo:

| Nodo | Tokens | % |
|---|---|---|
| `supervisor` | 325.003 | 46,3 % |
| `analista` | 133.864 | 19,1 % |
| `sintetizador` | 129.925 | 18,5 % |
| `conocimiento` | 85.526 | 12,2 % |
| `investigador` | 26.395 | 3,8 % |
| `proponer_accion` | 1.800 | 0,3 % |

El supervisor concentra casi la mitad porque decide 4 o 5 veces por tarea y en cada una recibe todos los aportes acumulados, incluidos los datos crudos de las herramientas. Es el primer lugar donde habría que optimizar (resumir los aportes en lugar de pasarlos enteros, o usar un modelo más chico para decidir). La tarea más cara es el caso completo, con US$ 1,32 y 252.100 tokens.

![Métricas: costo, tokens y latencia](screenshots/02_metricas_costo_latencia.png)
![Trazas con latencia, tokens y costo](screenshots/04_trazas_costo_tokens_latencia.png)
![Percentiles de latencia](screenshots/03_latencia_percentiles_p95.png)
![Traza del caso completo: agentes, herramientas y búsqueda RAG](screenshots/05_traza_flujo_completo.png)
![Documentos que recuperó el RAG](screenshots/07_rag_documentos_recuperados.png)

| Captura | Qué muestra |
|---|---|
| [`01_proyectos.png`](screenshots/01_proyectos.png) | El proyecto en Phoenix |
| [`02_metricas_costo_latencia.png`](screenshots/02_metricas_costo_latencia.png) | Costo, tokens y latencia |
| [`03_latencia_percentiles_p95.png`](screenshots/03_latencia_percentiles_p95.png) | Percentiles de latencia, con el p95 |
| [`04_trazas_costo_tokens_latencia.png`](screenshots/04_trazas_costo_tokens_latencia.png) | Cada traza con su latencia, tokens y costo |
| [`05_traza_flujo_completo.png`](screenshots/05_traza_flujo_completo.png) | El árbol de la ejecución del caso completo |
| [`06_rag_spans_retriever.png`](screenshots/06_rag_spans_retriever.png) | Todas las búsquedas RAG |
| [`07_rag_documentos_recuperados.png`](screenshots/07_rag_documentos_recuperados.png) | Una búsqueda: consulta y fragmentos recuperados |
| [`08_sesiones_por_job.png`](screenshots/08_sesiones_por_job.png) | Una sesión por job |

## Pruebas del sistema

`python scripts/system_tests.py` manda 8 tareas reales a la API en marcha, en paralelo, y verifica lo que tiene que cumplir cada una. El reporte completo, con los IDs de los jobs, está en [`docs/reporte_pruebas.json`](docs/reporte_pruebas.json).

| Prueba | Qué verifica | Resultado |
|---|---|---|
| `rag_solo` | Responde con la base de conocimiento: el plazo de 48 horas, citando `02_garantia_y_devoluciones.md`, sin consultar el catálogo | OK |
| `catalogo_y_calculo` | Reseñas del catálogo y promedio correcto (4,33) | OK |
| `flujo_completo` | Los cuatro agentes especialistas, el plan cita el firmware y los documentos, el supervisor cierra con `FINISH` | OK |
| `hitl_aprobado` | La tarea se pausa, el email no sale, se aprueba, el email sale una vez | OK |
| `hitl_rechazado` | La tarea se pausa, se rechaza, el email no sale | OK |
| `conversacion` | La segunda pregunta ("¿y quién paga el envío?") solo se entiende con la primera | OK |
| `sin_informacion` | Ante una pregunta fuera de la base (vacaciones del personal) admite que no está y no inventa cifras | OK |
| `producto_inexistente` | Un error de herramienta se maneja: avisa que el producto no existe y responde con lo que sí hay | OK |

Las 8 pasaron. `sin_informacion` pasó en una ejecución aparte (`--only sin_informacion`): en la corrida completa la respuesta era correcta, pero la verificación buscaba una frase demasiado puntual y se amplió.

## Decisiones y límites

- **Pinecone para el RAG.** Es la base vectorial que se usó en el curso. Hace falta una cuenta y una key (gratuita). El índice y el namespace salen de variables de entorno.
- **La cola es un `asyncio.Queue` dentro de la API.** Funciona con una instancia. Para escalar hay que pasar a Arq o Celery con Redis, y el estado de los jobs ya está en Redis, así que no cambia el grafo.
- **Los datos son de ejemplo.** El catálogo, las reseñas y los documentos de `knowledge/` son ficticios.
- **El análisis de sentimiento usa un léxico fijo.** Es determinista, lo que permite verificar los cálculos, pero es menos preciso que un modelo.
- **Phoenix corre sin autenticación** en el `docker-compose.yml` (`PHOENIX_ENABLE_AUTH=false`) para facilitar la prueba local. En producción hay que activarla.
- **El envío del email está simulado:** se guarda en Redis (`GET /outbox`).
- **Costo.** Con `claude-opus-5-5` cada tarea completa cuesta entre US$ 0,2 y US$ 1,3. Se puede bajar con un modelo más chico (`ANTHROPIC_MODEL`).

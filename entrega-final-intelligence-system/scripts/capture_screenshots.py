"""Saca las capturas del dashboard de Phoenix y las guarda en screenshots/.

python scripts/capture_screenshots.py
python scripts/capture_screenshots.py --project intelligence-system

Usa Playwright con el Edge o el Chrome que ya tenga instalado la máquina (no descarga un
navegador). Hay que correr antes las pruebas del sistema, para que haya trazas que mostrar.
"""

import argparse
import asyncio
import json
import re
import sys
import urllib.request
from pathlib import Path
from typing import Any

from playwright.async_api import Page, async_playwright

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "screenshots"
REPORT = ROOT / "docs" / "reporte_pruebas.json"
HIDDEN_COLUMNS = [
    "input",
    "output",
    "error",
    "user",
    "annotations",
    "trace annotations",
    "start time",
]
SHOWN_COLUMNS = ["latency", "total tokens", "total cost"]


def graphql(base: str, query: str) -> dict[str, Any]:
    body = json.dumps({"query": query}).encode()
    request = urllib.request.Request(f"{base}/graphql", body, {"content-type": "application/json"})
    with urllib.request.urlopen(request) as response:
        return json.load(response)["data"]


def project_id(base: str, name: str) -> str:
    for edge in graphql(base, "{ projects(first:50){edges{node{id name}}} }")["projects"]["edges"]:
        if edge["node"]["name"] == name:
            return edge["node"]["id"]
    raise SystemExit(f"no existe el proyecto '{name}' en Phoenix")


def trace_of_job(base: str, project: str, job_id: str) -> str | None:
    """El trace_id de la ejecución de un job (el span `job.*` lleva el job_id como atributo)."""
    query = (
        f'{{ node(id:"{project}"){{ ... on Project {{ '
        'spans(first:200, filterCondition:"parent_id is None") '
        "{ edges{node{ attributes context{traceId} }} } } } }"
    )
    for edge in graphql(base, query)["node"]["spans"]["edges"]:
        if job_id in edge["node"]["attributes"]:
            return edge["node"]["context"]["traceId"]
    return None


async def settle(page: Page, ms: int = 4000) -> None:
    await page.wait_for_load_state("networkidle")
    await page.wait_for_timeout(ms)
    # Oculta el aviso de "Update available" de Phoenix para que no ensucie las capturas.
    await page.evaluate(
        """() => document.querySelectorAll("div").forEach((el) => {
            if (el.textContent.startsWith("Update available") && el.children.length < 6) {
                el.style.display = "none";
            }
        })"""
    )


async def set_columns(page: Page) -> None:
    """Deja visibles solo las columnas que interesan: latencia, tokens y costo por traza."""
    await page.get_by_role("button", name="Columns").click()
    await page.wait_for_timeout(500)
    wanted = {label: False for label in HIDDEN_COLUMNS} | {label: True for label in SHOWN_COLUMNS}
    for label, visible in wanted.items():
        row = page.locator("label").filter(has_text=re.compile(rf"^\s*{re.escape(label)}\s*$"))
        checkbox = row.locator("input[type=checkbox]").first
        if await checkbox.is_checked() != visible:
            await row.first.click()
    await page.keyboard.press("Escape")
    await page.wait_for_timeout(800)


async def hover_latency_chart(page: Page) -> None:
    """Pasa el mouse sobre el gráfico de percentiles hasta que aparezca el tooltip con P95."""
    chart = page.get_by_text("Trace latency").first.locator("xpath=ancestor::div[3]")
    box = await chart.bounding_box()
    if box is None:
        return
    before = await page.get_by_text("P95").count()
    for step in range(0, 60):
        x = box["x"] + box["width"] * (0.55 + step * 0.0075)
        for y_ratio in (0.35, 0.45, 0.55):
            await page.mouse.move(x, box["y"] + box["height"] * y_ratio)
            await page.wait_for_timeout(60)
            if await page.get_by_text("P95").count() > before:
                return


async def filter_spans(page: Page, condition: str) -> None:
    # El filtro es un editor de código (CodeMirror): se hace clic y se escribe.
    await page.locator(".cm-content").first.click()
    await page.keyboard.press("Control+a")
    await page.keyboard.type(condition)
    await page.keyboard.press("Enter")
    await settle(page, 3000)


def job_of(scenario: str) -> str | None:
    if not REPORT.exists():
        return None
    for entry in json.loads(REPORT.read_text(encoding="utf-8")):
        if entry["name"] == scenario and entry["job_ids"]:
            return entry["job_ids"][0]
    return None


async def capture(base: str, project: str) -> None:
    OUT.mkdir(exist_ok=True)
    pid = project_id(base, project)

    async with async_playwright() as playwright:
        try:
            browser = await playwright.chromium.launch(channel="msedge", headless=True)
        except Exception:
            browser = await playwright.chromium.launch(channel="chrome", headless=True)
        page = await browser.new_page(viewport={"width": 1600, "height": 1000})

        await page.goto(f"{base}/projects?timeRangeKey=7d")
        await settle(page, 3000)
        await page.screenshot(path=OUT / "01_proyectos.png")

        await page.goto(f"{base}/projects/{pid}/metrics?timeRangeKey=7d")
        await settle(page, 5000)
        await page.set_viewport_size({"width": 1600, "height": 1500})
        await page.wait_for_timeout(1500)
        await page.screenshot(path=OUT / "02_metricas_costo_latencia.png")
        await page.set_viewport_size({"width": 1600, "height": 1000})

        await page.goto(f"{base}/projects/{pid}/traces?timeRangeKey=7d")
        await settle(page, 4000)
        await set_columns(page)
        await page.screenshot(path=OUT / "04_trazas_costo_tokens_latencia.png")

        await hover_latency_chart(page)
        await page.screenshot(path=OUT / "03_latencia_percentiles_p95.png")
        await page.mouse.move(5, 5)

        # La traza del caso completo (reseñas + RAG + análisis + síntesis), con el árbol entero.
        flow_job = job_of("flujo_completo")
        trace = trace_of_job(base, pid, flow_job) if flow_job else None
        if trace:
            await page.goto(f"{base}/projects/{pid}/traces?timeRangeKey=7d")
            await settle(page, 4000)
            await page.locator(f'a[href*="{trace}"]').first.click()
            await settle(page, 5000)
            await page.set_viewport_size({"width": 1600, "height": 2400})
            await page.wait_for_timeout(1500)
            await page.screenshot(path=OUT / "05_traza_flujo_completo.png")
            await page.set_viewport_size({"width": 1600, "height": 1000})

        # El RAG en las trazas: cada búsqueda híbrida es un span de tipo RETRIEVER.
        await page.goto(f"{base}/projects/{pid}/spans?timeRangeKey=7d")
        await settle(page, 3000)
        await filter_spans(page, "span_kind == 'RETRIEVER'")
        await page.screenshot(path=OUT / "06_rag_spans_retriever.png")
        await page.locator("tbody tr").first.click()
        await settle(page, 4000)
        await page.screenshot(path=OUT / "07_rag_documentos_recuperados.png")

        await page.goto(f"{base}/projects/{pid}/sessions?timeRangeKey=7d")
        await settle(page, 3000)
        await page.screenshot(path=OUT / "08_sesiones_por_job.png")

        await browser.close()
    print(f"Capturas guardadas en {OUT}:")
    for path in sorted(OUT.glob("*.png")):
        print(f"  {path.name}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Capturas del dashboard de Phoenix")
    parser.add_argument("--url", default="http://localhost:6006")
    parser.add_argument("--project", default="intelligence-system")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    asyncio.run(capture(args.url, args.project))

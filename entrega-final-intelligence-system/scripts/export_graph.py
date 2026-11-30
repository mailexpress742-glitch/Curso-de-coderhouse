"""Genera el diagrama Mermaid del grafo de agentes en docs/grafo.mmd (el que está en el README).

python scripts/export_graph.py

No llama a ningún modelo ni a Pinecone: arma el grafo con piezas de mentira, solo para dibujarlo.
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from langchain_core.language_models import FakeListChatModel  # noqa: E402

from app.graph import Models, build_graph  # noqa: E402
from app.hitl import MemoryOutbox  # noqa: E402


class _Placeholder(FakeListChatModel):
    def bind_tools(self, *args, **kwargs):  # type: ignore[no-untyped-def]
        return self

    def with_structured_output(self, *args, **kwargs):  # type: ignore[no-untyped-def]
        return self


class _NoKnowledge:
    indexed_chunks = 0

    async def search(self, query, max_results=None):  # type: ignore[no-untyped-def]
        return []


def main() -> None:
    graph = build_graph(
        Models.same(_Placeholder(responses=["x"])), _NoKnowledge(), MemoryOutbox(), None
    )
    mermaid = graph.get_graph().draw_mermaid()
    target = ROOT / "docs" / "grafo.mmd"
    target.parent.mkdir(exist_ok=True)
    target.write_text(mermaid, encoding="utf-8")
    print(mermaid)


if __name__ == "__main__":
    main()

from __future__ import annotations

from langchain_core.tools import BaseTool


class ToolRegistry:
    """Central registry for agent tools — agents discover capabilities here."""

    def __init__(self) -> None:
        self._tools: dict[str, BaseTool] = {}

    def register(self, tool: BaseTool) -> None:
        self._tools[tool.name] = tool

    def get(self, name: str) -> BaseTool | None:
        return self._tools.get(name)

    def all(self) -> list[BaseTool]:
        return list(self._tools.values())

    def names(self) -> list[str]:
        return list(self._tools.keys())

    def for_agent(self, tool_names: list[str]) -> list[BaseTool]:
        return [self._tools[n] for n in tool_names if n in self._tools]

    def describe(self) -> str:
        lines = []
        for name, tool in self._tools.items():
            lines.append(f"  - {name}: {tool.description}")
        return "\n".join(lines)

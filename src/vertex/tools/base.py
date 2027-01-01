"""Tool registration and execution."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Any, Callable


@dataclass
class Tool:
    name: str
    description: str
    parameters: dict[str, Any]
    handler: Callable[..., Any]
    dangerous: bool = False
    timeout_seconds: float = 15.0

    def schema(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


@dataclass
class ToolRegistry:
    tools: dict[str, Tool] = field(default_factory=dict)

    def register(self, tool: Tool) -> None:
        if not tool.name.replace("_", "").isalnum():
            raise ValueError(f"Invalid tool name: {tool.name}")
        self.tools[tool.name] = tool

    def add(
        self,
        name: str,
        description: str,
        parameters: dict[str, Any],
        handler: Callable[..., Any],
        dangerous: bool = False,
    ) -> None:
        self.register(Tool(name, description, parameters, handler, dangerous))

    def specs(self) -> list[dict[str, Any]]:
        return [tool.schema() for tool in self.tools.values()]

    def names(self) -> list[str]:
        return sorted(self.tools)

    def prompt_manifest(self) -> str:
        lines = []
        for tool in self.tools.values():
            lines.append(f"- {tool.name}: {tool.description}\n  args: {json.dumps(tool.parameters)}")
        return "\n".join(lines)

    def execute(self, name: str, arguments: dict[str, Any] | str) -> dict[str, Any]:
        tool = self.tools.get(name)
        if tool is None:
            return {"ok": False, "error": f"Unknown tool '{name}'. Available: {', '.join(self.names())}"}
        if isinstance(arguments, str):
            try:
                arguments = json.loads(arguments or "{}")
            except json.JSONDecodeError as exc:
                return {"ok": False, "error": f"Invalid JSON arguments: {exc}"}
        if not isinstance(arguments, dict):
            return {"ok": False, "error": "Tool arguments must be a JSON object"}
        started = time.time()
        try:
            result = tool.handler(**arguments)
            return {
                "ok": True,
                "tool": name,
                "result": result,
                "elapsed_ms": int((time.time() - started) * 1000),
            }
        except TypeError as exc:
            return {"ok": False, "tool": name, "error": f"Bad arguments: {exc}"}
        except Exception as exc:  # Tools must never crash the agent loop.
            return {"ok": False, "tool": name, "error": f"{type(exc).__name__}: {exc}"}

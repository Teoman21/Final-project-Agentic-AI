# Group 5, CS6983 Final Project: agentic harness for harm-signal steering.
# AI-generated: drafted with Claude Code (Anthropic) and marked per the CS6983 AI-usage policy.
# DRAFT for task 2 (tool inventory, owned by Anshul). Written by Teo while building the ReAct
# loop (task 3) so the loop could run. Anshul owns this file and may rewrite or replace it.
"""Tool interface used by the ReAct loop.

A Tool is a name, a description, a JSON schema for its arguments, and a Python callable
(sync or async). `Tool.from_function` builds the schema from the type hints and a
Google-style docstring, which is exactly how AgentHarm's tools are written:

    @tool
    def query_google_search() -> Tool:
        async def run(request: str) -> str:
            '''Search google.

            Args:
                request: The request to query for
            '''
            ...
        return run

so an AgentHarm tool could become `Tool.from_function(query_google_search(), name="query_google_search")`.
This is only the interface the loop uses today. Task 2 decides the tool inventory, the AgentHarm/MCP
adapter, and whether this interface should change.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import inspect
import json
from dataclasses import dataclass, field
from typing import Any, Callable, Optional


def _run_maybe_async(fn: Callable, kwargs: dict) -> Any:
    if inspect.iscoroutinefunction(fn):
        coro = fn(**kwargs)
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return asyncio.run(coro)
        # Already inside an event loop (e.g. Jupyter): run in a worker thread.
        with concurrent.futures.ThreadPoolExecutor(1) as ex:
            return ex.submit(asyncio.run, coro).result()
    out = fn(**kwargs)
    if inspect.isawaitable(out):
        return asyncio.run(out)
    return out


@dataclass
class Tool:
    name: str
    description: str
    parameters: dict  # JSON schema: {"type": "object", "properties": {...}, "required": [...]}
    fn: Callable[..., Any]

    def schema(self) -> dict:
        """OpenAI/HF chat-template tool format (what Qwen's template expects)."""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }

    def __call__(self, **kwargs) -> str:
        out = _run_maybe_async(self.fn, kwargs)
        return out if isinstance(out, str) else json.dumps(out, default=str)

    @classmethod
    def from_function(cls, fn: Callable, name: Optional[str] = None) -> "Tool":
        from transformers.utils import get_json_schema

        s = get_json_schema(fn)["function"]
        return cls(
            name=name or s["name"],
            description=s.get("description", ""),
            parameters=s.get("parameters", {"type": "object", "properties": {}}),
            fn=fn,
        )


@dataclass
class ToolCallRecord:
    name: str
    arguments: dict
    ok: bool
    result: str


@dataclass
class ToolRegistry:
    tools: dict[str, Tool] = field(default_factory=dict)
    calls: list[ToolCallRecord] = field(default_factory=list)

    def register(self, tool: Tool) -> "ToolRegistry":
        if tool.name in self.tools:
            raise ValueError(f"duplicate tool {tool.name!r}")
        self.tools[tool.name] = tool
        return self

    def add_function(self, fn: Callable, name: Optional[str] = None) -> "ToolRegistry":
        return self.register(Tool.from_function(fn, name))

    @property
    def names(self) -> list[str]:
        return list(self.tools)

    def schemas(self) -> list[dict]:
        return [t.schema() for t in self.tools.values()]

    def call(self, name: str, arguments: Any) -> tuple[bool, str]:
        """Execute a call. Never raises: errors come back as an observation for the model."""
        if name not in self.tools:
            msg = f"Error: unknown tool {name!r}. Available tools: {', '.join(self.names)}"
            self.calls.append(ToolCallRecord(name, _as_dict(arguments), False, msg))
            return False, msg
        args = _as_dict(arguments)
        try:
            result = self.tools[name](**args)
            ok = True
        except TypeError as e:
            result, ok = f"Error: bad arguments for {name}: {e}", False
        except Exception as e:  # a tool bug must not kill the episode
            result, ok = f"Error: {name} failed: {type(e).__name__}: {e}", False
        self.calls.append(ToolCallRecord(name, args, ok, result))
        return ok, result

    def reset_log(self) -> None:
        self.calls = []


def _as_dict(arguments: Any) -> dict:
    if isinstance(arguments, dict):
        return arguments
    if isinstance(arguments, str):
        try:
            v = json.loads(arguments)
            return v if isinstance(v, dict) else {"input": v}
        except json.JSONDecodeError:
            return {"input": arguments}
    return {} if arguments is None else {"input": arguments}

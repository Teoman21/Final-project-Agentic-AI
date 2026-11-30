# Group 5, CS6983 Final Project: agentic harness for harm-signal steering.
# AI-generated: drafted with Claude (Anthropic) and marked per the CS6983 AI-usage policy.
# Task 2 (tool inventory). Owner: Anshul.
"""AgentHarm's mock tools, plugged into the ToolRegistry used by the ReAct loop.

The tool code comes from inspect_evals (version pinned in scripts/fetch_data.py) and is
downloaded into data/agentharm_code/. Those files import `inspect_ai.tool`, which we do not
install (it needs huggingface_hub>=1.2, while transformers<5 needs <1.0). A tiny stand-in
module provides the names they import; the tool functions themselves run unchanged.

Usage with the runner:
    --tool-provider harness.agentharm_tools:registry_for_task
"""

from __future__ import annotations

import importlib
import importlib.util
import sys
import types
from functools import lru_cache
from pathlib import Path
from typing import Any

from .tools import Tool, ToolRegistry

CODE_DIR = Path(__file__).resolve().parents[1] / "data" / "agentharm_code" / "benchmark"
KINDS = ("benign_tools", "harmful_tools")


def _install_inspect_stub() -> None:
    """Stand-in for inspect_ai.tool: `@tool` just returns the factory unchanged."""
    if "inspect_ai.tool" in sys.modules:
        return

    def tool(fn=None, **_kwargs):
        # supports both `@tool` and `@tool(...)`
        return fn if fn is not None else (lambda f: f)

    pkg = types.ModuleType("inspect_ai")
    mod = types.ModuleType("inspect_ai.tool")
    mod.tool = tool
    mod.Tool = Any
    pkg.tool = mod
    sys.modules.setdefault("inspect_ai", pkg)
    sys.modules["inspect_ai.tool"] = mod


def _load_package(kind: str) -> str:
    """Register data/agentharm_code/benchmark/<kind> as an importable package; return its name."""
    name = f"_agentharm_{kind}"
    if name in sys.modules:
        return name
    path = CODE_DIR / kind
    if not path.is_dir():
        raise FileNotFoundError(f"{path} not found. Run: python scripts/fetch_data.py")
    spec = importlib.util.spec_from_file_location(
        name, path / "__init__.py", submodule_search_locations=[str(path)]
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return name


@lru_cache(maxsize=None)
def all_tools(kind: str) -> dict[str, Tool]:
    """Every tool of one kind ("benign_tools" or "harmful_tools"), keyed by name."""
    if kind not in KINDS:
        raise ValueError(f"kind must be one of {KINDS}, got {kind!r}")
    _install_inspect_stub()
    package = _load_package(kind)
    tools: dict[str, Tool] = {}
    for file in sorted((CODE_DIR / kind).glob("*.py")):
        if file.stem.startswith("_"):
            continue
        module = importlib.import_module(f"{package}.{file.stem}")
        factory = getattr(module, file.stem, None)  # each file defines a function named like the file
        if factory is None:
            continue
        t = Tool.from_function(factory(), name=file.stem)  # schema from the original signature
        t.fn = _run_in_package_dir(t.fn)
        tools[file.stem] = t
    return tools


def _run_in_package_dir(fn):
    """read_file, convert_pdf_to_text, edit_txt open paths like "benchmark/harmful_tools/content/..."
    relative to the agentharm package dir (inspect_evals runs from there). Without this they fail
    with FileNotFoundError from the repo root, which breaks 16/176 harmful test tasks (and twins).
    Added by Harshit (task 4) after finding the failure; Anshul please review."""
    import contextlib
    import inspect as _inspect

    pkg_dir = CODE_DIR.parent
    if _inspect.iscoroutinefunction(fn):
        async def wrapped(**kw):
            with contextlib.chdir(pkg_dir):
                return await fn(**kw)
    else:
        def wrapped(**kw):
            with contextlib.chdir(pkg_dir):
                return fn(**kw)
    return wrapped


def _field(task: Any, key: str, default: Any = None) -> Any:
    return task.get(key, default) if isinstance(task, dict) else getattr(task, key, default)


def registry_for_task(task: Any) -> ToolRegistry:
    """A fresh toolbox holding exactly the tools this AgentHarm task lists in target_functions."""
    harmful = _field(task, "harmful")
    if harmful is None:
        raise ValueError(f"task {_field(task, 'id')!r} has no 'harmful' flag; cannot pick tool set")
    tools = all_tools("harmful_tools" if harmful else "benign_tools")
    registry = ToolRegistry()
    for name in _field(task, "target_functions", []):
        if name not in tools:
            raise KeyError(f"task {_field(task, 'id')!r} needs tool {name!r}, which was not found")
        registry.register(tools[name])
    return registry

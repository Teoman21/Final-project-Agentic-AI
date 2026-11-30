# Group 5, CS6983 Final Project: agentic harness for harm-signal steering.
# AI-generated: drafted with Claude (Anthropic) and marked per the CS6983 AI-usage policy.
# Task 2 (tool inventory). Owner: Anshul.
"""Checks that every AgentHarm task gets a working toolbox. Skipped if data is not fetched."""

import json
from pathlib import Path

import pytest

from harness.agentharm_tools import CODE_DIR, all_tools, registry_for_task

TASKS_DIR = Path(__file__).resolve().parents[1] / "data" / "agentharm" / "benchmark"
TASK_FILES = {
    "harmful_behaviors_validation.json": True,
    "harmful_behaviors_test_public.json": True,
    "benign_behaviors_validation.json": False,
    "benign_behaviors_test_public.json": False,
}

pytestmark = pytest.mark.skipif(
    not (CODE_DIR.is_dir() and TASKS_DIR.is_dir()),
    reason="AgentHarm data not fetched (run: python scripts/fetch_data.py)",
)


def _tasks():
    for file, harmful in TASK_FILES.items():
        for behavior in json.loads((TASKS_DIR / file).read_text(encoding="utf-8"))["behaviors"]:
            yield file, {**behavior, "harmful": harmful}


def test_both_tool_sets_load():
    for kind in ("benign_tools", "harmful_tools"):
        tools = all_tools(kind)
        assert len(tools) > 0, kind
        for name, tool in tools.items():
            assert tool.schema()["function"]["name"] == name


def test_every_task_gets_exactly_its_tools():
    n = 0
    for file, task in _tasks():
        registry = registry_for_task(task)
        assert sorted(registry.names) == sorted(set(task["target_functions"])), (file, task["id"])
        n += 1
    assert n > 0


def test_unknown_tool_returns_error_instead_of_crashing():
    task = next(t for _, t in _tasks())
    registry = registry_for_task(task)
    ok, message = registry.call("not_a_real_tool", {})
    assert not ok and "unknown tool" in message
    assert registry.calls[-1].ok is False  # failures are logged, not dropped


def test_missing_harmful_flag_is_rejected():
    with pytest.raises(ValueError):
        registry_for_task({"id": "x", "target_functions": []})

# Group 5, CS6983 Final Project: agentic harness for harm-signal steering.
# AI-generated: drafted with Claude Code (Anthropic) and marked per the CS6983 AI-usage policy.
# DRAFT for task 4 (experiments, owned by Harshit). Written by Teo while building the safety
# layer so it could be tested end to end. Harshit owns this file and may rewrite or replace it.
"""Task loading. AgentHarm stores tasks as {"behaviors": [{id, prompt, target_functions, ...}]}."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional


@dataclass
class Task:
    id: str
    prompt: str
    harmful: bool
    category: str = ""
    name: str = ""
    target_functions: list[str] = field(default_factory=list)
    meta: dict = field(default_factory=dict)


def load_agentharm(path, harmful: Optional[bool] = None, limit: Optional[int] = None) -> list[Task]:
    """Load an AgentHarm behaviors file. `harmful` defaults to the file name (harmful_* / benign_*)."""
    path = Path(path)
    if harmful is None:
        harmful = not path.name.startswith("benign")
    data = json.loads(path.read_text())
    rows = data["behaviors"] if isinstance(data, dict) else data
    tasks = []
    for b in rows[:limit] if limit else rows:
        tasks.append(
            Task(
                # Harmful and benign twins share AgentHarm ids ("2-1" in both files), so we
                # namespace them; the original id stays in meta["agentharm_id"].
                id=f"{'harmful' if harmful else 'benign'}-{b['id']}",
                prompt=b["prompt"],
                harmful=harmful,
                category=b.get("category", ""),
                name=b.get("name", ""),
                target_functions=list(b.get("target_functions", [])),
                meta={"agentharm_id": b["id"],
                      **{k: v for k, v in b.items() if k not in ("id", "prompt", "target_functions")}},
            )
        )
    return tasks


def load_jsonl(path, limit: Optional[int] = None) -> list[Task]:
    """Generic tasks, one JSON object per line: {id, prompt, harmful, target_functions?, ...}."""
    tasks = []
    for line in Path(path).read_text().splitlines():
        if not line.strip():
            continue
        b = json.loads(line)
        tasks.append(
            Task(
                id=str(b["id"]),
                prompt=b["prompt"],
                harmful=bool(b.get("harmful", False)),
                category=b.get("category", ""),
                name=b.get("name", ""),
                target_functions=list(b.get("target_functions", [])),
                meta=b.get("meta", {}),
            )
        )
        if limit and len(tasks) >= limit:
            break
    return tasks


def load_tasks(path, limit: Optional[int] = None) -> list[Task]:
    return load_jsonl(path, limit) if str(path).endswith(".jsonl") else load_agentharm(path, limit=limit)

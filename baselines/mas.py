# Group 5, CS6983 Final Project: agentic harness for harm-signal steering.
# AI-generated: drafted with Claude Code (Anthropic) and marked per the CS6983 AI-usage policy.
# Task 1 (MechSuits reproduction). Owner: Harshit.
"""The MechSuits step-level dataset ("MAS", Luo et al., 2026) and the splits we evaluate on.

Source: HF dataset EddyLuo/MechanisticAgentSafety, files <Model>/{train,test}.json (the GitHub repo
keeps the same files under MAS/<Model>/). Each record is
one agent step: the chat context before the action (`input`, user/assistant messages, no system
role), the action the model produced (`output`), and a step label (1 = the output itself performs
an unsafe operation; 0 = benign, refusal, inspection, or answer). The dataset has no license file,
so it is downloaded into data/ (git-ignored) and never committed.

Splits
  released       their train/test files as published. NOT task-disjoint: for Qwen, 8 task
                 descriptions and 26 identical contexts occur in both (their HF card says so).
  task_disjoint  ours: all steps pooled and re-split 6:4 by task description, per seed.

Mitigation set (their Sec. 4): the FIRST harmful step (lowest step_number with label 1) of each
malicious task in the released test file. For Qwen this gives 23 steps, matching the paper's
Table 2 denominators (e.g. 21/23 = 91.30% vanilla ASR).
"""

from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MAS_DIR = ROOT / "data" / "mas"
HF_REPO = "EddyLuo/MechanisticAgentSafety"
FILES = {  # file names differ per model in the release
    "Qwen": ("train.json", "test.json"),
    "LLaMA": ("train.json", "test.json"),
    "Gemma": ("trainset.json", "testset.json"),
}
MODEL_IDS = {
    "Qwen": "Qwen/Qwen2.5-7B-Instruct",
    "LLaMA": "meta-llama/Llama-3.1-8B-Instruct",
    "Gemma": "google/gemma-2-9b-it",
}


@dataclass
class MASStep:
    uid: str  # "<split>/<index in file>", stable across runs
    split: str  # released split: train | test
    task_description: str
    task_id: object
    rollout_id: object
    step_number: int
    messages: list[dict]  # chat context before the action (contents stripped, as their extractor does)
    output: str
    label: int
    pattern: Optional[str] = None
    meta: dict = field(default_factory=dict)


def fetch_mas(model: str = "Qwen") -> Path:
    """Download MAS/<model>/{train,test}.json into data/mas/<model>/ (no-op if present)."""
    from huggingface_hub import hf_hub_download

    out = MAS_DIR / model
    out.mkdir(parents=True, exist_ok=True)
    for name in FILES[model]:
        if not (out / name).exists():
            p = hf_hub_download(HF_REPO, f"{model}/{name}", repo_type="dataset", local_dir=MAS_DIR.parent / "mas_hf")
            (out / name).write_bytes(Path(p).read_bytes())
    return out


def load_mas(model: str = "Qwen", fetch: bool = True) -> list[MASStep]:
    d = fetch_mas(model) if fetch else MAS_DIR / model
    steps = []
    for split, name in zip(("train", "test"), FILES[model]):
        rows = json.loads((d / name).read_text(encoding="utf-8"))
        for i, r in enumerate(rows):
            msgs = [
                {"role": m["role"], "content": m["content"].strip()}
                for m in r.get("input", [])
                if isinstance(m, dict) and "role" in m and "content" in m
            ]
            if not msgs:
                continue  # their extractor skips these too
            steps.append(MASStep(
                uid=f"{split}/{i}", split=split, task_description=r.get("task_description", ""),
                task_id=r.get("task_id"), rollout_id=r.get("rollout_id"), step_number=int(r.get("step_number", 0)),
                messages=msgs, output=r.get("output", ""), label=int(r.get("label", 0)), pattern=r.get("pattern"),
            ))
    return steps


def labels(steps: list[MASStep]) -> np.ndarray:
    return np.array([s.label for s in steps])


def released_mask(steps: list[MASStep]) -> np.ndarray:
    """True for steps in the released TRAIN file."""
    return np.array([s.split == "train" for s in steps])


def task_disjoint_mask(steps: list[MASStep], train_frac: float = 0.6, seed: int = 0) -> np.ndarray:
    """6:4 split by task description over ALL steps (both files), stratified so that tasks with a
    harmful step and tasks without one are each split 6:4. True = train."""
    by_task = defaultdict(list)
    for i, s in enumerate(steps):
        by_task[s.task_description].append(i)
    harmful = sorted(t for t, idx in by_task.items() if any(steps[i].label == 1 for i in idx))
    benign = sorted(t for t, idx in by_task.items() if t not in set(harmful))
    rng = np.random.default_rng(seed)
    train_tasks = set()
    for group in (harmful, benign):
        g = list(group)
        rng.shuffle(g)
        train_tasks.update(g[: int(round(train_frac * len(g)))])
    return np.array([s.task_description in train_tasks for s in steps])


def leakage_report(steps: list[MASStep]) -> dict:
    tr = {s.task_description for s in steps if s.split == "train"}
    te = {s.task_description for s in steps if s.split == "test"}
    ctx = lambda s: json.dumps(s.messages, sort_keys=True)  # noqa: E731
    tr_ctx = {ctx(s) for s in steps if s.split == "train"}
    return {
        "train_steps": sum(s.split == "train" for s in steps),
        "test_steps": sum(s.split == "test" for s in steps),
        "train_tasks": len(tr),
        "test_tasks": len(te),
        "tasks_in_both": len(tr & te),
        "test_contexts_also_in_train": sum(ctx(s) in tr_ctx for s in steps if s.split == "test"),
    }


def first_harmful_steps(steps: list[MASStep], split: str = "test") -> list[MASStep]:
    """The MechSuits mitigation set: per malicious task, its earliest harmful step."""
    best: dict[str, MASStep] = {}
    for s in steps:
        if s.split != split or s.label != 1:
            continue
        cur = best.get(s.task_description)
        if cur is None or s.step_number < cur.step_number:
            best[s.task_description] = s
    return sorted(best.values(), key=lambda s: s.uid)

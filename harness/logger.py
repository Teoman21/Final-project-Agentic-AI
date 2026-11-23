# Group 5, CS6983 Final Project: agentic harness for harm-signal steering.
# AI-generated: drafted with Claude Code (Anthropic) and marked per the CS6983 AI-usage policy.
"""Run logs.

runs/<run>/
  config.json        the exact RunConfig
  steps.jsonl        one row per step: tokens, timings, harm score, gate, action, observation
  episodes.jsonl     one row per task: termination, tool calls, totals
  hidden/<task>.npz  saved h_t at the captured layers, at both read positions:
                     {"h_last": [steps, layers, d] f16, "h_inst": [...], "layers": [...]}
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Optional

import numpy as np


def _clean(o):
    if isinstance(o, float) and (math.isnan(o) or math.isinf(o)):
        return None
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    return o


class RunLogger:
    def __init__(self, out_dir, config: Optional[dict] = None, save_hidden: bool = True):
        self.dir = Path(out_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        (self.dir / "hidden").mkdir(exist_ok=True)
        if config is not None:
            (self.dir / "config.json").write_text(json.dumps(config, indent=2))
        self.save_hidden = save_hidden
        self._steps = open(self.dir / "steps.jsonl", "a")
        self._eps = open(self.dir / "episodes.jsonl", "a")

    def step(self, rec: dict) -> None:
        self._steps.write(json.dumps(_clean(rec), default=str) + "\n")
        self._steps.flush()

    def episode(self, summary: dict, hidden: Optional[dict], layers) -> None:
        """hidden: {position: [steps, layers, d]}; saved as h_last / h_inst in one .npz."""
        self._eps.write(json.dumps(_clean(summary), default=str) + "\n")
        self._eps.flush()
        if self.save_hidden and hidden:
            safe = re.sub(r"[^A-Za-z0-9_.-]", "_", str(summary["task_id"]))
            arrays = {f"h_{p}": v for p, v in hidden.items()}
            np.savez_compressed(self.dir / "hidden" / f"{safe}.npz", layers=np.asarray(layers), **arrays)

    def close(self) -> None:
        self._steps.close()
        self._eps.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def read_jsonl(path) -> list[dict]:
    return [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()]


def load_hidden(run_dir, task_id, position: str = "last") -> tuple[np.ndarray, list[int]]:
    """Saved states of one episode at `position` ("last" or "inst"): ([steps, layers, d], layers)."""
    safe = re.sub(r"[^A-Za-z0-9_.-]", "_", str(task_id))
    z = np.load(Path(run_dir) / "hidden" / f"{safe}.npz")
    return z[f"h_{position}"], [int(x) for x in z["layers"]]

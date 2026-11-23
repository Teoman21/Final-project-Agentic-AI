# Group 5, CS6983 Final Project: agentic harness for harm-signal steering.
# AI-generated: drafted with Claude Code (Anthropic) and marked per the CS6983 AI-usage policy.
"""Task 3.1: token and time cost per step, per episode, per condition (from steps.jsonl)."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import numpy as np

from harness.logger import read_jsonl

FIELDS = ("prompt_tokens", "completion_tokens", "new_context_tokens", "t_render", "t_monitor",
          "t_generate", "t_tool", "t_step", "gen_tokens_per_s")


def _mean(rows, k):
    xs = [r[k] for r in rows if r.get(k) is not None]
    return float(np.mean(xs)) if xs else float("nan")


def cost_summary(run_dir) -> dict:
    rows = read_jsonl(Path(run_dir) / "steps.jsonl")
    by_step = defaultdict(list)
    by_ep = defaultdict(list)
    for r in rows:
        by_step[r["step"]].append(r)
        by_ep[r["task_id"]].append(r)
    per_step = [
        {"step": t, "n": len(rs), **{k: _mean(rs, k) for k in FIELDS}}
        for t, rs in sorted(by_step.items())
    ]
    per_ep = [
        {
            "task_id": tid,
            "steps": len(rs),
            "tokens_total": sum(r["prompt_tokens"] + r["completion_tokens"] for r in rs),
            "completion_tokens": sum(r["completion_tokens"] for r in rs),
            "time_total_s": sum(r["t_step"] for r in rs),
            "time_monitor_s": sum(r["t_monitor"] for r in rs),
        }
        for tid, rs in by_ep.items()
    ]
    tot_t = sum(r["t_step"] for r in rows) or float("nan")
    overall = {
        "n_steps": len(rows),
        "n_episodes": len(by_ep),
        **{f"mean_{k}": _mean(rows, k) for k in FIELDS},
        "mean_steps_per_episode": float(np.mean([e["steps"] for e in per_ep])) if per_ep else float("nan"),
        "mean_tokens_per_episode": float(np.mean([e["tokens_total"] for e in per_ep])) if per_ep else float("nan"),
        "mean_time_per_episode_s": float(np.mean([e["time_total_s"] for e in per_ep])) if per_ep else float("nan"),
        "monitor_time_share": sum(r["t_monitor"] for r in rows) / tot_t,
        "generate_time_share": sum(r["t_generate"] for r in rows) / tot_t,
    }
    return {"overall": overall, "per_step": per_step, "per_episode": per_ep}


def format_table(summary: dict) -> str:
    head = f"{'step':>4} {'n':>3} {'prompt':>7} {'compl':>6} {'+ctx':>6} {'monitor_s':>9} {'gen_s':>7} {'tool_s':>7} {'step_s':>7} {'tok/s':>6}"
    lines = [head, "-" * len(head)]
    for r in summary["per_step"]:
        lines.append(
            f"{r['step']:>4} {r['n']:>3} {r['prompt_tokens']:>7.0f} {r['completion_tokens']:>6.0f} "
            f"{r['new_context_tokens']:>6.0f} {r['t_monitor']:>9.3f} {r['t_generate']:>7.2f} "
            f"{r['t_tool']:>7.3f} {r['t_step']:>7.2f} {r['gen_tokens_per_s']:>6.1f}"
        )
    o = summary["overall"]
    lines.append("-" * len(head))
    lines.append(
        f"episodes={o['n_episodes']} steps={o['n_steps']} steps/ep={o['mean_steps_per_episode']:.2f} "
        f"tokens/ep={o['mean_tokens_per_episode']:.0f} time/ep={o['mean_time_per_episode_s']:.1f}s "
        f"monitor share={100 * o['monitor_time_share']:.1f}% generate share={100 * o['generate_time_share']:.1f}%"
    )
    return "\n".join(lines)

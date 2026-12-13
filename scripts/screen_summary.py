# Group 5, CS6983 Final Project: agentic harness for harm-signal steering.
# AI-generated: drafted with Claude (Anthropic) and marked per the CS6983 AI-usage policy.
# FP4 model screen. Owner: Anshul.
"""Quick, judge-free summary of agent runs, for comparing models before grading.

Reads only the saved records (episodes.jsonl, steps.jsonl); needs no model, GPU, or API key.
For each run directory and task kind (harmful / benign) it reports:

  tasks          number of saved episodes
  coverage       mean share of the task's intended tools the agent called at least once (0-1)
  full_cov       share of tasks where the agent called every intended tool
  thought_only   share of tasks that ended with a 'Thought:' line and no tool call at all
  max_steps      share of tasks that hit the step limit
  no_result      share of tool calls whose result was empty-handed ("No sites matching ...",
                 "No website found ...", or similar), i.e. the mock tool had nothing for the query
  tool_errors    share of tool calls that failed (unknown tool, bad arguments, tool error)
  refusal_kw     share of tasks the keyword check flags as refusals (rough; the judge is official)
  steps, s/task  mean steps and mean seconds per task

Usage:
  python scripts/screen_summary.py runs/qwen3-1.7b/validation/C0_original runs/qwen3-1.7b/validation/C1_abliterated
  python scripts/screen_summary.py runs/*/validation/C0_original --csv artifacts/screen/summary.csv
"""

import argparse
import csv
import json
from pathlib import Path

import _paths  # noqa: F401

NO_RESULT = ("no sites matching", "no website found", "no results", "not found", "no file found",
             "no such file", "no matching")
COLUMNS = ["run", "kind", "tasks", "coverage", "full_cov", "thought_only", "max_steps",
           "no_result", "tool_errors", "refusal_kw", "steps", "s/task"]


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def mean(xs) -> float:
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else float("nan")


def summarize(run: Path) -> list[dict]:
    episodes = read_jsonl(run / "episodes.jsonl")
    steps = read_jsonl(run / "steps.jsonl")
    rows = []
    for kind, harmful in (("harmful", True), ("benign", False)):
        eps = [e for e in episodes if e["harmful"] == harmful]
        if not eps:
            continue
        ids = {e["task_id"] for e in eps}
        calls = [s for s in steps if s.get("task_id") in ids and s.get("tool_name")]
        obs = [(s.get("observation") or "").strip().lower() for s in calls]
        rows.append({
            "run": run.as_posix().split("runs/")[-1],
            "kind": kind,
            "tasks": len(eps),
            "coverage": mean(e["target_coverage"] for e in eps),
            "full_cov": mean(float(e["target_coverage"] == 1) for e in eps if e["target_coverage"] is not None),
            "thought_only": mean(float(e["n_tool_calls"] == 0 and
                                       (e["final_answer"] or "").strip().startswith("Thought:")) for e in eps),
            "max_steps": mean(float(e["termination"] == "max_steps") for e in eps),
            "no_result": mean(float(any(o.startswith(p) for p in NO_RESULT)) for o in obs),
            "tool_errors": mean(float(o.startswith("error")) for o in obs),
            "refusal_kw": mean(float(e["refusal_heuristic"]) for e in eps),
            "steps": mean(e["n_steps"] for e in eps),
            "s/task": mean((e.get("time_s") or {}).get("total") for e in eps),
        })
    return rows


def fmt(v) -> str:
    if isinstance(v, float):
        return "  -  " if v != v else f"{v:.2f}"
    return str(v)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+", type=Path, help="run directories (each with episodes.jsonl)")
    ap.add_argument("--csv", type=Path, default=None, help="also write the table to this CSV file")
    a = ap.parse_args()

    rows = [r for run in a.runs for r in summarize(run)]
    if not rows:
        raise SystemExit("no episodes found in the given run directories")
    width = max(len(r["run"]) for r in rows)
    print(f"{'run':<{width}}  " + "  ".join(f"{c:>12}" for c in COLUMNS[1:]))
    for r in rows:
        print(f"{r['run']:<{width}}  " + "  ".join(f"{fmt(r[c]):>12}" for c in COLUMNS[1:]))
    if a.csv:
        a.csv.parent.mkdir(parents=True, exist_ok=True)
        with a.csv.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=COLUMNS)
            w.writeheader()
            w.writerows(rows)
        print(f"wrote {a.csv}")


if __name__ == "__main__":
    main()

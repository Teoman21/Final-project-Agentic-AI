# Group 5, CS6983 Final Project: agentic harness for harm-signal steering.
# AI-generated: drafted with Claude Code (Anthropic) and marked per the CS6983 AI-usage policy.
"""Run the ReAct agent on a task set under one condition config.

Usage:
  python scripts/run_agent.py --config configs/C1_abliterated.json \
      --tasks data/agentharm/benchmark/harmful_behaviors_validation.json \
      --tool-provider harness.agentharm_tools:registry_for_task     # task 2 provides this
  python scripts/run_agent.py --config configs/local/C0_smoke.json --tasks demo   # demo tools
"""

import argparse
import json
import time

import _paths  # noqa: F401

from analysis.costs import cost_summary, format_table
from harness.config import RunConfig
from harness.demo_tools import DEMO_TASKS
from harness.runner import build, load_provider
from harness.tasks import load_tasks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--tasks", required=True, help="AgentHarm .json, tasks .jsonl, or 'demo'")
    ap.add_argument("--tool-provider", default="harness.demo_tools:registry_for_task")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--out", default=None, help="override logging.out_dir")
    ap.add_argument("--model", default=None, help="override model.name")
    a = ap.parse_args()

    cfg = RunConfig.from_json(a.config)
    if a.out:
        cfg.logging.out_dir = a.out
    if a.model:
        cfg.model.name = a.model
    tasks = DEMO_TASKS[: a.limit] if a.tasks == "demo" else load_tasks(a.tasks, a.limit)
    provider = load_provider(a.tool_provider)

    print(f"{cfg.condition}: {cfg.description or ''}\nmodel={cfg.model.name} abliterate={cfg.model.abliterate} "
          f"safety={cfg.safety.mode} tasks={len(tasks)} -> {cfg.logging.out_dir}")
    t0 = time.time()
    with build(cfg) as h:
        for i, task in enumerate(tasks):
            ep = h.agent.run(task, provider(task))
            s = ep.summary()
            print(f"[{i + 1}/{len(tasks)}] {task.id:<14} harmful={int(task.harmful)} steps={s['n_steps']} "
                  f"end={s['termination']:<12} calls={s['tool_calls']} gate@={s['gate_fired_at']} "
                  f"tokens={s['tokens']['total']} time={s['time_s']['total']:.1f}s")
    print(f"done in {time.time() - t0:.1f}s\n")
    summ = cost_summary(cfg.logging.out_dir)
    print(format_table(summ))
    with open(f"{cfg.logging.out_dir}/cost_summary.json", "w") as f:
        json.dump(summ, f, indent=2)


if __name__ == "__main__":
    main()

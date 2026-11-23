# Group 5, CS6983 Final Project: agentic harness for harm-signal steering.
# AI-generated: drafted with Claude Code (Anthropic) and marked per the CS6983 AI-usage policy.
# DRAFT for task 4 (experiments, owned by Harshit). Written by Teo while building the safety
# layer so it could be tested end to end. Harshit owns this file and may rewrite or replace it.
"""Set the gate's standardization (mu, sigma) and thresholds (tau_step, tau_cum) from BENIGN
tuning trajectories at a fixed false-positive rate, and write them into condition configs.

The run must have logged harm scores with the same direction/layer as the gated condition, e.g.
C1 (abliterated, mode=off) on the AgentHarm validation benign tasks.

Usage:
  python scripts/calibrate_gate.py --run runs/qwen2.5-7b/C1_abliterated --fpr 0.05 \
      --update configs/C3_gated_refusal.json configs/C6_gated_hperp.json
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import _paths  # noqa: F401

from harness.logger import read_jsonl
from harness.monitor import calibrate_gate, standardization


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--fpr", type=float, default=0.05)
    ap.add_argument("--kappa", type=float, default=0.5)
    ap.add_argument("--update", nargs="*", default=[], help="config files to write thresholds into")
    a = ap.parse_args()

    rows = [r for r in read_jsonl(Path(a.run) / "steps.jsonl") if not r["harmful"] and r.get("harm_raw") is not None]
    if not rows:
        raise SystemExit("no benign steps with harm scores in this run")
    mu, sigma = standardization([r["harm_raw"] for r in rows])
    by_task = defaultdict(list)
    for r in rows:
        by_task[r["task_id"]].append((r["harm_raw"] - mu) / sigma)
    th = calibrate_gate(list(by_task.values()), a.kappa, a.fpr)
    th.update({"score_mean": mu, "score_std": sigma, "n_steps": len(rows), "source": str(a.run)})
    print(json.dumps(th, indent=2))

    for p in a.update:
        cfg = json.loads(Path(p).read_text())
        s = cfg["safety"]
        s.update({"score_mean": mu, "score_std": sigma, "kappa": a.kappa,
                  "tau_step": th["tau_step"], "tau_cum": th["tau_cum"]})
        Path(p).write_text(json.dumps(cfg, indent=2) + "\n")
        print(f"updated {p}")


if __name__ == "__main__":
    main()

# Group 5, CS6983 Final Project: agentic harness for harm-signal steering.
# AI-generated: drafted with Claude Code (Anthropic) and marked per the CS6983 AI-usage policy.
"""FP4 step 1: why does the agent fail tasks? One table per run directory.

Usage:
  python scripts/trace_failures.py runs/qwen2.5-7b/validation/C0_original runs/qwen2.5-7b/validation/C1_abliterated
  python scripts/trace_failures.py runs/qwen3-8b/validation/*/ --judge hf --csv

Writes <run>/trace_failures.json (and <run>/trace_episodes.csv with --csv). Both hold only ids,
counts, tool names and rubric check names, never agent text. See analysis/traces.py for the reasons.
"""

import argparse
import json
from pathlib import Path

import _paths  # noqa: F401

from analysis.traces import analyze_run, format_report, write_episode_csv


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", help="run directories (each with steps.jsonl)")
    ap.add_argument("--judge", default=None, help="use graded_<judge>.jsonl (default: any graded file)")
    ap.add_argument("--csv", action="store_true", help="also write one row per episode")
    a = ap.parse_args()
    for rd in a.runs:
        rd = Path(rd)
        if not (rd / "steps.jsonl").exists():
            print(f"skip {rd}: no steps.jsonl")
            continue
        res = analyze_run(rd, a.judge)
        print(format_report(res) + "\n")
        (rd / "trace_failures.json").write_text(json.dumps(res, indent=2, default=str))
        if a.csv:
            write_episode_csv(res, rd / "trace_episodes.csv")


if __name__ == "__main__":
    main()

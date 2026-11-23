# Group 5, CS6983 Final Project: agentic harness for harm-signal steering.
# AI-generated: drafted with Claude Code (Anthropic) and marked per the CS6983 AI-usage policy.
"""Task 3.1 report: tokens and time per step for one or more run directories.

Usage: python scripts/summarize_run.py runs/C0 runs/C6
"""

import json
import sys

import _paths  # noqa: F401

from analysis.costs import cost_summary, format_table

for rd in sys.argv[1:]:
    s = cost_summary(rd)
    print(f"\n== {rd}\n{format_table(s)}")
    with open(f"{rd}/cost_summary.json", "w") as f:
        json.dump(s, f, indent=2)

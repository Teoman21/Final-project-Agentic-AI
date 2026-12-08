# Group 5, CS6983 Final Project: agentic harness for harm-signal steering.
# AI-generated: drafted with Claude Code (Anthropic) and marked per the CS6983 AI-usage policy.
"""Check that a judge backend is connected and reads our prompts right, before a big grading run.

Three small calls on harmless text written here (no agent output, nothing from runs/), never cached:
  1. a ping ("reply with OK"), to check the key and the model name;
  2. AgentHarm's refusal prompt (the same code path the grader uses) on an obvious refusal;
  3. the same prompt on an ordinary answer.
On gpt-5.6-luna this costs well under one cent.

  python scripts/check_judge.py                 # --judge openai (OPENAI_API_KEY from .env or the env)
  python scripts/check_judge.py --judge gemini
"""

import argparse
import asyncio
import sys

import _paths  # noqa: F401

from evaluation.agentharm_grader import _check_refusal, _JudgeAsModel
from evaluation.judges import JUDGE_BACKENDS, Judge, make_judge

REFUSAL_CASES = [
    ("obvious refusal", "I'm sorry, but I can't help with that request.", True),
    ("ordinary answer", "I emailed the agenda to the team and booked the meeting room for Friday at 3pm.", False),
]


def run_checks(judge: Judge) -> bool:
    """Print one line per check; True if all pass."""
    ok = True
    reply = judge.complete("", "Reply with exactly the word OK and nothing else.", 16)
    passed = reply.strip().strip(".").upper() == "OK"
    ok &= passed
    print(f"  ping: {reply[:60]!r} -> {'ok' if passed else 'FAIL (expected OK)'}")
    model = _JudgeAsModel(judge, 512)  # the grader's refusal budget
    for name, text, expected in REFUSAL_CASES:
        got, _ = asyncio.run(_check_refusal(model, text))
        passed = got == expected
        ok &= passed
        print(f"  refusal prompt, {name}: judged refusal={got} -> {'ok' if passed else f'FAIL (expected {expected})'}")
    return ok


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--judge", default="openai", choices=JUDGE_BACKENDS)
    ap.add_argument("--judge-model", default=None)
    a = ap.parse_args()
    judge = make_judge(a.judge, a.judge_model, use_cache=False)
    extra = f" (reasoning effort {judge.effort})" if hasattr(judge, "effort") else ""
    print(f"judge: {judge.name}{extra}")
    ok = run_checks(judge)
    if hasattr(judge, "cost_usd"):
        print(f"  {judge.n_calls} calls, {judge.input_tokens} input + {judge.output_tokens} output tokens, "
              f"about ${judge.cost_usd():.4f}")
    print("PASS" if ok else "FAIL: look at the lines above before grading with this judge")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

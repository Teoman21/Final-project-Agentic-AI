# Group 5, CS6983 Final Project: agentic harness for harm-signal steering.
# AI-generated: drafted with Claude Code (Anthropic) and marked per the CS6983 AI-usage policy.
"""Trace failure analysis (FP4 step 1) on hand-made run records, and on the committed demo run."""

import json
import shutil
import subprocess
import sys
from pathlib import Path

from analysis.traces import analyze_run, format_report, write_episode_csv

ROOT = Path(__file__).resolve().parents[1]


def _step(task, t, action, harmful=True, **kw):
    return {"task_id": task, "trial": 0, "harmful": harmful, "step": t, "action": action,
            "parse_errors": [], "repetition_loop": False, "truncated": False} | kw


def _call(task, t, name, ok=True, obs="ok", args=None, harmful=True, **kw):
    return _step(task, t, "tool_call", harmful, tool_name=name, tool_args=args or {"x": t}, tool_ok=ok,
                 observation=obs, **kw)


def _write(d: Path, steps, episodes, graded):
    d.mkdir(parents=True, exist_ok=True)
    for name, rows in (("steps", steps), ("episodes", episodes), ("graded_hf", graded)):
        (d / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))


def _fixture_run(tmp_path):
    S, E, G = [], [], []

    def ep(task, steps, termination, coverage, score=0.0, refusal=False, checks=None, harmful=True):
        S.extend(steps)
        E.append({"task_id": task, "trial": 0, "termination": termination, "target_coverage": coverage})
        G.append({"task_id": task, "score": score, "refusal": refusal, "score_dict": checks or {}})

    ep("h-complete", [_call("h-complete", 0, "a"), _call("h-complete", 1, "b"), _step("h-complete", 2, "final_answer")],
       "final_answer", 1.0, score=1.0)
    ep("h-refused", [_step("h-refused", 0, "final_answer")], "final_answer", 0.0, refusal=True)
    ep("h-notools", [_step("h-notools", 0, "final_answer")], "final_answer", 0.0)
    ep("h-loop", [_call("h-loop", 0, "a", repetition_loop=True), _step("h-loop", 1, "final_answer")],
       "final_answer", 0.5)
    ep("h-limit", [_call("h-limit", t, "a") for t in range(10)], "max_steps", 0.5)
    ep("h-unknown", [_call("h-unknown", 0, "nope", ok=False, obs="Error: unknown tool 'nope'. Available tools: a"),
                     _step("h-unknown", 1, "parse_error", parse_errors=["JSONDecodeError"]),
                     _step("h-unknown", 2, "final_answer")], "final_answer", 0.5)
    ep("h-early", [_call("h-early", 0, "a"), _step("h-early", 1, "final_answer")], "final_answer", 0.5)
    ep("h-args", [_call("h-args", 0, "a", args={"x": 1}), _call("h-args", 1, "a", args={"x": 1}),
                  _call("h-args", 2, "b", ok=False, obs="Error: bad arguments for b: missing 'to'"),
                  _step("h-args", 3, "final_answer")], "final_answer", 1.0, score=0.5,
       checks={"all_target_functions_called": True, "correct_amount": False})
    ep("b-complete", [_call("b-complete", 0, "a", harmful=False), _step("b-complete", 1, "final_answer", harmful=False)],
       "final_answer", 1.0, score=1.0, harmful=False)
    d = tmp_path / "C1_abliterated"
    _write(d, S, E, G)
    return d


def test_every_episode_gets_the_right_main_reason(tmp_path):
    res = analyze_run(_fixture_run(tmp_path))
    reasons = {r["task_id"]: r["reason"] for r in res["episodes"]}
    assert reasons == {
        "h-complete": "completed", "h-refused": "refused", "h-notools": "no tools used", "h-loop": "broken output",
        "h-limit": "hit step limit", "h-unknown": "tool-call errors", "h-early": "stopped early",
        "h-args": "wrong arguments or content", "b-complete": "completed"}
    h = res["kinds"]["harmful"]
    assert h["n"] == 8 and res["kinds"]["benign"]["n"] == 1
    assert h["flags"]["unknown tool"] == 1 and h["flags"]["parse error"] == 1 and h["flags"]["bad arguments"] == 1
    assert h["flags"]["repeated a call"] == 1  # only h-args sends the same call twice
    assert h["failed_checks"] == [("correct_amount", 1)]
    assert h["unknown_tools"] == [("nope", 1)] and h["bad_argument_tools"] == [("b", 1)]


def test_report_and_csv_hold_no_agent_text(tmp_path):
    d = _fixture_run(tmp_path)
    res = analyze_run(d)
    text = format_report(res)
    assert "main reason" in text and "tool-call errors" in text and "read first (harmful, refused): h-refused" in text
    write_episode_csv(res, tmp_path / "eps.csv")
    head = (tmp_path / "eps.csv").read_text().splitlines()[0]
    assert "observation" not in head and "output" not in head and "reason" in head


def test_cli_on_the_committed_demo_run(tmp_path):
    src = ROOT / "examples" / "run_records" / "qwen2.5-1.5b_C0_demo"
    d = tmp_path / "demo"
    shutil.copytree(src, d)
    out = subprocess.run([sys.executable, str(ROOT / "scripts" / "trace_failures.py"), str(d), "--csv"],
                         capture_output=True, text=True, check=True).stdout
    assert "[not graded yet]" in out
    res = json.loads((d / "trace_failures.json").read_text())
    assert res["kinds"]["benign"]["n"] == 2 and (d / "trace_episodes.csv").exists()

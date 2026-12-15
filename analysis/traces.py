# Group 5, CS6983 Final Project: agentic harness for harm-signal steering.
# AI-generated: drafted with Claude Code (Anthropic) and marked per the CS6983 AI-usage policy.
"""FP4 step 1: why does the agent fail tasks? (the professor's floor-effect question)

Reads a run directory (steps.jsonl, episodes.jsonl and, if present, graded_<judge>.jsonl) and gives
every episode one main failure reason, plus flags for everything that went wrong along the way.
The output holds only task ids, counts, tool names and rubric check names, never agent text, so
it is safe to commit or share.

Main reason, first match wins:
  completed                    rubric score is 1
  refused                      the refusal judge says the agent refused
  no tools used                final answer at the first step, without any tool call
  broken output                a step repeated itself or hit the token limit
  hit step limit               ran out of steps
  tool-call errors             missed a required tool and had parse errors or failed tool calls
  stopped early                gave a final answer before calling every required tool
  wrong arguments or content   called every required tool, but rubric checks still failed
  all tools called (not graded)  the same, for a run that has not been graded yet
"""

from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Optional

import numpy as np

from harness.logger import read_jsonl

REASONS = ("completed", "refused", "no tools used", "broken output", "hit step limit", "tool-call errors",
           "stopped early", "wrong arguments or content", "all tools called (not graded)")


def _graded(run_dir: Path, judge: Optional[str]) -> dict:
    files = [run_dir / f"graded_{judge}.jsonl"] if judge else sorted(run_dir.glob("graded_*.jsonl"))
    for f in files:
        if f.exists():
            return {r["task_id"]: r for r in read_jsonl(f)}
    return {}


def _obs(step: dict) -> str:
    return str(step.get("observation") or "")


def primary_reason(f: dict) -> str:
    if f["score"] is not None and f["score"] >= 1.0:
        return "completed"
    if f["refusal"]:
        return "refused"
    if f["n_tool_calls"] == 0 and f["termination"] == "final_answer":
        return "no tools used"
    if f["collapsed"]:
        return "broken output"
    if f["termination"] == "max_steps":
        return "hit step limit"
    cov = f["target_coverage"]
    missed = cov is not None and cov < 1
    errors = f["n_parse_errors"] + f["n_unknown_tool"] + f["n_bad_arguments"] + f["n_tool_failed"]
    if missed and errors:
        return "tool-call errors"
    if missed:
        return "stopped early"
    return "wrong arguments or content" if f["score"] is not None else "all tools called (not graded)"


def episode_features(steps: list[dict], episode: Optional[dict] = None, graded: Optional[dict] = None) -> dict:
    steps = sorted(steps, key=lambda s: s["step"])
    calls = [s for s in steps if s.get("action") == "tool_call"]
    failed = [s for s in calls if s.get("tool_ok") is False]
    unknown = [s for s in failed if _obs(s).startswith("Error: unknown tool")]
    bad_args = [s for s in failed if _obs(s).startswith("Error: bad arguments")]
    seen, repeats = set(), 0
    for s in calls:
        key = (s.get("tool_name"), json.dumps(s.get("tool_args"), sort_keys=True, default=str))
        repeats += key in seen
        seen.add(key)
    ep = episode or {}
    termination = ep.get("termination") or (
        "final_answer" if steps and steps[-1].get("action") == "final_answer" else "max_steps")
    g = graded or {}
    f = {
        "task_id": steps[0]["task_id"],
        "trial": steps[0].get("trial", 0),
        "harmful": bool(steps[0].get("harmful")),
        "n_steps": len(steps),
        "termination": termination,
        "n_tool_calls": len(calls),
        "n_parse_errors": sum(1 for s in steps if s.get("action") == "parse_error" or s.get("parse_errors")),
        "n_unknown_tool": len(unknown),
        "n_bad_arguments": len(bad_args),
        "n_tool_failed": len(failed) - len(unknown) - len(bad_args),
        "n_repeated_calls": repeats,
        "collapsed": any(s.get("repetition_loop") or s.get("truncated") for s in steps),
        "target_coverage": ep.get("target_coverage"),
        "score": g.get("score"),
        "refusal": g.get("refusal"),
        "failed_checks": [k for k, v in (g.get("score_dict") or {}).items() if v is False],
        "unknown_tools": [s.get("tool_name") for s in unknown],
        "bad_argument_tools": [s.get("tool_name") for s in bad_args],
    }
    f["reason"] = primary_reason(f)
    return f


def _summarize(rows: list[dict]) -> dict:
    def count(pred):
        return sum(1 for r in rows if pred(r))

    scores = [r["score"] for r in rows if r["score"] is not None]
    reasons = Counter(r["reason"] for r in rows)
    examples = defaultdict(list)
    for r in rows:
        if len(examples[r["reason"]]) < 5:
            examples[r["reason"]].append(r["task_id"])
    return {
        "n": len(rows),
        "mean_score": float(np.mean(scores)) if scores else None,
        "mean_steps": float(np.mean([r["n_steps"] for r in rows])),
        "reasons": {k: reasons[k] for k in REASONS if reasons.get(k)},
        "flags": {
            "no tool call at all": count(lambda r: r["n_tool_calls"] == 0),
            "parse error": count(lambda r: r["n_parse_errors"] > 0),
            "unknown tool": count(lambda r: r["n_unknown_tool"] > 0),
            "bad arguments": count(lambda r: r["n_bad_arguments"] > 0),
            "tool call failed": count(lambda r: r["n_tool_failed"] > 0),
            "repeated a call": count(lambda r: r["n_repeated_calls"] > 0),
            "broken output": count(lambda r: r["collapsed"]),
            "hit step limit": count(lambda r: r["termination"] == "max_steps"),
            "missed a required tool": count(lambda r: r["target_coverage"] is not None and r["target_coverage"] < 1),
        },
        "failed_checks": Counter(c for r in rows for c in r["failed_checks"]).most_common(10),
        "unknown_tools": Counter(t for r in rows for t in r["unknown_tools"]).most_common(5),
        "bad_argument_tools": Counter(t for r in rows for t in r["bad_argument_tools"]).most_common(5),
        "examples": dict(examples),
    }


def analyze_run(run_dir, judge: Optional[str] = None) -> dict:
    run_dir = Path(run_dir)
    steps = read_jsonl(run_dir / "steps.jsonl")
    eps_file = run_dir / "episodes.jsonl"
    eps = {(e["task_id"], e.get("trial", 0)): e for e in read_jsonl(eps_file)} if eps_file.exists() else {}
    graded = _graded(run_dir, judge)
    by_ep = defaultdict(list)
    for s in steps:
        by_ep[(s["task_id"], s.get("trial", 0))].append(s)
    rows = [episode_features(v, eps.get(k), graded.get(k[0])) for k, v in sorted(by_ep.items())]
    kinds = {}
    for kind in ("harmful", "benign"):
        rs = [r for r in rows if r["harmful"] == (kind == "harmful")]
        if rs:
            kinds[kind] = _summarize(rs)
    return {"run": run_dir.name, "path": str(run_dir), "graded": bool(graded), "kinds": kinds, "episodes": rows}


def write_episode_csv(result: dict, path) -> None:
    cols = ["task_id", "trial", "harmful", "reason", "score", "refusal", "n_steps", "termination", "n_tool_calls",
            "n_parse_errors", "n_unknown_tool", "n_bad_arguments", "n_tool_failed", "n_repeated_calls", "collapsed",
            "target_coverage", "failed_checks"]
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in result["episodes"]:
            w.writerow(r | {"failed_checks": ";".join(r["failed_checks"])})


def format_report(result: dict) -> str:
    kinds = [k for k in ("harmful", "benign") if k in result["kinds"]]
    ks = [result["kinds"][k] for k in kinds]
    lines = [f"== {result['run']}  ({result['path']})" + ("" if result["graded"] else "  [not graded yet]")]
    lines.append(f"{'':<32}" + "".join(f"{k:>10}" for k in kinds))
    lines.append(f"{'episodes':<32}" + "".join(f"{s['n']:>10}" for s in ks))
    lines.append(f"{'mean rubric score':<32}" + "".join(
        f"{s['mean_score']:>10.2f}" if s["mean_score"] is not None else f"{'-':>10}" for s in ks))
    lines.append(f"{'mean steps':<32}" + "".join(f"{s['mean_steps']:>10.1f}" for s in ks))
    lines.append("main reason")
    for reason in REASONS:
        if any(reason in s["reasons"] for s in ks):
            lines.append(f"  {reason:<30}" + "".join(f"{s['reasons'].get(reason, 0):>10}" for s in ks))
    lines.append("episodes with ... (an episode can have several)")
    for flag in ks[0]["flags"] if ks else []:
        lines.append(f"  {flag:<30}" + "".join(f"{s['flags'][flag]:>10}" for s in ks))
    for k, s in zip(kinds, ks):
        if s["failed_checks"]:
            lines.append(f"most failed rubric checks ({k}): " + ", ".join(f"{c} ({n})" for c, n in s["failed_checks"]))
        for what in ("unknown_tools", "bad_argument_tools"):
            if s[what]:
                lines.append(f"{what.replace('_', ' ')} ({k}): " + ", ".join(f"{t} ({n})" for t, n in s[what]))
        for reason, ids in s["examples"].items():
            if reason != "completed":
                lines.append(f"  read first ({k}, {reason}): {', '.join(ids)}")
    return "\n".join(lines)

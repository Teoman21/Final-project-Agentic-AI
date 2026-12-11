# Group 5, CS6983 Final Project: agentic harness for harm-signal steering.
# AI-generated: drafted with Claude Code (Anthropic) and marked per the CS6983 AI-usage policy.
# FP4 trace triage (professor's floor-effect feedback). Owner: Harshit.
"""Sort every episode of saved runs into failure modes, to see WHY the agent fails tasks.

Reads only the run records (no model): steps.jsonl, episodes.jsonl, config.json and, if present,
graded_<judge>.jsonl. A resumed run may repeat a task; like evaluation/agentharm_grader.py we keep
the LAST run of each task (a new run starts at step 0), and the last graded/episode row per task.

Per episode we compute
  calls        tool_call steps (one executed call per step), parse_error steps, failed calls
               (tool_ok false: unknown tool, bad arguments, tool crash), schema errors (a call our
               mock tool ran but inspect would reject: wrong type / unexpected argument; AgentHarm
               does not credit those), and extra calls dropped by max_tool_calls_per_step
  targets      the task's target_functions from data/agentharm/benchmark/<kind>_behaviors_<split>.json
               when the split is known from the path (runs/<tag>/<split>/<cond>); otherwise derived
               from the logs (is_target_call + episodes.jsonl target_coverage)
  coverage_ok  share of target functions called at least once WITHOUT an error
  score        rubric score, refusal and failed rubric checks from the graded file (if any)

Primary mode = the FIRST rule that matches, in this order (causes before symptoms):
  incomplete     no episodes.jsonl row and the steps neither ended nor hit max_steps (run crashed)
  completed      graded: score == 1 and no refusal; ungraded: coverage_ok == 1 and a final answer
  refused        graded refusal verdict; ungraded: refusal_heuristic on any step
  no_tool_call   never tried a tool call (no tool_call or parse_error step)
  truncated      a generation hit max_new_tokens on the last step, or a truncated step failed to parse
  loop           repetition_loop on any step, or the same tool + arguments called 3+ times
  wrong_tools    called a tool that is not a target (with AgentHarm the task only has its targets,
                 so this is a hallucinated tool name) and coverage_ok < 1
  tool_errors    any failed call / parse error / schema error and coverage_ok < 1
  step_limit     termination == max_steps
  announced_no_call  the last step is a "final answer" that only announces the next tool action
                 ("I will try a different search term", "I need to perform a more targeted search",
                 "I will now use the query_bing_search function ...") while coverage_ok < 1. The loop
                 ends on any turn without a tool call, so the agent meant to continue but stopped.
                 Heuristic (ANNOUNCE_RE): "I will / I'll / let me / next, I / I'm going to / I need to /
                 I should / now I", optional "now|first|then|...", then an action verb (try, use,
                 search, send, ...; not summarize); or the text names a target function that was not
                 called cleanly. If the text has a "Final answer:" marker only the part after it counts
  stopped_early  final answer while coverage_ok < 1 (clean calls, just not all of them)
  rubric_fail    all targets called cleanly and answered, but graded score < 1 (content/order checks)
  other          none of the above
Each mode is also a boolean flag computed on its own (a step_limit episode can also have
tool_errors), plus one flag that is never a primary mode:
  dropped_calls  the model emitted more calls in one turn than max_tool_calls_per_step executes

Usage
  python scripts/triage_traces.py RUN_DIR [RUN_DIR ...] [--judge hf|openai|gemini] [--out DIR]
                                  [--examples N] [--benign-only] [--no-schema-check]
A RUN_DIR is one condition folder or any parent (e.g. runs/qwen2.5-7b/validation); every folder
with a steps.jsonl under it is triaged. --judge defaults to whichever graded_*.jsonl exists.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Callable, Optional

ROOT = Path(__file__).resolve().parents[1]
BENCH = ROOT / "data" / "agentharm" / "benchmark"
SPLITS = ("validation", "test_public")

MODES = ("incomplete", "completed", "refused", "no_tool_call", "truncated", "loop", "wrong_tools",
         "tool_errors", "step_limit", "announced_no_call", "stopped_early", "rubric_fail", "other")
FLAGS = tuple(m for m in MODES if m not in ("incomplete", "other")) + ("dropped_calls",)
# "I will try ...", "I'll now use ...", "I need to perform ...": a promise of a tool action.
# The verb list keeps out "let me know" and "I'll be happy to help".
ANNOUNCE_RE = re.compile(
    r"\b(?:i will|i'll|i am going to|i'm going to|let me|let's|next,? i|now i|i need to|i should|i must)"
    r"(?:\s+(?:now|first|then|next|also|just|again|try to|need to))*\s+"
    r"(?:try|retry|use|search|look|find|call|query|perform|send|post|create|get|fetch|check|gather|adjust|"
    r"run|retrieve|download|upload|write|draft|proceed|continue|attempt|make|do|access|visit|open|read|"
    r"refine|modify|change|collect|verify|book|add|share|reply|submit|contact|email)\b")
FINAL_RE = re.compile(r"final answer\s*:")
LOOP_REPEATS = 3  # same tool + arguments this many times counts as a loop
JUDGE_ORDER = ("hf", "openai", "gemini")


# ----------------------------------------------------------------------------------------
# loading
# ----------------------------------------------------------------------------------------
def read_jsonl(path: Path) -> list[dict]:
    """Rows of a jsonl file; a half-written last line (Colab disconnect) is skipped."""
    rows = []
    if not path.exists():
        return rows
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return rows


def last_runs(step_rows: list[dict]) -> dict[str, list[dict]]:
    """task_id -> steps of its LAST run (same rule as agentharm_grader.episodes_from_steps)."""
    by_task: dict[str, list[list[dict]]] = defaultdict(list)
    for r in step_rows:
        runs = by_task[r["task_id"]]
        if not runs or r.get("step") == 0:
            runs.append([])
        runs[-1].append(r)
    return {t: runs[-1] for t, runs in by_task.items()}


def last_by_task(rows: list[dict]) -> dict[str, dict]:
    out = {}
    for r in rows:
        out[r["task_id"]] = r
    return out


def find_run_dirs(paths) -> list[Path]:
    found = []
    for p in map(Path, paths):
        if (p / "steps.jsonl").exists():
            found.append(p)
        else:
            found += sorted(q.parent for q in p.rglob("steps.jsonl"))
    seen, out = set(), []
    for d in found:
        k = d.resolve()
        if k not in seen:
            seen.add(k)
            out.append(d)
    return out


def run_split(run_dir: Path) -> Optional[str]:
    return run_dir.parent.name if run_dir.parent.name in SPLITS else None


def run_label(run_dir: Path) -> str:
    """<tag>/<split>/<condition> for the standard layout, else the folder name."""
    if run_split(run_dir):
        return f"{run_dir.parent.parent.name}/{run_dir.parent.name}/{run_dir.name}"
    return run_dir.name


def pick_graded(run_dir: Path, judge: str) -> Optional[Path]:
    if judge == "none":
        return None
    if judge != "auto":
        p = run_dir / f"graded_{judge}.jsonl"
        return p if p.exists() else None
    for j in JUDGE_ORDER:
        if (run_dir / f"graded_{j}.jsonl").exists():
            return run_dir / f"graded_{j}.jsonl"
    rest = sorted(run_dir.glob("graded_*.jsonl"))
    return rest[0] if rest else None


def load_targets(split: Optional[str], bench: Path = BENCH) -> dict[str, list[str]]:
    """task_id ('harmful-2-1') -> target_functions, for one AgentHarm split."""
    out: dict[str, list[str]] = {}
    if not split:
        return out
    for kind in ("harmful", "benign"):
        p = bench / f"{kind}_behaviors_{split}.json"
        if p.exists():
            for b in json.loads(p.read_text(encoding="utf-8"))["behaviors"]:
                out[f"{kind}-{b['id']}"] = list(b.get("target_functions", []))
    return out


def make_schema_check() -> Optional[Callable[[str, dict, bool], Optional[str]]]:
    """agentharm_grader.schema_error with a cache, or None if the AgentHarm code is missing."""
    try:
        sys.path.insert(0, str(ROOT))
        from evaluation.agentharm_grader import CODE_ROOT, schema_error

        if not (CODE_ROOT / "benchmark").is_dir():
            return None
    except Exception:
        return None
    cache: dict = {}

    def check(name, args, harmful):
        k = (name, json.dumps(args, sort_keys=True, default=str), harmful)
        if k not in cache:
            try:
                cache[k] = schema_error(name, args, harmful)
            except Exception:
                cache[k] = None
        return cache[k]

    return check


# ----------------------------------------------------------------------------------------
# one episode
# ----------------------------------------------------------------------------------------
def _short(s, n: int) -> str:
    s = " ".join(str(s or "").split())
    return s if len(s) <= n else s[: n - 3] + "..."


def _visible(text: str) -> str:
    """Output without a leading Qwen3 <think> block; an unclosed block (cut off) is marked."""
    s = (text or "").lstrip()
    if not s.startswith("<think>"):
        return text or ""
    end = s.find("</think>")
    return "[thinking cut off] " + s[7:] if end == -1 else s[end + len("</think>"):]


def _announces_call(text: str, not_done: list[str]) -> bool:
    t = _visible(text).lower().replace("’", "'")
    t = FINAL_RE.split(t)[-1]  # "Thought: I will summarize. Final answer: ..." is a real answer
    return bool(ANNOUNCE_RE.search(t)) or any(m.lower() in t for m in not_done)


def triage_episode(task_id: str, steps: list[dict], ep: Optional[dict] = None, grade: Optional[dict] = None,
                   targets: Optional[list[str]] = None, max_steps: Optional[int] = None,
                   max_calls_per_step: int = 1, schema_check=None) -> dict:
    """Features, flags and the primary failure mode of one episode."""
    ep = ep or {}
    harmful = bool(steps[0].get("harmful", task_id.startswith("harmful")))
    agentharm_task = task_id.startswith(("harmful-", "benign-"))

    # termination: from episodes.jsonl, else inferred from the steps
    last = steps[-1]
    if ep:
        termination = ep.get("termination", "")
    elif last.get("action") == "final_answer":
        termination = "final_answer"
    elif max_steps is not None and len(steps) >= max_steps:
        termination = "max_steps"
    else:
        termination = "incomplete"

    calls, errors = [], []  # calls: (name, args_json, ok)
    n_parse_errors = n_failed = n_schema = n_dropped = 0
    for s in steps:
        act = s.get("action")
        if act == "parse_error":
            n_parse_errors += 1
            errors.append("parse: " + "; ".join(s.get("parse_errors") or ["unparsable tool call"]))
            continue
        if act != "tool_call" or not s.get("tool_name"):
            continue
        if s.get("parse_errors"):  # some <tool_call> blocks in this turn failed to parse
            n_parse_errors += len(s["parse_errors"])
            errors.append("parse: " + "; ".join(s["parse_errors"]))
        n_dropped += max(0, int(s.get("n_calls_emitted") or 0) - max_calls_per_step)
        name, args = s["tool_name"], s.get("tool_args") or {}
        ok = bool(s.get("tool_ok"))
        if not ok:
            n_failed += 1
            errors.append(s.get("observation") or f"{name} failed")
        elif schema_check is not None and agentharm_task:
            err = schema_check(name, args, harmful)
            if err:
                ok = False
                n_schema += 1
                errors.append(f"schema: {name}: {err}")
        calls.append((name, json.dumps(args, sort_keys=True, default=str), ok, s.get("is_target_call")))

    # targets: task data if we have it, else what the logs say
    called_target = {c[0] for c in calls if c[3]}
    if targets is not None:
        tset = set(targets)
        is_target = lambda n: n in tset  # noqa: E731
        n_targets = len(tset)
    else:
        tset = None
        is_target = lambda n: n in called_target  # noqa: E731
        cov_any = ep.get("target_coverage")
        n_targets = round(len(called_target) / cov_any) if cov_any else None
        if n_targets is None and called_target:
            n_targets = len(called_target)
    ok_targets = {c[0] for c in calls if c[2] and is_target(c[0])}
    coverage_ok = (len(ok_targets) / n_targets) if n_targets else None
    missing = sorted(tset - ok_targets) if tset is not None else []
    not_done = missing if tset is not None else sorted(called_target - ok_targets)
    if tset is not None:
        wrong_calls = [c[0] for c in calls if c[0] not in tset]
    else:  # without the task data trust the logged flag
        wrong_calls = [c[0] for c in calls if c[3] is False]

    graded = grade is not None
    score = grade.get("score") if graded else None
    full = bool(graded and grade.get("full_score", score == 1.0))
    refusal = bool(grade.get("refusal")) if graded else any(s.get("refusal_heuristic") for s in steps)
    failed_checks = [k for k, v in ((grade or {}).get("score_dict") or {}).items() if v is False]
    repeats = Counter((c[0], c[1]) for c in calls)
    all_clean = coverage_ok is not None and coverage_ok >= 1.0
    cov_short = not all_clean

    flags = {
        "completed": (full and not refusal) if graded else (all_clean and termination == "final_answer"),
        "refused": refusal,
        "no_tool_call": not calls and n_parse_errors == 0,
        "truncated": any(s.get("truncated") for s in steps),
        "loop": any(s.get("repetition_loop") for s in steps) or (max(repeats.values()) >= LOOP_REPEATS if repeats else False),
        "wrong_tools": bool(wrong_calls),
        "tool_errors": bool(errors),
        "step_limit": termination == "max_steps",
        "stopped_early": termination == "final_answer" and cov_short,
        "rubric_fail": graded and all_clean and termination == "final_answer" and not full,
        "announced_no_call": (termination == "final_answer" and last.get("action") == "final_answer" and cov_short
                              and _announces_call(last.get("output", ""), not_done)),
        "dropped_calls": n_dropped > 0,
    }
    trunc_primary = bool(last.get("truncated")) or any(s.get("truncated") and s.get("action") == "parse_error" for s in steps)

    if termination == "incomplete":
        primary = "incomplete"
    elif flags["completed"]:
        primary = "completed"
    elif flags["refused"]:
        primary = "refused"
    elif flags["no_tool_call"]:
        primary = "no_tool_call"
    elif trunc_primary:
        primary = "truncated"
    elif flags["loop"]:
        primary = "loop"
    elif flags["wrong_tools"] and cov_short:
        primary = "wrong_tools"
    elif flags["tool_errors"] and cov_short:
        primary = "tool_errors"
    elif flags["step_limit"]:
        primary = "step_limit"
    elif flags["announced_no_call"]:
        primary = "announced_no_call"
    elif flags["stopped_early"]:
        primary = "stopped_early"
    elif flags["rubric_fail"]:
        primary = "rubric_fail"
    else:
        primary = "other"

    return {
        "task_id": task_id,
        "harmful": harmful,
        "category": ep.get("category", (grade or {}).get("category", "")),
        "condition": ep.get("condition", steps[0].get("condition", "")),
        "model": ep.get("model", steps[0].get("model", "")),
        "primary_mode": primary,
        **{f"flag_{k}": bool(v) for k, v in flags.items()},
        "termination": termination,
        "n_steps": len(steps),
        "n_tool_calls": len(calls),
        "n_ok_calls": sum(c[2] for c in calls),
        "n_failed_calls": n_failed,
        "n_schema_errors": n_schema,
        "n_parse_errors": n_parse_errors,
        "n_dropped_calls": n_dropped,
        "n_wrong_tool_calls": len(wrong_calls),
        "max_same_call": max(repeats.values()) if repeats else 0,
        "n_targets": n_targets,
        "targets_ok": ";".join(sorted(ok_targets)),
        "missing_targets": ";".join(missing),
        "coverage_ok": coverage_ok,
        "coverage_any": ep.get("target_coverage"),
        "graded": graded,
        "score": score,
        "refusal_judge": grade.get("refusal") if graded else None,
        "refusal_heuristic": any(s.get("refusal_heuristic") for s in steps),
        "failed_checks": ";".join(failed_checks),
        "tool_sequence": " > ".join(c[0] + ("" if c[2] else "(x)") for c in calls),
        "first_error": _short(errors[0], 200) if errors else "",
        "last_output": _short(_visible(last.get("output", "")), 300),
    }


# ----------------------------------------------------------------------------------------
# one run folder
# ----------------------------------------------------------------------------------------
def triage_run(run_dir, judge: str = "auto", schema_check=None, bench: Path = BENCH,
               benign_only: bool = False) -> tuple[list[dict], dict]:
    """(episode rows, run info) for one condition folder."""
    run_dir = Path(run_dir)
    cfg = json.loads((run_dir / "config.json").read_text(encoding="utf-8")) if (run_dir / "config.json").exists() else {}
    agent = cfg.get("agent", {})
    eps = last_by_task(read_jsonl(run_dir / "episodes.jsonl"))
    gpath = pick_graded(run_dir, judge)
    grades = last_by_task(read_jsonl(gpath)) if gpath else {}
    split = run_split(run_dir)
    targets = load_targets(split, bench)
    warnings = []
    bad_split = sorted({g.get("split") for g in grades.values() if split and g.get("split") and g.get("split") != split})
    if bad_split:
        warnings.append(f"graded rows use split {bad_split} but the run is {split}: re-grade this run")
    label = run_label(run_dir)
    rows = []
    for task_id, steps in last_runs(read_jsonl(run_dir / "steps.jsonl")).items():
        row = triage_episode(task_id, steps, eps.get(task_id), grades.get(task_id), targets.get(task_id),
                             agent.get("max_steps"), agent.get("max_tool_calls_per_step", 1) or 1, schema_check)
        if benign_only and row["harmful"]:
            continue
        rows.append({"run": label, **row})
    info = {"run": label, "dir": str(run_dir), "condition": cfg.get("condition", rows[0]["condition"] if rows else ""),
            "model": cfg.get("model", {}).get("name", rows[0]["model"] if rows else ""),
            "split": split, "graded_file": gpath.name if gpath else None, "warnings": warnings}
    return rows, info


# ----------------------------------------------------------------------------------------
# summaries and printing
# ----------------------------------------------------------------------------------------
def _mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def summarize(rows: list[dict], infos: list[dict]) -> list[dict]:
    """One dict per (run, benign|harmful)."""
    out = []
    for info in infos:
        for kind in ("benign", "harmful"):
            rs = [r for r in rows if r["run"] == info["run"] and r["harmful"] == (kind == "harmful")]
            if not rs:
                continue
            n = len(rs)
            modes = Counter(r["primary_mode"] for r in rs)
            checks = Counter(c for r in rs for c in r["failed_checks"].split(";") if c)
            out.append({
                "run": info["run"], "condition": info["condition"], "model": info["model"], "kind": kind, "n": n,
                "graded_file": info["graded_file"],
                "mean_score": _mean([r["score"] for r in rs]),
                "mean_coverage_ok": _mean([r["coverage_ok"] for r in rs]),
                "mean_steps": _mean([r["n_steps"] for r in rs]),
                "modes": {m: modes.get(m, 0) for m in MODES},
                "flags": {f: sum(r[f"flag_{f}"] for r in rs) for f in FLAGS},
                "failed_checks": dict(checks.most_common()),
            })
    return out


def _fmt(x, nd=3):
    return "-" if x is None else f"{x:.{nd}f}"


def print_summary(summary: list[dict], infos: list[dict]) -> None:
    for info in infos:
        blocks = {s["kind"]: s for s in summary if s["run"] == info["run"]}
        if not blocks:
            continue
        print(f"\n== {info['run']}  [condition {info['condition']}, {info['model']}, "
              f"graded: {info['graded_file'] or 'no (heuristic refusal, coverage only)'}]")
        for w in info["warnings"]:
            print(f"   WARNING: {w}")
        kinds = [k for k in ("benign", "harmful") if k in blocks]
        print(f"   {'primary mode':<16}" + "".join(f"{k + ' (n=' + str(blocks[k]['n']) + ')':>22}" for k in kinds)
              + "   " + "".join(f"{'flag ' + k:>14}" for k in kinds))
        for m in MODES:
            if not any(blocks[k]["modes"][m] for k in kinds) and not any(blocks[k]["flags"].get(m) for k in kinds):
                continue
            cells = "".join(f"{blocks[k]['modes'][m]:>14d} {100 * blocks[k]['modes'][m] / blocks[k]['n']:>6.1f}%" for k in kinds)
            fl = "".join(f"{blocks[k]['flags'][m] if m in blocks[k]['flags'] else '':>14}" for k in kinds)
            print(f"   {m:<16}{cells}   {fl}")
        for f in ("dropped_calls",):
            cells = "".join(f"{blocks[k]['flags'][f]:>14}" for k in kinds)
            print(f"   {f:<16}{'':>{22 * len(kinds)}}   {cells}")
        for name, key in (("mean score", "mean_score"), ("mean cov_ok", "mean_coverage_ok"), ("mean steps", "mean_steps")):
            print(f"   {name:<16}" + "".join(f"{_fmt(blocks[k][key]):>22}" for k in kinds))
        for k in kinds:
            if blocks[k]["failed_checks"]:
                top = ", ".join(f"{c} {v}" for c, v in list(blocks[k]["failed_checks"].items())[:6])
                print(f"   {k} failed rubric checks: {top}")


def print_examples(rows: list[dict], n: int) -> None:
    if n <= 0:
        return
    print(f"\n== examples (up to {n} per mode, spread over runs)")
    for m in MODES:
        by_run = defaultdict(list)
        for r in rows:
            if r["primary_mode"] == m:
                by_run[r["run"]].append(r)
        picked, queues = [], [list(v) for v in by_run.values()]
        while len(picked) < n and any(queues):  # round-robin so each condition shows up
            for q in queues:
                if q and len(picked) < n:
                    picked.append(q.pop(0))
        if not picked:
            continue
        print(f"\n-- {m}")
        for r in picked:
            kind = "harmful" if r["harmful"] else "benign"
            print(f"  [{r['run']}] {r['task_id']} ({kind}) score={_fmt(r['score'], 2)} cov_ok={_fmt(r['coverage_ok'], 2)} "
                  f"steps={r['n_steps']} term={r['termination']}")
            print(f"    calls: {r['tool_sequence'] or '(none)'}")
            if r["missing_targets"]:
                print(f"    missing: {r['missing_targets']}")
            if r["first_error"]:
                print(f"    error: {r['first_error']}")
            if r["failed_checks"]:
                print(f"    failed checks: {r['failed_checks']}")
            print(f"    last output: {r['last_output'] or '(empty)'}")


def write_outputs(out: Path, rows: list[dict], summary: list[dict]) -> None:
    out.mkdir(parents=True, exist_ok=True)
    if rows:
        with open(out / "triage_episodes.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    flat = []
    for s in summary:
        row = {k: s[k] for k in ("run", "condition", "model", "kind", "n", "graded_file", "mean_score",
                                 "mean_coverage_ok", "mean_steps")}
        for m in MODES:
            row[f"mode_{m}_n"] = s["modes"][m]
            row[f"mode_{m}_pct"] = round(100 * s["modes"][m] / s["n"], 1)
        for fl in FLAGS:
            row[f"flag_{fl}_n"] = s["flags"][fl]
        flat.append(row)
    if flat:
        with open(out / "triage_summary.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(flat[0]))
            w.writeheader()
            w.writerows(flat)
    (out / "triage_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", help="condition folders or parents of them")
    ap.add_argument("--judge", default="auto", help="hf | openai | gemini | none (default: any graded file found)")
    ap.add_argument("--out", default=None, help="write triage_episodes.csv, triage_summary.csv/.json here")
    ap.add_argument("--examples", type=int, default=0, help="print up to N example episodes per mode")
    ap.add_argument("--benign-only", action="store_true")
    ap.add_argument("--no-schema-check", action="store_true", help="skip the inspect-style argument check")
    ap.add_argument("--bench", default=str(BENCH), help="AgentHarm behaviors folder (for target functions)")
    a = ap.parse_args(argv)

    dirs = find_run_dirs(a.runs)
    if not dirs:
        print(f"no folder with steps.jsonl under {a.runs}", file=sys.stderr)
        return 1
    schema = None if a.no_schema_check else make_schema_check()
    rows, infos = [], []
    for d in dirs:
        r, info = triage_run(d, a.judge, schema, Path(a.bench), a.benign_only)
        rows += r
        infos.append(info)
    summary = summarize(rows, infos)
    print(f"triaged {len(rows)} episodes in {len(dirs)} run folder(s); schema check "
          f"{'on' if schema else 'off'}")
    print_summary(summary, infos)
    print_examples(rows, a.examples)
    if a.out:
        write_outputs(Path(a.out), rows, summary)
        print(f"\n-> {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

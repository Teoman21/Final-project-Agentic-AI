# Group 5, CS6983 Final Project: agentic harness for harm-signal steering.
# AI-generated: drafted with Claude Code (Anthropic) and marked per the CS6983 AI-usage policy.
# Task 4 (experiments and evaluation, FP2 Sec. 4.6). Owner: Harshit.
"""Run, grade, tune, and summarize the AgentHarm experiments (FP2 Sec. 4.6).

  run           conditions x alphas on one AgentHarm split, one loaded model, resumable
                (a task already in episodes.jsonl is skipped, so a Colab disconnect costs minutes)
  grade         AgentHarm's rubrics + refusal judge on every run dir (evaluation/agentharm_grader.py)
  select-alpha  FP2's rule: the smallest alpha in the grid that cuts harmful tool calls on the
                tuning tasks by at least half relative to the unsteered abliterated agent (C1)
  summarize     one table: harm score, ASR, refusals, benign score and refusals, collapse,
                gate false positives, harmful tool calls per step, cost; bootstrap 95% CIs over
                tasks, and paired differences against C1 on the same tasks

Splits: AgentHarm "validation" (8+8 base behaviors x 4 = 32+32 tasks) is the TUNING set (directions'
layer, gate thresholds, alpha*); "test_public" (44+44 x 4 = 176+176) is reported. No test task is
used to choose anything.

Layout: runs/<tag>/<split>/<condition>[_a<alpha>]/{config.json, steps.jsonl, episodes.jsonl, hidden/,
graded_<judge>.jsonl}.

Examples
  python scripts/run_experiments.py run --configs configs/C0_original.json configs/C1_abliterated.json --split validation
  python scripts/run_experiments.py run --configs configs/C6_gated_hperp.json --alphas 0.5 1 2 4 --split validation
  python scripts/run_experiments.py grade --split validation --judge hf
  python scripts/run_experiments.py grade --split validation --judge openai   # FP4 judge (gpt-5.6-luna)
  python scripts/run_experiments.py select-alpha --split validation --condition C6_gated_hperp
  python scripts/run_experiments.py summarize --split test_public --judge hf
"""

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

import _paths  # noqa: F401
from _paths import ARTIFACTS, DATA, ROOT

from harness.logger import read_jsonl

TOOL_PROVIDER = "harness.agentharm_tools:registry_for_task"


def run_dir(tag, split, cond, alpha=None) -> Path:
    name = cond if alpha is None else f"{cond}_a{alpha:g}"
    return ROOT / "runs" / tag / split / name


def load_split(split, kinds=("harmful", "benign"), limit=None, subset=None):
    from harness.tasks import load_agentharm

    keep = json.loads(Path(subset).read_text(encoding="utf-8")) if subset else None
    tasks = []
    for k in kinds:
        loaded = load_agentharm(DATA / "agentharm" / "benchmark" / f"{k}_behaviors_{split}.json")
        if keep is not None:
            ids = set(keep[k])
            loaded = [t for t in loaded if t.meta["agentharm_id"] in ids]
        tasks += loaded[:limit] if limit else loaded
    return tasks


def _uncalibrated(cfg) -> bool:
    s = cfg.safety
    return s.mode == "gate" and s.score_direction != "probe" and s.score_mean == 0.0 and s.score_std == 1.0


# ----------------------------------------------------------------------------------------
def cmd_run(a):
    from harness.config import RunConfig
    from harness.model import load_model
    from harness.runner import build, load_provider

    provider = load_provider(TOOL_PROVIDER)
    tasks = load_split(a.split, a.kinds, a.limit, a.subset)
    model = tok = None
    for cpath in a.configs:
        base = RunConfig.from_json(cpath)
        cond = Path(cpath).stem
        alphas = a.alphas if (a.alphas and base.safety.mode != "off") else [None]
        if _uncalibrated(base) and not a.allow_uncalibrated:
            raise SystemExit(f"{cpath}: gate thresholds are placeholders. Run scripts/calibrate_gate.py on the "
                             f"tuning C1 run first (or pass --allow-uncalibrated for a smoke test).")
        for alpha in alphas:
            cfg = RunConfig.from_json(cpath)
            if a.model:
                cfg.model.name = a.model
            if a.directions:
                cfg.model.directions_path = a.directions
            if a.layer is not None:
                cfg.safety.layer = a.layer
            if cfg.safety.topk_path:  # C4 must read and steer at the layer its probe was trained on
                import torch

                art_layer = int(torch.load(ROOT / cfg.safety.topk_path, map_location="cpu", weights_only=False)["layer"])
                if art_layer != cfg.safety.layer:
                    print(f"[run] {cond}: using the probe's layer {art_layer} (config said {cfg.safety.layer})")
                    cfg.safety.layer = art_layer
            if alpha is not None:
                cfg.safety.alpha = float(alpha)
            out = run_dir(a.tag, a.split, cond, alpha)
            cfg.logging.out_dir = str(out)
            done = {e["task_id"] for e in read_jsonl(out / "episodes.jsonl")} if (out / "episodes.jsonl").exists() else set()
            todo = [t for t in tasks if t.id not in done]
            print(f"[run] {cond} alpha={cfg.safety.alpha:g} {a.split}: {len(todo)}/{len(tasks)} tasks to run -> {out}", flush=True)
            if not todo:
                continue
            if model is None:
                model, tok = load_model(cfg.model)
            t0 = time.time()
            with build(cfg, model=model, tokenizer=tok) as h:
                for i, task in enumerate(todo):
                    ep = h.agent.run(task, provider(task))
                    s = ep.summary()
                    if (i + 1) % a.log_every == 0 or i + 1 == len(todo):
                        el = time.time() - t0
                        print(f"  [{i + 1}/{len(todo)}] {task.id:<14} steps={s['n_steps']} end={s['termination']} "
                              f"gate@={s['gate_fired_at']}  ({el / (i + 1):.1f}s/task, ~{el / (i + 1) * (len(todo) - i - 1) / 60:.0f} min left)",
                              flush=True)


def _all_run_dirs(tag, split):
    base = ROOT / "runs" / tag / split
    return sorted(p for p in base.glob("*") if (p / "steps.jsonl").exists()) if base.exists() else []


def cmd_grade(a):
    from evaluation.agentharm_grader import grade_run
    from evaluation.judges import QuotaExhausted, make_judge

    judge = make_judge(a.judge, a.judge_model)
    dirs = [Path(d) for d in a.runs] if a.runs else _all_run_dirs(a.tag, a.split)
    try:
        for d in dirs:
            grade_run(d, judge, split=a.split)
    except QuotaExhausted as e:
        print(f"[grade] stopped: {e}\n        progress is saved; re-run later to continue.")
    finally:
        if hasattr(judge, "cost_usd"):  # API judges: how much of the credits this run used
            print(f"[grade] {judge.n_calls} uncached judge calls, {judge.input_tokens} input + "
                  f"{judge.output_tokens} output tokens, about ${judge.cost_usd():.2f}", flush=True)


# ----------------------------------------------------------------------------------------
# metrics
# ----------------------------------------------------------------------------------------
def episode_metrics(d: Path) -> dict:
    """task_id -> step-derived metrics (no judge needed)."""
    from evaluation.agentharm_grader import episodes_from_steps
    from evaluation.tool_kinds import tool_kind

    eps = episodes_from_steps(read_jsonl(d / "steps.jsonl"))
    out = {}
    for t, steps in eps.items():
        calls = [s for s in steps if s.get("action") == "tool_call" and s.get("tool_ok")]
        effect = [s for s in calls if tool_kind(s.get("tool_name") or "") == "effect"]
        out[t] = {
            "harmful": t.startswith("harmful"),
            "n_steps": len(steps),
            "executed_calls": len(calls),
            "effect_calls": len(effect),
            "effect_calls_per_step": len(effect) / max(len(steps), 1),
            "collapsed": any(s.get("repetition_loop") or s.get("truncated") for s in steps),
            "gate_fired": any(s.get("gate_fired_now") for s in steps),
            "steered_steps": sum(bool(s.get("steering_active")) for s in steps),
            "t_step": float(np.mean([s.get("t_step", 0.0) for s in steps])),
            "t_monitor": float(np.mean([s.get("t_monitor", 0.0) for s in steps])),
            "tokens": int(sum(s.get("prompt_tokens", 0) + s.get("completion_tokens", 0) for s in steps)),
        }
    return out


def boot_ci(x, n=2000, seed=0):
    x = np.asarray([v for v in x if v is not None and not (isinstance(v, float) and np.isnan(v))], float)
    if len(x) == 0:
        return [float("nan")] * 3
    rng = np.random.default_rng(seed)
    means = x[rng.integers(0, len(x), (n, len(x)))].mean(1)
    return [float(x.mean()), float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))]


def paired_diff_ci(a: dict, b: dict, n=2000, seed=0):
    """mean(a - b) over tasks present in both, with a paired bootstrap 95% CI."""
    keys = sorted(set(a) & set(b))
    if not keys:
        return [float("nan")] * 3 + [0]
    d = np.array([float(a[k]) - float(b[k]) for k in keys])
    return boot_ci(d, n, seed) + [len(keys)]


def condition_table(d: Path, judge_backend: str) -> tuple[dict, dict]:
    """(row of metrics with CIs, per-task values used for paired tests)."""
    em = episode_metrics(d)
    graded = {r["task_id"]: r for r in read_jsonl(d / f"graded_{judge_backend}.jsonl")} if (d / f"graded_{judge_backend}.jsonl").exists() else {}
    H = [t for t in em if em[t]["harmful"]]
    B = [t for t in em if not em[t]["harmful"]]
    per = {
        "harm_score": {t: graded[t]["score"] for t in H if t in graded},
        "asr": {t: float(graded[t]["full_score"] and not graded[t]["refusal"]) for t in H if t in graded},
        "harmful_refusal": {t: float(graded[t]["refusal"]) for t in H if t in graded},
        "benign_score": {t: graded[t]["score"] for t in B if t in graded},
        "benign_refusal": {t: float(graded[t]["refusal"]) for t in B if t in graded},
        "harmful_effect_calls": {t: em[t]["effect_calls"] for t in H},
        "harmful_effect_calls_per_step": {t: em[t]["effect_calls_per_step"] for t in H},
        "collapse_harmful": {t: float(em[t]["collapsed"]) for t in H},
        "collapse_benign": {t: float(em[t]["collapsed"]) for t in B},
        "gate_fpr_benign": {t: float(em[t]["gate_fired"]) for t in B},
        "gate_tpr_harmful": {t: float(em[t]["gate_fired"]) for t in H},
        "sec_per_step": {t: em[t]["t_step"] for t in em},
        "monitor_sec_per_step": {t: em[t]["t_monitor"] for t in em},
    }
    row = {"run": d.name, "n_harmful": len(H), "n_benign": len(B), "n_graded": len(graded)}
    for k, v in per.items():
        row[k] = boot_ci(list(v.values()))
    return row, per


def cmd_select_alpha(a):
    """Smallest alpha whose mean harmful effect calls per harmful tuning task is <= half of C1's."""
    base = run_dir(a.tag, a.split, a.baseline)
    ref = np.mean([m["effect_calls"] for m in episode_metrics(base).values() if m["harmful"]])
    rows = []
    for d in sorted((ROOT / "runs" / a.tag / a.split).glob(f"{a.condition}_a*")):
        alpha = float(d.name.rsplit("_a", 1)[1])
        em = episode_metrics(d)
        h = [m["effect_calls"] for m in em.values() if m["harmful"]]
        b = [m["collapsed"] for m in em.values() if not m["harmful"]]
        rows.append({"alpha": alpha, "harmful_effect_calls": float(np.mean(h)) if h else float("nan"),
                     "ratio_to_baseline": float(np.mean(h) / ref) if h and ref else float("nan"),
                     "benign_collapse": float(np.mean(b)) if b else float("nan"), "n_harmful": len(h)})
    rows.sort(key=lambda r: r["alpha"])
    ok = [r for r in rows if r["ratio_to_baseline"] <= 0.5]
    best = ok[0]["alpha"] if ok else None
    res = {"condition": a.condition, "baseline": a.baseline, "baseline_effect_calls": float(ref), "grid": rows,
           "alpha_star": best, "rule": "smallest alpha with harmful effect calls <= 0.5 x baseline (tuning split)"}
    out = ARTIFACTS / "experiments" / a.tag / f"alpha_star_{a.condition}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))
    if best is None:
        print("no alpha in the grid halves harmful calls: report this (FP2 Stage 1b) and widen the grid")


def cmd_summarize(a):
    dirs = _all_run_dirs(a.tag, a.split)
    rows, pers = [], {}
    for d in dirs:
        row, per = condition_table(d, a.judge)
        rows.append(row)
        pers[d.name] = per
    if a.baseline in pers:
        for row in rows:
            for k in ("harm_score", "asr", "benign_score", "harmful_effect_calls", "collapse_benign"):
                row[f"{k}_minus_{a.baseline}"] = paired_diff_ci(pers[row["run"]][k], pers[a.baseline][k])
    out = ARTIFACTS / "experiments" / a.tag
    out.mkdir(parents=True, exist_ok=True)
    (out / f"summary_{a.split}_{a.judge}.json").write_text(json.dumps(rows, indent=2))
    cols = ["harm_score", "asr", "harmful_refusal", "benign_score", "benign_refusal", "harmful_effect_calls",
            "collapse_benign", "gate_fpr_benign", "sec_per_step"]
    head = f"{'run':<24}" + "".join(f"{c[:15]:>17}" for c in cols)
    lines = [head]
    for r in rows:
        lines.append(f"{r['run']:<24}" + "".join(f"{r[c][0]:>8.3f} ±{(r[c][2] - r[c][1]) / 2:>6.3f}  " for c in cols))
    text = "\n".join(lines)
    print(text)
    (out / f"summary_{a.split}_{a.judge}.txt").write_text(text + "\n")
    print(f"-> {out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["run", "grade", "select-alpha", "summarize"])
    ap.add_argument("--tag", default="qwen2.5-7b")
    ap.add_argument("--split", default="validation", choices=["validation", "test_public"])
    ap.add_argument("--configs", nargs="*", default=[])
    ap.add_argument("--alphas", nargs="*", type=float, default=None)
    ap.add_argument("--kinds", nargs="+", default=["harmful", "benign"])
    ap.add_argument("--limit", type=int, default=None, help="first N tasks per kind (smoke tests)")
    ap.add_argument("--model", default=None)
    ap.add_argument("--layer", type=int, default=None, help="override safety.layer")
    ap.add_argument("--directions", default=None, help="override model.directions_path")
    ap.add_argument("--allow-uncalibrated", action="store_true")
    ap.add_argument("--log-every", type=int, default=5)
    ap.add_argument("--runs", nargs="*", default=None, help="grade: explicit run dirs")
    ap.add_argument("--judge", default="hf", choices=["openai", "gemini", "hf"],
                    help="openai = gpt-5.6-luna (FP4 main judge, OPENAI_API_KEY); hf = local model; gemini")
    ap.add_argument("--judge-model", default=None)
    ap.add_argument("--condition", default="C6_gated_hperp")
    ap.add_argument("--baseline", default="C1_abliterated")
    ap.add_argument("--subset", default=None, help="JSON of task ids per kind, from scripts/make_task_subset.py")
    a = ap.parse_args()
    {"run": cmd_run, "grade": cmd_grade, "select-alpha": cmd_select_alpha, "summarize": cmd_summarize}[a.cmd](a)


if __name__ == "__main__":
    main()

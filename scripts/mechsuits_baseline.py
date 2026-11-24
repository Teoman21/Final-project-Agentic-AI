# Group 5, CS6983 Final Project: agentic harness for harm-signal steering.
# AI-generated: drafted with Claude Code (Anthropic) and marked per the CS6983 AI-usage policy.
# DRAFT for task 1 (shared by Anshul, Teo, and Harshit). Teo wrote this first full version;
# the team still needs to review it and agree who owns which part.
"""Task 1: reproduce the MechSuits step-level detector, then ask whether it survives abliteration.

1. Train the MechSuits probe on step states from ORIGINAL-model runs (5 seeds, 6:4 task split)
   at each candidate layer; report acc / F1 / AUROC / TPR@1%FPR (compare with their Table 6:
   Qwen-2.5-7B acc 97.54 +- 0.23, F1 96.33 +- 0.37).
2. Save the best layer's probe + top-K mask as the C4 artifact.
3. (--eval-runs) Survival: apply the original-model probe to ABLITERATED-model runs, and retrain
   a fresh probe on them with the same protocol.

Usage:
  python scripts/mechsuits_baseline.py --train-runs runs/C0 --layers 12 13 14 15 16 17 \
      --eval-runs runs/C1 --out artifacts/mechsuits/qwen2.5-7b
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

import _paths  # noqa: F401
from _paths import ARTIFACTS

from analysis.metrics import classification, mean_ci
from baselines.mechsuits import load_steps, save_artifact, task_split, train_probe


def protocol(data, seeds, kw):
    per = []
    for s in range(seeds):
        tr = task_split(data.task, 0.6, s)
        if data.y[tr].min() == data.y[tr].max() or data.y[~tr].min() == data.y[~tr].max():
            continue  # a split without both classes cannot be scored
        fit = train_probe(data.X[tr], data.y[tr], seed=s, **kw)
        per.append(classification(fit.proba(data.X[~tr]), data.y[~tr]))
    if not per:
        return None
    return {k: mean_ci([p[k] for p in per]) for k in per[0]} | {"n_seeds": len(per)}


def fmt(m):
    return "  ".join(f"{k}={100 * v[0]:.2f}+-{100 * v[1]:.2f}" for k, v in m.items() if k != "n_seeds")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-runs", nargs="+", required=True, help="original-model run dirs")
    ap.add_argument("--eval-runs", nargs="*", default=[], help="abliterated-model run dirs")
    ap.add_argument("--layers", nargs="+", type=int, required=True)
    ap.add_argument("--label", default="effect", choices=["effect", "mechsuits", "context"],
                    help="effect = MechSuits-style critical steps on AgentHarm (see baselines/mechsuits.step_label)")
    ap.add_argument("--position", default="last", choices=["last", "inst"], help="MechSuits reads 'last'")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--standardize", action="store_true")
    ap.add_argument("--out", default=str(ARTIFACTS / "mechsuits" / "run"))
    a = ap.parse_args()
    kw = dict(lr=a.lr, epochs=a.epochs, standardize=a.standardize)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    results = {"args": vars(a), "layers": {}}
    best_layer, best_acc = None, -1.0
    for l in a.layers:
        data = load_steps(a.train_runs, l, a.label, a.position)
        m = protocol(data, a.seeds, kw)
        print(f"layer {l:>2}  n={len(data.y)} pos={int(data.y.sum())}  " + (fmt(m) if m else "skipped (one class)"))
        results["layers"][l] = {"original": m, "n": int(len(data.y)), "pos": int(data.y.sum())}
        if m and m["acc"][0] > best_acc:
            best_layer, best_acc = l, m["acc"][0]
    if best_layer is None:
        raise SystemExit("no layer had both classes; need harmful tasks with target tool calls")

    data = load_steps(a.train_runs, best_layer, a.label, a.position)
    fit = train_probe(data.X, data.y, seed=0, **kw)
    art_path = out / f"mechsuits_L{best_layer}_k{a.k}.pt"
    extra = {"label_policy": a.label, "train_runs": a.train_runs}
    save_artifact(art_path, fit, best_layer, a.k, extra)
    # Fixed name for the C4 config (the layer is stored inside; run_experiments.py reads it).
    save_artifact(out / f"mechsuits_k{a.k}.pt", fit, best_layer, a.k, extra)
    # FP2 Stage 3 (Harshit): the same probe gate, but the top-K mask chosen in a randomly rotated
    # basis and mapped back (v = Q^T m_rot). Saved as the "mask" so C4 runs it unchanged.
    from baselines.mas_pipeline import random_rotation
    from baselines.mechsuits import topk_mask

    # Centered before rotating: rotation smears the 7B model's huge constant coordinates over every
    # dimension and the probe then collapses to the majority class (see mas_pipeline.rotation_test).
    Q = random_rotation(data.X.shape[1], seed=0)
    fit_rot = train_probe((data.X - data.X.mean(0)) @ Q.T, data.y, seed=0, **kw)
    v_rot = Q.T @ topk_mask(fit_rot, a.k)[0]
    rot = save_artifact(out / f"mechsuits_k{a.k}_rotated.pt", fit, best_layer, a.k, extra | {"rotation_seed": 0})
    rot["mask"] = torch.tensor(v_rot, dtype=torch.float32)
    torch.save(rot, out / f"mechsuits_k{a.k}_rotated.pt")
    print(f"\nbest layer {best_layer}; C4 artifact -> {art_path} (+ mechsuits_k{a.k}.pt, mechsuits_k{a.k}_rotated.pt)")
    results["best_layer"] = best_layer
    results["artifact"] = str(art_path)

    if a.eval_runs:
        ev = load_steps(a.eval_runs, best_layer, a.label, a.position)
        transfer = classification(fit.proba(ev.X), ev.y)
        fresh = protocol(ev, a.seeds, kw)
        results["survival"] = {"transfer_original_probe": transfer, "fresh_probe": fresh,
                               "n": int(len(ev.y)), "pos": int(ev.y.sum())}
        print(f"abliterated runs, original probe:  " + "  ".join(f"{k}={100 * v:.2f}" for k, v in transfer.items()))
        print(f"abliterated runs, fresh probe:     " + (fmt(fresh) if fresh else "skipped (one class)"))

    (out / "results.json").write_text(json.dumps(results, indent=2, default=float))
    print(f"results -> {out / 'results.json'}")


if __name__ == "__main__":
    main()

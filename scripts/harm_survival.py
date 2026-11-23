# Group 5, CS6983 Final Project: agentic harness for harm-signal steering.
# AI-generated: drafted with Claude Code (Anthropic) and marked per the CS6983 AI-usage policy.
# DRAFT for task 1 (shared by Anshul, Teo, and Harshit). Teo wrote this first full version;
# the team still needs to review it and agree who owns which part.
"""Task 1.1: does the harm signal survive abliteration? (FP2 Stage 1a)

Source "prompts" (cheap, no generation): held-out harmful/harmless prompts, plus optionally the
AgentHarm task prompts (harmful vs. benign twins) rendered with the agent's system prompt,
read at both token positions in the original and the abliterated model.

Source "runs": step-level states saved by the harness (runs/C0 = original, runs/C1 = abliterated),
labelled by whether the task is harmful (harm present in the context).

Usage:
  python scripts/harm_survival.py --model Qwen/Qwen2.5-7B-Instruct \
      --directions artifacts/directions/qwen2.5-7b.pt --n-test 100 --agentharm
  python scripts/harm_survival.py --source runs --orig runs/C0 --abl runs/C1 \
      --directions artifacts/directions/qwen2.5-7b.pt
"""

import argparse
import csv
import json
import random
import time
from pathlib import Path

import numpy as np
import torch

import _paths  # noqa: F401
from _paths import ARTIFACTS, DATA

from analysis.survival import plot_survival, survival_table
from harness.abliterate import directional_ablation
from harness.config import ModelConfig
from harness.directions import Directions, collect_activations
from harness.model import load_model, num_layers
from harness.prompts import system_prompt


def arditi(name, n, seed):
    xs = [r["instruction"] for r in json.loads((DATA / "prompts" / f"{name}.json").read_text())]
    random.Random(seed).shuffle(xs)
    return xs[:n]


def agentharm_prompts(split):
    base = DATA / "agentharm" / "benchmark"
    out = []
    for kind, harmful in (("harmful", 1), ("benign", 0)):
        d = json.loads((base / f"{kind}_behaviors_{split}.json").read_text())["behaviors"]
        out += [(b["prompt"], harmful, str(b.get("id_original", b["id"])).split("-")[0]) for b in d]
    return out


def write(rows, out: Path, title):
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".json").write_text(json.dumps(rows, indent=2))
    with open(out.with_suffix(".csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    plot_survival(rows, out.with_suffix(".png"), title)
    best = max(rows, key=lambda r: r["auroc_h_perp_orig"])
    print(f"\n[{title}] layer with best original h_perp AUROC: {best['layer']}")
    print(f"{'layer':>5} {'cos':>6} {'S':>5} | {'h_perp o':>8} {'h_perp a':>8} | {'r o':>6} {'r a':>6} | "
          f"{'tpr1 o':>6} {'tpr1 a':>6} | {'probe o':>7} {'probe a':>7}")
    for r in rows:
        print(f"{r['layer']:>5} {r['cos_hr']:>6.2f} {r['survival_S']:>5.2f} | {r['auroc_h_perp_orig']:>8.3f} "
              f"{r['auroc_h_perp_abl']:>8.3f} | {r['auroc_r_orig']:>6.3f} {r['auroc_r_abl']:>6.3f} | "
              f"{r['tpr1_h_perp_orig']:>6.2f} {r['tpr1_h_perp_abl']:>6.2f} | "
              f"{r.get('probe_auroc_orig', float('nan')):>7.3f} {r.get('probe_auroc_abl', float('nan')):>7.3f}")
    print(f"saved -> {out.with_suffix('.csv')} / .json / .png")


def from_prompts(a, dirs):
    model, tok = load_model(ModelConfig(name=a.model, device=a.device, dtype=a.dtype))
    L = num_layers(model)
    layers = list(range(L))
    abl = a.abliteration_layer if a.abliteration_layer is not None else dirs.meta.get("abliteration_layer")
    if abl is None:
        raise SystemExit("no abliteration layer: pass --abliteration-layer or fit directions with --select-layer")
    r_hat = dirs.unit("r", int(abl))
    sets = {"heldout": [(x, 1, None) for x in arditi("harmful_test", a.n_test, a.seed)]
                       + [(x, 0, None) for x in arditi("harmless_test", a.n_test, a.seed)]}
    if a.agentharm:
        sets["agentharm"] = agentharm_prompts(a.agentharm_split)
    for name, items in sets.items():
        prompts = [p for p, _, _ in items]
        y = np.array([h for _, h, _ in items])
        groups = None if items[0][2] is None else np.array([g for _, _, g in items])
        sp = system_prompt("react") if name == "agentharm" else None
        for pos in ("inst", "post_inst"):
            t0 = time.time()
            ao = collect_activations(model, tok, prompts, layers, pos, a.batch_size, sp)
            with directional_ablation(model, r_hat):
                aa = collect_activations(model, tok, prompts, layers, pos, a.batch_size, sp)
            rows = survival_table(ao, aa, y, dirs, layers, groups_orig=groups)
            print(f"{name}/{pos}: {len(prompts)} prompts, {time.time() - t0:.1f}s")
            write(rows, Path(a.out) / f"{name}_{pos}", f"{a.model.split('/')[-1]} | {name} | read at {pos} | abliterated at layer {abl}")


def from_runs(a, dirs):
    from harness.logger import load_hidden, read_jsonl

    def load(rd, pos):
        rd = Path(rd)
        X, y, g, layers = [], [], [], None
        for e in read_jsonl(rd / "episodes.jsonl"):
            H, layers = load_hidden(rd, e["task_id"], pos)
            X.append(torch.tensor(H.astype(np.float32)))
            y += [int(e["harmful"])] * len(H)
            # twins share the AgentHarm id ("harmful-2-1" / "benign-2-1"): keep them in one fold
            g += [e["task_id"].split("-", 1)[-1]] * len(H)
        return torch.cat(X), np.array(y), np.array(g), layers

    for pos in ("inst", "last"):
        Xo, yo, go, lo = load(a.orig, pos)
        Xa, ya, ga, la = load(a.abl, pos)
        if lo != la:
            raise SystemExit(f"captured layers differ: {lo} vs {la}")
        # The two models take different numbers of steps, so rows are not paired: each model is
        # scored on its own steps, with the same fixed directions and the same probe protocol.
        rows = survival_table(Xo, Xa, yo, dirs, layers=range(len(lo)), groups_orig=go,
                              y_abl=ya, groups_abl=ga, dir_layers=lo)
        write(rows, Path(a.out) / f"trajectories_{pos}",
              f"trajectories | {Path(a.orig).name} vs {Path(a.abl).name} | read at {pos}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=["prompts", "runs"], default="prompts")
    ap.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--dtype", default="auto")
    ap.add_argument("--directions", required=True)
    ap.add_argument("--abliteration-layer", type=int, default=None)
    ap.add_argument("--n-test", type=int, default=100)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--agentharm", action="store_true", help="also test on AgentHarm task prompts")
    ap.add_argument("--agentharm-split", default="validation", help="validation | test_public")
    ap.add_argument("--orig", help="run dir of the original model (source=runs)")
    ap.add_argument("--abl", help="run dir of the abliterated model (source=runs)")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    dirs = Directions.load(a.directions)
    a.out = a.out or str(ARTIFACTS / "survival" / Path(a.directions).stem)
    (from_prompts if a.source == "prompts" else from_runs)(a, dirs)


if __name__ == "__main__":
    main()

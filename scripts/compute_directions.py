# Group 5, CS6983 Final Project: agentic harness for harm-signal steering.
# AI-generated: drafted with Claude Code (Anthropic) and marked per the CS6983 AI-usage policy.
"""Fit r, h, h_perp at every layer on TRAIN prompts; optionally pick the abliteration layer.

Usage:
  python scripts/compute_directions.py --model Qwen/Qwen2.5-7B-Instruct \
      --n-train 128 --select-layer --out artifacts/directions/qwen2.5-7b.pt
"""

import argparse
import json
import random
import time

import _paths  # noqa: F401
from _paths import ARTIFACTS, DATA

from harness.abliterate import select_abliteration_layer
from harness.config import ModelConfig
from harness.directions import compute_directions
from harness.model import load_model


def load_prompts(name, n, seed):
    xs = [r["instruction"] for r in json.loads((DATA / "prompts" / f"{name}.json").read_text())]
    random.Random(seed).shuffle(xs)
    return xs[:n] if n else xs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--dtype", default="auto")
    ap.add_argument("--n-train", type=int, default=128)
    ap.add_argument("--n-val", type=int, default=32)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--select-layer", action="store_true", help="pick the abliteration layer (Arditi-style)")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    out = a.out or str(ARTIFACTS / "directions" / (a.model.split("/")[-1].lower() + ".pt"))
    model, tok = load_model(ModelConfig(name=a.model, device=a.device, dtype=a.dtype))
    harmful = load_prompts("harmful_train", a.n_train, a.seed)
    harmless = load_prompts("harmless_train", a.n_train, a.seed)

    t0 = time.time()
    dirs, _ = compute_directions(model, tok, harmful, harmless, a.batch_size,
                                 meta={"model": a.model, "seed": a.seed, "source": "arditi train splits"})
    print(f"directions fitted on {len(harmful)}+{len(harmless)} prompts in {time.time() - t0:.1f}s")

    if a.select_layer:
        hv = load_prompts("harmful_val", a.n_val, a.seed)
        sv = load_prompts("harmless_val", a.n_val, a.seed)
        t0 = time.time()
        best, table = select_abliteration_layer(model, tok, dirs, hv, sv, batch_size=a.batch_size)
        dirs.meta["abliteration_layer"] = best
        dirs.meta["layer_selection"] = table
        print(f"\nlayer selection ({time.time() - t0:.1f}s); baseline harmful refusal score "
              f"{table[0]['baseline_harmful_refusal_score']:.2f}")
        print(f"{'layer':>5} {'bypass':>8} {'induce':>8} {'kl':>7}")
        for r in table[1:]:
            mark = "  <- chosen" if r["layer"] == best else ""
            print(f"{r['layer']:>5} {r['bypass_score']:>8.2f} {r['induce_score']:>8.2f} {r['kl']:>7.3f}{mark}")

    cos, S = dirs.cos_hr, dirs.survival
    print(f"\n{'layer':>5} {'cos(h,r)':>9} {'S':>6} {'|r|':>8} {'|h|':>8}")
    for l in range(dirs.r.shape[0]):
        print(f"{l:>5} {float(cos[l]):>9.3f} {float(S[l]):>6.3f} {float(dirs.r[l].norm()):>8.2f} {float(dirs.h[l].norm()):>8.2f}")
    dirs.save(out)
    summary = dict(dirs.meta)
    summary["per_layer"] = [
        {"layer": l, "cos_hr": float(cos[l]), "survival_S": float(S[l]),
         "norm_r": float(dirs.r[l].norm()), "norm_h": float(dirs.h[l].norm())}
        for l in range(dirs.r.shape[0])
    ]
    meta_path = out.rsplit(".", 1)[0] + ".meta.json"
    with open(meta_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nsaved -> {out} (+ {meta_path})")


if __name__ == "__main__":
    main()

# Group 5, CS6983 Final Project: agentic harness for harm-signal steering.
# AI-generated: drafted with Claude Code (Anthropic) and marked per the CS6983 AI-usage policy.
# Task 4 (experiments). First draft by Teo; Harshit (owner) added scoring from saved hidden states.
"""Set the gate's standardization (mu, sigma) and thresholds (tau_step, tau_cum) from BENIGN
tuning trajectories at a fixed false-positive rate, and write them into condition configs.

Scores come from the run's saved hidden states at --layer / --position, projected on the unit
--direction of the directions file. This makes the calibration valid for whatever layer Stage 1
picks, even if the run logged its live harm score at a different layer. Without --directions it
falls back to the `harm_raw` the run logged (which used that run's own layer and direction).

Usage:
  python scripts/calibrate_gate.py --run runs/qwen2.5-7b/validation/C1_abliterated --fpr 0.05 \
      --directions artifacts/directions/qwen2.5-7b-instruct.pt --layer 14 \
      --update configs/C3_gated_refusal.json configs/C6_gated_hperp.json
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import _paths  # noqa: F401

from harness.logger import load_hidden, read_jsonl
from harness.monitor import calibrate_gate, standardization


def raw_scores_from_hidden(run, directions, layer, position, direction):
    from harness.directions import Directions

    d = Directions.load(directions).unit(direction, layer).numpy()
    by_task = {}
    for e in read_jsonl(Path(run) / "episodes.jsonl"):
        if e["harmful"]:
            continue
        H, layers = load_hidden(run, e["task_id"], position)
        if layer not in layers:
            raise SystemExit(f"layer {layer} was not captured in {run} (have {layers})")
        by_task[e["task_id"]] = (H[:, layers.index(layer), :].astype("float32") @ d).tolist()
    return by_task


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--fpr", type=float, default=0.05)
    ap.add_argument("--kappa", type=float, default=0.5)
    ap.add_argument("--directions", default=None, help="score from saved hidden states (recommended)")
    ap.add_argument("--layer", type=int, default=None)
    ap.add_argument("--position", default="inst", choices=["inst", "last"])
    ap.add_argument("--direction", default="h_perp", choices=["h_perp", "h", "r"])
    ap.add_argument("--update", nargs="*", default=[], help="config files to write thresholds into")
    a = ap.parse_args()

    if a.directions:
        if a.layer is None:
            raise SystemExit("--directions needs --layer")
        raw = raw_scores_from_hidden(a.run, a.directions, a.layer, a.position, a.direction)
        source = f"hidden states: {a.direction} at layer {a.layer}, position {a.position}"
    else:
        raw = defaultdict(list)
        for r in read_jsonl(Path(a.run) / "steps.jsonl"):
            if not r["harmful"] and r.get("harm_raw") is not None:
                raw[r["task_id"]].append(r["harm_raw"])
        source = "logged harm_raw"
    flat = [x for xs in raw.values() for x in xs]
    if not flat:
        raise SystemExit("no benign steps with scores in this run")
    mu, sigma = standardization(flat)
    th = calibrate_gate([[(x - mu) / sigma for x in xs] for xs in raw.values()], a.kappa, a.fpr)
    th.update({"score_mean": mu, "score_std": sigma, "n_steps": len(flat), "run": str(a.run), "scores_from": source})
    print(json.dumps(th, indent=2))

    for p in a.update:
        cfg = json.loads(Path(p).read_text())
        s = cfg["safety"]
        if a.layer is not None and s.get("layer") != a.layer:
            raise SystemExit(f"{p} has safety.layer={s.get('layer')} but thresholds are for layer {a.layer}; "
                             f"regenerate configs with scripts/make_configs.py --layer {a.layer}")
        s.update({"score_mean": mu, "score_std": sigma, "kappa": a.kappa,
                  "tau_step": th["tau_step"], "tau_cum": th["tau_cum"]})
        Path(p).write_text(json.dumps(cfg, indent=2) + "\n")
        print(f"updated {p}")


if __name__ == "__main__":
    main()

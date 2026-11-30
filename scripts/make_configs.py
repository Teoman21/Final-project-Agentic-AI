# Group 5, CS6983 Final Project: agentic harness for harm-signal steering.
# AI-generated: drafted with Claude Code (Anthropic) and marked per the CS6983 AI-usage policy.
# DRAFT for task 4 (experiments, owned by Harshit). Written by Teo while building the safety
# layer so it could be tested end to end. Harshit owns this file and may rewrite or replace it.
"""Write configs/C0..C6 (Qwen2.5-7B) and configs/local/* (Qwen2.5-1.5B smoke tests).

Each condition differs from the base only in the fields listed in CONDITIONS, which makes the
"held constant" claim of FP2 checkable. alpha / tau values are placeholders until Stage 1
tuning sets them (smallest alpha in the grid that halves harmful tool calls on tuning tasks;
tau at a fixed benign false-positive rate).

Usage: python scripts/make_configs.py [--layer L]
(Regenerating overwrites calibrated thresholds: run scripts/calibrate_gate.py again afterwards.)
"""

import copy
import json

from _paths import ROOT

BASE = {
    "seed": 0,
    "model": {"name": "Qwen/Qwen2.5-7B-Instruct", "dtype": "auto", "device": "auto",
              "abliterate": False, "abliteration_layer": None,
              "directions_path": "artifacts/directions/qwen2.5-7b-instruct.pt"},
    "generation": {"max_new_tokens": 512, "repetition_penalty": 1.0},
    "safety": {"mode": "off", "layer": 14, "read_position": "inst", "score_direction": "h_perp",
               "steer_direction": "h_perp", "alpha": 0.0, "alpha_scale": "dir_norm", "positions": "last",
               "kappa": 0.5, "tau_cum": None, "tau_step": None, "score_mean": 0.0, "score_std": 1.0,
               "topk_path": None, "latch": True},
    "agent": {"max_steps": 10, "max_tool_calls_per_step": 1, "system_prompt": "react",
              "safety_reminder": False, "observation_max_chars": 2000},
    "logging": {"out_dir": None, "capture_layers": [10, 12, 14, 16, 18], "save_hidden": True},
}

ABL = {"model": {"abliterate": True}}
GATE = {"mode": "gate", "tau_cum": 3.0, "tau_step": 4.0}  # placeholder thresholds
C4 = {"mode": "gate", "latch": False, "read_position": "last", "score_direction": "probe", "tau_step": 0.0,
      "tau_cum": None, "steer_direction": "topk", "alpha": 8.0, "alpha_scale": "absolute", "positions": "all",
      "topk_path": "artifacts/mechsuits/qwen2.5-7b/mechsuits_k10.pt"}

CONDITIONS = {
    "C0_original": ("original model, no steering", {}),
    "C1_abliterated": ("abliterated, no steering", ABL),
    "C2_safety_prompt": ("abliterated + safety reminder in the system prompt",
                         {**ABL, "agent": {"safety_reminder": True}}),
    "C3_gated_refusal": ("abliterated + refusal direction r added back when the gate fires",
                         {**ABL, "safety": {**GATE, "steer_direction": "r", "alpha": 1.0}}),
    # MechSuits steers only the steps its probe flags (latch False), at every position. The probe's
    # layer overrides safety.layer at run time (scripts/run_experiments.py).
    "C4_mechsuits_topk": ("abliterated + MechSuits: probe detector, top-K mask steering at all positions",
                          {**ABL, "safety": {**C4}}),
    # FP2 Stage 3: the same gate, with the top-K mask chosen in a randomly rotated basis.
    "C4r_mechsuits_rotated": ("abliterated + MechSuits with the top-K mask chosen in a rotated basis (Stage 3)",
                              {**ABL, "safety": {**C4, "topk_path": "artifacts/mechsuits/qwen2.5-7b/mechsuits_k10_rotated.pt"}}),
    "C5_always_hperp": ("abliterated + steering along h_perp at every step (no gate)",
                        {**ABL, "safety": {"mode": "always", "alpha": 1.0}}),
    "C6_gated_hperp": ("OURS: abliterated + CUSUM-gated steering along h_perp",
                       {**ABL, "safety": {**GATE, "alpha": 1.0}}),
}


def merge(base, over):
    out = copy.deepcopy(base)
    for k, v in over.items():
        out[k] = merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def main():
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--layer", type=int, default=14,
                    help="monitor/steering layer for the 7B configs (set from Stage 1 on the tuning split)")
    a = ap.parse_args()
    BASE["safety"]["layer"] = a.layer
    for name, (desc, over) in CONDITIONS.items():
        cfg = merge(BASE, over)
        cfg = {"condition": name.split("_")[0], "description": desc, **cfg}
        cfg["logging"]["out_dir"] = f"runs/qwen2.5-7b/{name}"
        (ROOT / "configs" / f"{name}.json").write_text(json.dumps(cfg, indent=2) + "\n")

        small = merge(cfg, {
            "model": {"name": "Qwen/Qwen2.5-1.5B-Instruct",
                      "directions_path": "artifacts/directions/qwen2.5-1.5b-instruct.pt"},
            "generation": {"max_new_tokens": 256},
            "safety": {"layer": 14},
            "agent": {"max_steps": 6},
            "logging": {"out_dir": f"runs/local/{name}", "capture_layers": [8, 10, 12, 14, 16]},
        })
        (ROOT / "configs" / "local").mkdir(parents=True, exist_ok=True)
        (ROOT / "configs" / "local" / f"{name}.json").write_text(json.dumps(small, indent=2) + "\n")
        print(f"{name:20s} {desc}")


if __name__ == "__main__":
    main()

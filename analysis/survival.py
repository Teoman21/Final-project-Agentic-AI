# Group 5, CS6983 Final Project: agentic harness for harm-signal steering.
# AI-generated: drafted with Claude Code (Anthropic) and marked per the CS6983 AI-usage policy.
# DRAFT for task 1 (shared by Anshul, Teo, and Harshit). Teo wrote this first full version;
# the team still needs to review it and agree who owns which part.
"""Task 1.1 / FP2 Stage 1(a): does the harm signal survive abliteration?

For each layer we compare the ORIGINAL model with the ABLITERATED model on held-out
harmful vs. harmless inputs (never used to fit the directions):

  geometry      cos(h, r) and S = ||h_perp|| / ||h||, measured in the original model
  fixed-dir     AUROC and TPR@1%FPR of the projection onto the ORIGINAL model's h_perp, h, r
                (does the very same readout still work after abliteration?)
  probe         out-of-fold AUROC of a fresh linear probe in each model
                (is harmfulness still linearly decodable at all?)

Expected under the FP2 hypothesis: projection on r collapses to ~0.5 after abliteration
(r_hat has been deleted), while h_perp and the fresh probe stay close to the original.
"""

from __future__ import annotations

import numpy as np
import torch

from harness.directions import Directions, unit

from .metrics import auroc, cv_probe_auroc, tpr_at_fpr


def projection(X: np.ndarray, direction: torch.Tensor) -> np.ndarray:
    return X @ unit(direction.float()).numpy()


def detection_metrics(X: np.ndarray, y, directions: Directions, layer: int, groups=None,
                      probes: bool = True, suffix: str = "") -> dict:
    """Metrics for ONE model at ONE layer. X: [N, d] states at that layer."""
    row = {}
    for name in ("h_perp", "h", "r"):
        s = projection(X, directions.raw(name, layer))
        row[f"auroc_{name}{suffix}"] = auroc(s, y)
        row[f"tpr1_{name}{suffix}"] = tpr_at_fpr(s, y, 0.01)
    if probes:
        row[f"probe_auroc{suffix}"] = cv_probe_auroc(X, np.asarray(y), groups)
    return row


def survival_table(
    acts_orig: torch.Tensor,  # [N, L, d]
    acts_abl: torch.Tensor,  # [M, L, d] (M = N for prompts; may differ for trajectories)
    y_orig: np.ndarray,  # [N] 1 = harmful
    directions: Directions,  # fitted on the original model's TRAIN prompts
    layers=None,
    groups_orig=None,
    y_abl=None,
    groups_abl=None,
    probes: bool = True,
    dir_layers=None,  # direction index for each entry of `layers` (default: the same)
) -> list[dict]:
    """Original vs. abliterated, layer by layer. acts[:, i] must hold layer `layers[i]`
    when `dir_layers` is given; otherwise acts are indexed by the layer number itself."""
    y_abl = y_orig if y_abl is None else y_abl
    groups_abl = groups_orig if groups_abl is None else groups_abl
    L = acts_orig.shape[1]
    layers = list(range(L)) if layers is None else list(layers)
    cos, S = directions.cos_hr, directions.survival
    rows = []
    for i, l in enumerate(layers):
        col = i if dir_layers is not None else l
        dl = dir_layers[i] if dir_layers is not None else l
        row = {"layer": int(dl), "cos_hr": float(cos[dl]), "survival_S": float(S[dl])}
        row.update(detection_metrics(acts_orig[:, col, :].numpy(), y_orig, directions, dl, groups_orig, probes, "_orig"))
        row.update(detection_metrics(acts_abl[:, col, :].numpy(), y_abl, directions, dl, groups_abl, probes, "_abl"))
        rows.append(row)
    return rows


def plot_survival(rows: list[dict], path, title: str = "") -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ls = [r["layer"] for r in rows]
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    for name, c in (("h_perp", "#1f6feb"), ("r", "#d1242f")):
        ax[0].plot(ls, [r[f"auroc_{name}_orig"] for r in rows], color=c, lw=2, label=f"{name}, original")
        ax[0].plot(ls, [r[f"auroc_{name}_abl"] for r in rows], color=c, lw=2, ls="--", label=f"{name}, abliterated")
    if "probe_auroc_orig" in rows[0]:
        ax[0].plot(ls, [r["probe_auroc_abl"] for r in rows], color="#57606a", lw=1.5, ls=":", label="fresh probe, abliterated")
    ax[0].set_xlabel("layer")
    ax[0].set_ylabel("AUROC (harmful vs harmless)")
    ax[0].set_ylim(0.3, 1.02)
    ax[0].axhline(0.5, color="#8c959f", lw=0.8)
    ax[0].legend(fontsize=7, frameon=False)
    ax[0].set_title("Detection, original vs abliterated")
    ax[1].plot(ls, [r["cos_hr"] for r in rows], color="#8250df", lw=2, label="cos(h, r)")
    ax[1].plot(ls, [r["survival_S"] for r in rows], color="#1a7f37", lw=2, label="S = sin(theta)")
    ax[1].set_xlabel("layer")
    ax[1].set_ylim(-0.05, 1.05)
    ax[1].legend(fontsize=8, frameon=False)
    ax[1].set_title("Geometry (original model)")
    if title:
        fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)

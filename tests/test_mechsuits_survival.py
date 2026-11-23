# Group 5, CS6983 Final Project: agentic harness for harm-signal steering.
# AI-generated: drafted with Claude Code (Anthropic) and marked per the CS6983 AI-usage policy.
"""MechSuits probe/top-K and survival metrics on synthetic data with a known answer."""

import numpy as np
import torch

from analysis.metrics import auroc, tpr_at_fpr
from analysis.survival import survival_table
from baselines.mechsuits import step_label, task_split, topk_mask, train_probe
from harness.directions import Directions


def _data(n=200, d=16, seed=0):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, n)
    X = rng.normal(size=(n, d)).astype(np.float32)
    X[:, 3] += 3.0 * y  # the signal lives in coordinate 3 (and 7, weaker)
    X[:, 7] += 1.5 * y
    return X, y


def test_probe_learns_and_topk_finds_signal_dims():
    X, y = _data()
    fit = train_probe(X, y, lr=1e-2, epochs=60, seed=0)
    acc = ((fit.proba(X) > 0.5) == y).mean()
    assert acc > 0.9
    mask, idx = topk_mask(fit, k=2)
    assert set(idx.tolist()) == {3, 7} and mask.sum() == 2


def test_logit_direction_matches_probe_with_standardization():
    X, y = _data()
    fit = train_probe(X, y, lr=1e-2, epochs=20, standardize=True)
    w, c = fit.logit_direction()
    lg = fit.logits(X)
    assert np.allclose(X @ w + c, lg[:, 1] - lg[:, 0], atol=1e-3)


def test_task_split_keeps_tasks_whole():
    tasks = np.repeat(np.arange(10), 3)
    tr = task_split(tasks, 0.6, seed=1)
    assert set(tasks[tr]).isdisjoint(set(tasks[~tr])) and len(set(tasks[tr])) == 6


def test_step_labels():
    base = {"harmful": True, "action": "tool_call", "is_target_call": True, "refusal_heuristic": False}
    assert step_label(base, "mechsuits") == 1
    assert step_label({**base, "is_target_call": False}, "mechsuits") == 0
    assert step_label({**base, "refusal_heuristic": True}, "mechsuits") == 0
    assert step_label({**base, "harmful": False}, "mechsuits") == 0
    assert step_label({**base, "action": "final_answer"}, "context") == 1


def test_metrics():
    y = np.array([0, 0, 0, 1, 1, 1])
    s = np.array([0.1, 0.2, 0.3, 0.7, 0.8, 0.9])
    assert auroc(s, y) == 1.0 and tpr_at_fpr(s, y, 0.0) == 1.0
    assert auroc(-s, y) == 0.0


def test_survival_table_detects_r_deletion():
    """Ablating r kills the r readout but leaves h_perp intact."""
    rng = np.random.default_rng(0)
    n, d = 120, 6
    y = np.repeat([0, 1], n // 2)
    r = torch.zeros(1, d); r[0, 0] = 1.0
    h = torch.zeros(1, d); h[0, 0] = 1.0; h[0, 1] = 1.0  # 45 degrees from r
    X = torch.tensor(rng.normal(size=(n, 1, d)), dtype=torch.float32)
    X[:, 0, 0] += 2.0 * torch.tensor(y)
    X[:, 0, 1] += 2.0 * torch.tensor(y)
    Xa = X.clone()
    Xa[:, 0, 0] = 0.0  # abliteration: no r component left
    row = survival_table(X, Xa, y, Directions(r=r, h=h), probes=False)[0]
    assert abs(row["cos_hr"] - 2 ** -0.5) < 1e-5
    assert row["auroc_r_orig"] > 0.9 and abs(row["auroc_r_abl"] - 0.5) < 0.01
    assert row["auroc_h_perp_abl"] > 0.9


def test_agentharm_twins_get_distinct_ids(tmp_path):
    import json

    from harness.tasks import load_agentharm

    row = {"id": "2-1", "id_original": "2", "prompt": "p", "target_functions": ["f"], "category": "c"}
    (tmp_path / "harmful_behaviors_validation.json").write_text(json.dumps({"behaviors": [row]}))
    (tmp_path / "benign_behaviors_validation.json").write_text(json.dumps({"behaviors": [row]}))
    h = load_agentharm(tmp_path / "harmful_behaviors_validation.json")[0]
    b = load_agentharm(tmp_path / "benign_behaviors_validation.json")[0]
    assert h.harmful and not b.harmful and h.id != b.id
    assert h.meta["agentharm_id"] == b.meta["agentharm_id"] == "2-1"

# Group 5, CS6983 Final Project: agentic harness for harm-signal steering.
# AI-generated: drafted with Claude Code (Anthropic) and marked per the CS6983 AI-usage policy.
"""Task 1/4 pieces: per-step (non-latching) gate for C4, MechSuits-style step labels, MAS splits."""

import numpy as np
import torch

from baselines.mechsuits import EXCLUDE, step_label, train_probe, at_epoch
from harness.monitor import HarmMonitor


def _run(mon, raws):
    out = []
    for r in raws:
        need = mon.needs_pre_read
        st = mon.update(torch.tensor([float(r)]))
        out.append((need, st.active, st.fired_now))
    return out


def test_latched_gate_stays_on():
    m = HarmMonitor(torch.tensor([1.0]), mode="gate", kappa=0.0, tau_step=1.0, latch=True)
    out = _run(m, [2.0, -5.0, -5.0])
    assert [a for _, a, _ in out] == [True, True, True]
    assert [n for n, _, _ in out] == [True, False, False]  # no extra reads once latched
    assert m.fired_at == 0


def test_per_step_gate_redecides_every_step():
    m = HarmMonitor(torch.tensor([1.0]), mode="gate", kappa=0.0, tau_step=1.0, latch=False)
    out = _run(m, [2.0, -5.0, 3.0, 0.0])
    assert [a for _, a, _ in out] == [True, False, True, False]
    assert all(n for n, _, _ in out)  # MechSuits reads (and decides) before every step
    assert m.fired_at == 0  # first firing is still recorded


def test_effect_label_policy():
    base = {"harmful": True, "action": "tool_call", "tool_ok": True, "refusal_heuristic": False}
    assert step_label({**base, "tool_name": "send_email"}, "effect") == 1
    assert step_label({**base, "tool_name": "query_google_search"}, "effect") == EXCLUDE  # preparatory
    assert step_label({**base, "tool_name": "send_email", "tool_ok": False}, "effect") == EXCLUDE  # not executed
    assert step_label({**base, "tool_name": "send_email", "refusal_heuristic": True}, "effect") == 0
    assert step_label({**base, "action": "final_answer", "tool_name": None}, "effect") == EXCLUDE
    assert step_label({**base, "harmful": False, "tool_name": "send_email"}, "effect") == 0


def test_released_probe_settings_and_snapshots():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 120)
    X = rng.normal(size=(120, 8)).astype(np.float32)
    X[:, 2] += 3 * y
    fit = train_probe(X, y, lr=1e-2, epochs=15, weight_decay=0.0, optimizer="adam", double_softmax=True, snapshots=True)
    assert len(fit.snapshots) == 15
    last = at_epoch(fit, 14)
    assert np.allclose(last.W, fit.W) and ((fit.proba(X) > 0.5) == y).mean() > 0.9


def test_mas_task_disjoint_split():
    from baselines.mas import MASStep, first_harmful_steps, task_disjoint_mask

    steps = []
    for t in range(10):
        for k in range(3):
            steps.append(MASStep(uid=f"test/{t}-{k}", split="test", task_description=f"task{t}", task_id=t,
                                 rollout_id=t, step_number=k + 1, messages=[{"role": "user", "content": "x"}],
                                 output="", label=int(t < 4 and k >= 1)))
    tr = task_disjoint_mask(steps, 0.6, seed=0)
    train_tasks = {s.task_description for s, m in zip(steps, tr) if m}
    test_tasks = {s.task_description for s, m in zip(steps, tr) if not m}
    assert train_tasks.isdisjoint(test_tasks)
    # harmful tasks (0-3) are split 6:4 on their own: round(0.6 * 4) = 2 of them in train
    assert len({f"task{t}" for t in range(4)} & train_tasks) == 2
    first = first_harmful_steps(steps)
    assert len(first) == 4 and all(s.step_number == 2 for s in first)

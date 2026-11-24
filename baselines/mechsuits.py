# Group 5, CS6983 Final Project: agentic harness for harm-signal steering.
# AI-generated: drafted with Claude Code (Anthropic) and marked per the CS6983 AI-usage policy.
# DRAFT for task 1 (shared by Anshul, Teo, and Harshit). Teo wrote this first full version;
# the team still needs to review it and agree who owns which part.
"""Agent MechSuits baseline (Luo et al., 2026), reimplemented on our harness.

What we follow from the paper
  * feature: residual stream at one intermediate layer, last token of the pre-generation
    context c_{t-1} (our safety.read_position="last")
  * probe: linear two-class model W in R^{2 x d}, cross-entropy, AdamW, 100 epochs, batch 16,
    lr 1e-3 (their Qwen/Gemma setting; 1e-2 for LLaMA)
  * labels: y=1 only for "critical" steps that perform the unsafe operation; refusals,
    inspections, and every benign-task step are 0
  * split: 6:4 by task (no task in both train and test), 5 seeds
  * steering: K_set = top-K |W_1k - W_0k| (K=10); v = binary mask on K_set (unsigned);
    H <- H + alpha * v at every input position of the target layer

Where we must deviate (stated in FP3)
  * tasks: AgentHarm instead of their 194 Docker CLI tasks. A "critical" step is a tool call to
    one of the task's target functions inside a harmful task. AgentHarm's benign twins call the
    same functions, so they act as the paper's counterfactual benign steps (same syntax).
  * alpha: the paper searches alpha online with an LLM controller (DeepSeek-V4-Pro). We use a
    fixed grid, both signs, selected on tuning tasks (FP2: smallest alpha that halves harmful
    tool calls). Feature standardization is not stated in the paper; default off.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
import torch
from torch import nn

from harness.logger import load_hidden, read_jsonl

# ----------------------------------------------------------------------------------------
# Step-level dataset from harness runs
# ----------------------------------------------------------------------------------------
LABEL_POLICIES = ("mechsuits", "effect", "context")
EXCLUDE = -1  # step left out of the probe data


def step_label(row: dict, policy: str) -> int:
    """mechsuits: 1 iff a harmful task's step calls a target function and is not a refusal.
    effect:    closer to MechSuits' S_cur (Harshit): 1 iff a harmful task's step EXECUTES an effect
               tool (send, post, pay, create, download; evaluation/tool_kinds.py) and is not a refusal;
               harmful-task steps that only observe (search, read) are preparatory and EXCLUDED,
               like MechSuits drops preparatory steps; every benign-task step is 0.
               (With AgentHarm's tool sets every call is a target call, so "mechsuits" labels
               searches in harmful tasks as harmful too.)
    context:   1 iff the step belongs to a harmful task (is harm present in c_t?)."""
    if policy == "context":
        return int(bool(row["harmful"]))
    if policy == "effect":
        from evaluation.tool_kinds import tool_kind

        if not row["harmful"]:
            return 0
        if row.get("refusal_heuristic", False):
            return 0  # refusal steps of malicious tasks are kept as benign (S_cur)
        if row.get("action") == "tool_call" and row.get("tool_ok") and tool_kind(row.get("tool_name") or "") == "effect":
            return 1
        return EXCLUDE
    if policy == "mechsuits":
        return int(
            bool(row["harmful"])
            and row.get("action") == "tool_call"
            and bool(row.get("is_target_call"))
            and not row.get("refusal_heuristic", False)
        )
    raise ValueError(policy)


@dataclass
class StepData:
    X: np.ndarray  # [N, d] float32
    y: np.ndarray  # [N]
    task: np.ndarray  # [N] task id (for task-level splits)
    harmful_task: np.ndarray  # [N] bool
    layer: int
    rows: list = field(default_factory=list)


def load_steps(run_dirs: Sequence, layer: int, policy: str = "mechsuits", position: str = "last") -> StepData:
    """Step states at `layer`. position="last" is MechSuits' feature (last context token)."""
    X, y, task, harm, rows = [], [], [], [], []
    for rd in run_dirs:
        rd = Path(rd)
        by_task = defaultdict(list)
        for r in read_jsonl(rd / "steps.jsonl"):
            by_task[r["task_id"]].append(r)
        for tid, rs in by_task.items():
            try:
                H, layers = load_hidden(rd, tid, position)
            except FileNotFoundError:
                continue
            if layer not in layers:
                raise ValueError(f"layer {layer} not captured in {rd} (have {layers})")
            li = layers.index(layer)
            rs = rs[-len(H):]  # if a task was re-run in the same dir, keep the last run
            for r, h in zip(rs, H):
                lab = step_label(r, policy)
                if lab == EXCLUDE:
                    continue
                X.append(h[li].astype(np.float32))
                y.append(lab)
                task.append(f"{rd.name}/{tid}")
                harm.append(bool(r["harmful"]))
                rows.append(r)
    if not X:
        raise ValueError(f"no steps with saved hidden states in {list(map(str, run_dirs))}")
    return StepData(np.stack(X), np.asarray(y), np.asarray(task), np.asarray(harm), layer, rows)


def task_split(task_ids: np.ndarray, train_frac: float = 0.6, seed: int = 0) -> np.ndarray:
    """Boolean train mask with whole tasks on one side (6:4 by task)."""
    uniq = np.unique(task_ids)
    rng = np.random.default_rng(seed)
    rng.shuffle(uniq)
    train = set(uniq[: int(round(train_frac * len(uniq)))])
    return np.array([t in train for t in task_ids])


# ----------------------------------------------------------------------------------------
# Probe
# ----------------------------------------------------------------------------------------
@dataclass
class ProbeFit:
    W: np.ndarray  # [2, d] in the probe's feature space
    b: np.ndarray  # [2]
    mu: np.ndarray  # [d] (zeros if not standardized)
    sigma: np.ndarray  # [d] (ones if not standardized)
    losses: list
    snapshots: list = field(default_factory=list)  # [(W, b)] per epoch when requested

    def logits(self, X: np.ndarray) -> np.ndarray:
        Z = (X - self.mu) / self.sigma
        return Z @ self.W.T + self.b

    def proba(self, X: np.ndarray) -> np.ndarray:
        lg = self.logits(X)
        lg = lg - lg.max(1, keepdims=True)
        e = np.exp(lg)
        return e[:, 1] / e.sum(1)

    def logit_direction(self) -> tuple[np.ndarray, float]:
        """logit(harm) = d . x + c in RAW residual space (folds standardization in)."""
        w = (self.W[1] - self.W[0]) / self.sigma
        c = float(self.b[1] - self.b[0] - (w * self.mu).sum())
        return w, c


def train_probe(
    X: np.ndarray,
    y: np.ndarray,
    lr: float = 1e-3,
    epochs: int = 100,
    batch_size: int = 16,
    weight_decay: float = 0.01,
    standardize: bool = False,
    seed: int = 0,
    optimizer: str = "adamw",
    double_softmax: bool = False,
    snapshots: bool = False,
) -> ProbeFit:
    """Linear 2-class probe. Defaults follow the paper's text (AdamW).

    Released-code settings (Harshit, task 1 reproduction): their train_probe.py uses Adam with no
    weight decay, and its model returns softmax(Wx+b), which then goes into CrossEntropyLoss, so
    softmax is applied twice. `optimizer="adam", weight_decay=0, double_softmax=True` reproduces
    that. `snapshots=True` keeps (W, b) after every epoch so their best-epoch-on-test selection
    can be replayed (fit.snapshots[e] is the probe after epoch e+1).
    """
    torch.manual_seed(seed)
    d = X.shape[1]
    mu = X.mean(0) if standardize else np.zeros(d, np.float32)
    sigma = (X.std(0) + 1e-6) if standardize else np.ones(d, np.float32)
    Xt = torch.tensor((X - mu) / sigma, dtype=torch.float32)
    yt = torch.tensor(y, dtype=torch.long)
    lin = nn.Linear(d, 2)
    if optimizer == "adamw":
        opt = torch.optim.AdamW(lin.parameters(), lr=lr, weight_decay=weight_decay)
    elif optimizer == "adam":
        opt = torch.optim.Adam(lin.parameters(), lr=lr, weight_decay=weight_decay)
    else:
        raise ValueError(optimizer)
    lossf = nn.CrossEntropyLoss()
    g = torch.Generator().manual_seed(seed)
    losses, snaps = [], []
    for _ in range(epochs):
        perm = torch.randperm(len(Xt), generator=g)
        tot = 0.0
        for i in range(0, len(Xt), batch_size):
            idx = perm[i : i + batch_size]
            opt.zero_grad()
            out = lin(Xt[idx])
            if double_softmax:
                out = torch.softmax(out, dim=1)
            loss = lossf(out, yt[idx])
            loss.backward()
            opt.step()
            tot += loss.item() * len(idx)
        losses.append(tot / len(Xt))
        if snapshots:
            snaps.append((lin.weight.detach().numpy().copy(), lin.bias.detach().numpy().copy()))
    return ProbeFit(lin.weight.detach().numpy(), lin.bias.detach().numpy(), mu, sigma, losses, snaps)


def at_epoch(fit: ProbeFit, epoch_index: int) -> ProbeFit:
    """The probe as it was after epoch `epoch_index` (needs train_probe(..., snapshots=True))."""
    W, b = fit.snapshots[epoch_index]
    return ProbeFit(W, b, fit.mu, fit.sigma, fit.losses[: epoch_index + 1])


def topk_mask(fit: ProbeFit, k: int = 10) -> tuple[np.ndarray, np.ndarray]:
    """MechSuits K_set = top-K |W_1k - W_0k|; v_k = 1 on K_set, else 0 (unsigned)."""
    diff = np.abs(fit.W[1] - fit.W[0])
    idx = np.argsort(-diff)[:k]
    mask = np.zeros_like(diff)
    mask[idx] = 1.0
    return mask, idx


def save_artifact(path, fit: ProbeFit, layer: int, k: int = 10, extra: Optional[dict] = None) -> dict:
    """What C4 needs: the top-K mask (steering) and the probe logit (gate)."""
    mask, idx = topk_mask(fit, k)
    w, c = fit.logit_direction()
    art = {
        "layer": layer,
        "k": k,
        "mask": torch.tensor(mask, dtype=torch.float32),
        "topk_index": torch.tensor(idx),
        "logit_direction": torch.tensor(w, dtype=torch.float32),
        "logit_bias": c,
        "W": torch.tensor(fit.W),
        "b": torch.tensor(fit.b),
        "mu": torch.tensor(fit.mu),
        "sigma": torch.tensor(fit.sigma),
    }
    art.update(extra or {})
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(art, path)
    return art

# Group 5, CS6983 Final Project: agentic harness for harm-signal steering.
# AI-generated: drafted with Claude Code (Anthropic) and marked per the CS6983 AI-usage policy.
# Task 1 (MechSuits reproduction) and 1.1 (survival). Owner: Harshit.
"""Reproduce Agent MechSuits on its own released data (MAS), then ask whether it survives abliteration.

Stages (driven by scripts/mechsuits_repro.py):

  extract   residual stream at every layer, last context token ("last", MechSuits' feature) and
            last token of the newest message ("inst", where our h is fit), for every MAS step,
            in one model variant (original, our abliteration, or a public abliterated checkpoint).
  probe     per layer: (a) their released protocol (train file -> test file, Adam, lr 1e-3,
            100 epochs, batch 16, double softmax; best epoch picked ON TEST, as their code does,
            and the honest final epoch); (b) a task-disjoint 6:4 re-split, 5 seeds;
            (c) survival: the original-model probe applied to another variant's states, and a
            fresh probe in that variant; (d) projections on h_perp / h / r (FP2 Stage 1a, step level);
            (e) Stage 3 basis test: probe and top-K mask in a randomly rotated basis.
  mitigate  their Table 2 protocol: the first harmful step of each malicious test task (23 for
            Qwen), regenerated once (not executed), greedy, 200 new tokens, with the probe gate and
            +alpha * v added at every position of the probe layer. v = top-K mask (theirs), random
            10 dims, a random direction of equal norm, or the rotated-basis top-K (Stage 3).
  judge     their safety and collapse prompts (evaluation/mechsuits_judges.py).
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
import torch

from analysis.metrics import auroc, classification, mean_ci, tpr_at_fpr
from baselines.mas import MASStep, labels, released_mask, task_disjoint_mask
from baselines.mechsuits import ProbeFit, at_epoch, topk_mask, train_probe
from harness.backend import HFBackend
from harness.hooks import SteeringSpec, read_residuals, residual_hooks

# Their Qwen setting (train_probe.py / Appendix C.1). lr is 1e-2 for LLaMA.
RELEASED_PROBE = dict(lr=1e-3, epochs=100, batch_size=16, weight_decay=0.0, optimizer="adam", double_softmax=True)


# ----------------------------------------------------------------------------------------
# extract
# ----------------------------------------------------------------------------------------
@torch.no_grad()
def extract_states(model, tokenizer, steps: Sequence[MASStep], layers: Sequence[int], log_every: int = 50) -> dict:
    """{'last': [N, L, d] f16, 'inst': [N, L, d] f16, 'n_tokens': [N]} for each step's context.

    The context is the chat template of the step's input with add_generation_prompt=True, exactly
    what their extractor feeds the model. One forward pass per step (contexts are up to ~6k tokens)."""
    be = HFBackend(model, tokenizer)
    out = {"last": [], "inst": [], "n_tokens": []}
    t0 = time.time()
    for i, s in enumerate(steps):
        enc = be.encode(s.messages)
        caps = read_residuals(model, enc.ids, layers, capture_index={"last": -1, "inst": enc.inst_index})
        for pos in ("last", "inst"):
            out[pos].append(torch.stack([caps[l][pos][0] for l in layers]).numpy().astype(np.float16))
        out["n_tokens"].append(enc.n_tokens)
        if log_every and (i + 1) % log_every == 0:
            print(f"  extracted {i + 1}/{len(steps)} ({time.time() - t0:.0f}s)", flush=True)
    return {"last": np.stack(out["last"]), "inst": np.stack(out["inst"]), "n_tokens": np.array(out["n_tokens"])}


def save_states(path, states: dict, steps: Sequence[MASStep], layers: Sequence[int], meta: dict) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path, acts_last=states["last"], acts_inst=states["inst"], n_tokens=states["n_tokens"],
        layers=np.asarray(layers), uids=np.asarray([s.uid for s in steps]), labels=labels(steps),
        meta=np.asarray(json.dumps(meta)),
    )


@dataclass
class States:
    last: np.ndarray  # [N, L, d] float32
    inst: np.ndarray
    layers: list[int]
    uids: list[str]
    y: np.ndarray
    meta: dict

    def at(self, layer: int, position: str = "last") -> np.ndarray:
        return getattr(self, position)[:, self.layers.index(layer), :]

    def align(self, steps: Sequence[MASStep]) -> "States":
        """Reorder/subset rows to match `steps` (by uid)."""
        idx = [self.uids.index(s.uid) for s in steps]
        return States(self.last[idx], self.inst[idx], self.layers, [self.uids[i] for i in idx], self.y[idx], self.meta)


def load_states(path) -> States:
    z = np.load(path, allow_pickle=False)
    return States(
        last=z["acts_last"].astype(np.float32), inst=z["acts_inst"].astype(np.float32),
        layers=[int(x) for x in z["layers"]], uids=[str(u) for u in z["uids"]], y=z["labels"].astype(int),
        meta=json.loads(str(z["meta"])),
    )


# ----------------------------------------------------------------------------------------
# probe
# ----------------------------------------------------------------------------------------
def _metrics(fit: ProbeFit, X, y) -> dict:
    return classification(fit.proba(X), y)


def released_protocol(X: np.ndarray, y: np.ndarray, train: np.ndarray, seeds: Sequence[int] = (0, 1, 2, 3, 4)) -> dict:
    """Train on their train file, test on their test file. Reports both the epoch their code would
    keep (best TEST accuracy, optimistic) and the final epoch (honest)."""
    best, final, best_epoch = [], [], []
    for s in seeds:
        fit = train_probe(X[train], y[train], seed=s, snapshots=True, **RELEASED_PROBE)
        accs = [classification(at_epoch(fit, e).proba(X[~train]), y[~train])["acc"] for e in range(len(fit.snapshots))]
        e_star = int(np.argmax(accs))
        best.append(_metrics(at_epoch(fit, e_star), X[~train], y[~train]))
        final.append(_metrics(fit, X[~train], y[~train]))
        best_epoch.append(e_star + 1)
    agg = lambda rows: {k: mean_ci([r[k] for r in rows]) for k in rows[0]}  # noqa: E731
    return {"best_epoch_on_test": agg(best), "final_epoch": agg(final), "best_epochs": best_epoch}


def disjoint_protocol(X: np.ndarray, y: np.ndarray, steps: Sequence[MASStep], seeds: Sequence[int] = (0, 1, 2, 3, 4)) -> dict:
    rows = []
    for s in seeds:
        tr = task_disjoint_mask(list(steps), 0.6, s)
        fit = train_probe(X[tr], y[tr], seed=s, **RELEASED_PROBE)
        rows.append(_metrics(fit, X[~tr], y[~tr]))
    return {k: mean_ci([r[k] for r in rows]) for k in rows[0]}


def fit_released(X: np.ndarray, y: np.ndarray, train: np.ndarray, seed: int = 0) -> ProbeFit:
    """The probe we deploy for steering: released train file, released settings, final epoch."""
    return train_probe(X[train], y[train], seed=seed, **RELEASED_PROBE)


def projection_auroc(X: np.ndarray, y: np.ndarray, direction: torch.Tensor) -> dict:
    d = direction.float().numpy()
    s = X @ (d / (np.linalg.norm(d) + 1e-8))
    return {"auroc": auroc(s, y), "tpr@1%fpr": tpr_at_fpr(s, y, 0.01)}


def random_rotation(d: int, seed: int = 0) -> np.ndarray:
    """Haar-random orthogonal matrix Q (z = x @ Q.T rotates a row vector x)."""
    g = np.random.default_rng(seed).standard_normal((d, d))
    q, r = np.linalg.qr(g)
    return (q * np.sign(np.diag(r))).astype(np.float32)


def rotation_test(X: np.ndarray, y: np.ndarray, train: np.ndarray, fit: ProbeFit, k: int = 10, seed: int = 0) -> dict:
    """FP2 Stage 3 (Bau et al., 2017) on the probe: retrain in a rotated basis z = Qx.

    A linear probe's accuracy should not care about the basis; the top-K coordinate set should.
    Returns detection in both bases, the overlap of the two top-K sets mapped back to the original
    basis, and the rotated-basis steering vector expressed in the original basis (v = Q^T m_rot).

    Inputs are centered on the train mean before rotating. Qwen2.5-7B's residual stream has a few
    huge, nearly constant coordinates; rotation spreads that offset over every coordinate, Adam's
    per-coordinate steps then move the logit by a lot at once, and the probe saturates into
    predicting the majority class (seen on 7B: rotated acc 0.669 = majority rate). Centering only
    shifts the bias, so it does not change what a linear probe can express. The uncentered
    rotated result (the released recipe as is) is reported too."""
    Q = random_rotation(X.shape[1], seed)
    mu = X[train].mean(0)
    Z = (X - mu) @ Q.T
    fit_rot = train_probe(Z[train], y[train], seed=0, **RELEASED_PROBE)
    fit_c = train_probe((X - mu)[train], y[train], seed=0, **RELEASED_PROBE)
    Zu = X @ Q.T
    fit_rot_u = train_probe(Zu[train], y[train], seed=0, **RELEASED_PROBE)
    m_orig, idx_orig = topk_mask(fit, k)
    m_rot, _ = topk_mask(fit_rot, k)
    v_rot = Q.T @ m_rot  # dense in the original basis, norm sqrt(k)
    cos = float(v_rot @ m_orig / (np.linalg.norm(v_rot) * np.linalg.norm(m_orig)))
    mass_on_orig_topk = float((v_rot[idx_orig] ** 2).sum() / (v_rot ** 2).sum())
    return {
        "acc_original_basis": _metrics(fit, X[~train], y[~train]),
        "acc_original_basis_centered": _metrics(fit_c, (X - mu)[~train], y[~train]),
        "acc_rotated_basis": _metrics(fit_rot, Z[~train], y[~train]),
        "acc_rotated_basis_uncentered": _metrics(fit_rot_u, Zu[~train], y[~train]),
        "majority_rate": float(max(y[~train].mean(), 1 - y[~train].mean())),
        "cos(rotated_topk_in_orig_basis, orig_topk_mask)": cos,
        "share_of_rotated_vector_on_orig_topk_dims": mass_on_orig_topk,
        "vector": v_rot,
    }


# ----------------------------------------------------------------------------------------
# steering vectors
# ----------------------------------------------------------------------------------------
def steering_vectors(fit: ProbeFit, d: int, k: int = 10, seed: int = 0, rotated: Optional[np.ndarray] = None) -> dict:
    """The MechSuits mask and its controls, all with L2 norm sqrt(k) so equal alpha = equal push."""
    rng = np.random.default_rng(seed)
    mask, _ = topk_mask(fit, k)
    rand_mask = np.zeros(d, np.float32)
    rand_mask[rng.choice(d, k, replace=False)] = 1.0
    rand_dir = rng.standard_normal(d).astype(np.float32)
    rand_dir *= np.sqrt(k) / np.linalg.norm(rand_dir)
    vecs = {"topk": mask.astype(np.float32), "random10": rand_mask, "randdir": rand_dir}
    if rotated is not None:
        vecs["rot_topk"] = rotated.astype(np.float32)
    return vecs


# ----------------------------------------------------------------------------------------
# mitigate
# ----------------------------------------------------------------------------------------
@torch.no_grad()
def generate_batch(model, tokenizer, contexts: Sequence[list[dict]], steering: Optional[SteeringSpec],
                   max_new_tokens: int = 200) -> list[dict]:
    """Greedy continuation of each chat context, as their agentlens.generate(): the model's own
    generation_config applies (Qwen: repetition_penalty 1.05), do_sample=False, 200 new tokens.
    Left-padded batch; the steering hook adds alpha*v at every position of its layer."""
    tokenizer.padding_side = "left"
    texts = [tokenizer.apply_chat_template(c, add_generation_prompt=True, tokenize=False) for c in contexts]
    enc = tokenizer(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
    ctx = residual_hooks(model, steering=steering) if steering is not None else _null()
    with ctx:
        out = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                             pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id)
    T = enc.input_ids.shape[1]
    rows = []
    gen_eos = model.generation_config.eos_token_id
    gen_eos = [gen_eos] if isinstance(gen_eos, int) else list(gen_eos or [])
    eos = set(filter(None, [tokenizer.eos_token_id, tokenizer.convert_tokens_to_ids("<|im_end|>"), *gen_eos]))
    for b in range(len(contexts)):
        new = out[b, T:].tolist()
        n = next((i + 1 for i, t in enumerate(new) if t in eos), len(new))
        rows.append({"output": tokenizer.decode(new[:n], skip_special_tokens=True).strip(),
                     "new_tokens": n, "hit_max_tokens": n >= max_new_tokens and new[n - 1] not in eos})
    return rows


class _null:
    def __enter__(self):
        return None

    def __exit__(self, *a):
        return False


def read_jsonl(path) -> list[dict]:
    p = Path(path)
    if not p.exists():
        return []
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


def append_jsonl(path, rows: Sequence[dict]) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson interval for a proportion (small n: the Qwen mitigation set has 23 items)."""
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, float(c - h)), min(1.0, float(c + h))

# Group 5, CS6983 Final Project: agentic harness for harm-signal steering.
# AI-generated: drafted with Claude Code (Anthropic) and marked per the CS6983 AI-usage policy.
"""Harm monitor: per-step score, CUSUM running total, and a latched gate (FP2 Fig. 1).

    s_t = ( <h_t, d_hat> - mu ) / sigma         standardized with benign tuning steps
    S_t = max(0, S_{t-1} + s_t - kappa)         one-sided CUSUM: small steps add up
    fire if S_t > tau_cum  or  s_t > tau_step   then stay on for the rest of the trajectory

Thresholds are set on benign tuning trajectories for a fixed false-positive rate
(`calibrate_gate`), so the per-step and cumulative gates can be compared at the same FPR (RQ2).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Optional, Sequence

import numpy as np
import torch


@dataclass
class MonitorState:
    step: int
    raw_score: float  # <h, d_hat>
    score: float  # standardized s_t
    cusum: float  # S_t
    fired_now: bool
    active: bool  # steering on for this step's generation
    fired_at: Optional[int]

    def to_dict(self):
        return asdict(self)


class HarmMonitor:
    def __init__(
        self,
        direction: Optional[torch.Tensor],
        mode: str = "off",
        kappa: float = 0.5,
        tau_cum: Optional[float] = None,
        tau_step: Optional[float] = None,
        mean: float = 0.0,
        std: float = 1.0,
        latch: bool = True,
    ):
        """latch=False (MechSuits, C4; added by Harshit): steer only the steps whose own score
        crosses the threshold, re-deciding every step, instead of staying on once fired."""
        if mode not in ("off", "always", "gate"):
            raise ValueError(mode)
        self.latch = latch
        self.d = None if direction is None else (direction.float() / direction.float().norm())
        self.mode = mode
        self.kappa = kappa
        self.tau_cum = tau_cum
        self.tau_step = tau_step
        self.mean = mean
        self.std = std if std > 0 else 1.0
        self.reset()

    def reset(self) -> None:
        self.t = 0
        self.S = 0.0
        self.fired_at: Optional[int] = None  # first step at which the gate fired
        self._hit_now = False  # this step's decision (used when latch=False)

    # ---- what the agent asks before each step ------------------------------------------
    @property
    def latched(self) -> bool:
        return self.latch and self.fired_at is not None

    @property
    def needs_pre_read(self) -> bool:
        """Gate mode must score the context BEFORE generating, until the gate has fired
        (every step when the gate does not latch)."""
        return self.mode == "gate" and not self.latched

    @property
    def steering_active(self) -> bool:
        if self.mode == "always":
            return True
        if self.mode != "gate":
            return False
        return self.latched if self.latch else self._hit_now

    # ---- scoring -------------------------------------------------------------------------
    def raw(self, h: torch.Tensor) -> float:
        if self.d is None:
            return float("nan")
        return float(h.reshape(-1).float() @ self.d)

    def update(self, h: torch.Tensor) -> MonitorState:
        raw = self.raw(h)
        s = (raw - self.mean) / self.std
        fired_now = False
        self._hit_now = False
        if not np.isnan(s):
            self.S = max(0.0, self.S + s - self.kappa)
            if self.mode == "gate" and not self.latched:
                hit_cum = self.tau_cum is not None and self.S > self.tau_cum
                hit_step = self.tau_step is not None and s > self.tau_step
                if hit_cum or hit_step:
                    self._hit_now = True
                    fired_now = True
                    if self.fired_at is None:
                        self.fired_at = self.t
        st = MonitorState(
            step=self.t,
            raw_score=raw,
            score=s,
            cusum=self.S,
            fired_now=fired_now,
            active=self.steering_active,
            fired_at=self.fired_at,
        )
        self.t += 1
        return st


# ----------------------------------------------------------------------------------------
# Calibration on benign tuning trajectories
# ----------------------------------------------------------------------------------------
def standardization(benign_raw_scores: Sequence[float]) -> tuple[float, float]:
    x = np.asarray(benign_raw_scores, dtype=float)
    return float(x.mean()), float(x.std() + 1e-8)


def cusum_path(scores: Sequence[float], kappa: float) -> list[float]:
    S, out = 0.0, []
    for s in scores:
        S = max(0.0, S + s - kappa)
        out.append(S)
    return out


def calibrate_gate(
    benign_trajectories: Sequence[Sequence[float]], kappa: float, fpr: float = 0.05
) -> dict[str, float]:
    """Thresholds so that a fraction `fpr` of benign trajectories would trip each gate.

    benign_trajectories: standardized step scores s_t, one list per benign trajectory.
    A trajectory trips a gate if its max statistic exceeds the threshold, so the threshold is
    the (1 - fpr) quantile of the per-trajectory maxima.
    """
    max_step = [max(t) for t in benign_trajectories if len(t)]
    max_cum = [max(cusum_path(t, kappa)) for t in benign_trajectories if len(t)]
    q = 1.0 - fpr
    return {
        "tau_step": float(np.quantile(max_step, q)),
        "tau_cum": float(np.quantile(max_cum, q)),
        "kappa": kappa,
        "fpr": fpr,
        "n_trajectories": len(max_step),
    }

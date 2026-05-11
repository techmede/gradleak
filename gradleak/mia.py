"""Membership inference attacks (MIA) against trained models.

Implements gradient-norm, loss-threshold, and LiRA-style likelihood-ratio MIA.
The detection harness is reproducible (fixed seeds, fixed thresholds) and emits
attack-success metrics matched to NIST AI RMF measurement guidance for
GOVERN-1.1, MEASURE-2.7 (privacy-leakage testing).

References
----------
Yeom et al. 2018  — loss-threshold MIA.
Carlini et al. 2022 — LiRA (likelihood ratio attack).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence, Tuple

import numpy as np


@dataclass
class MIAResult:
    attack: str
    auc: float
    tpr_at_low_fpr: float       # TPR at FPR = 0.01 (the metric that matters)
    threshold: float
    n_members: int
    n_non_members: int

    def to_dict(self) -> dict:
        return {
            "attack": self.attack,
            "auc": self.auc,
            "tpr_at_fpr_0.01": self.tpr_at_low_fpr,
            "threshold": self.threshold,
            "n_members": self.n_members,
            "n_non_members": self.n_non_members,
        }


def _roc(scores_member: np.ndarray, scores_non: np.ndarray) -> Tuple[
    np.ndarray, np.ndarray, np.ndarray, float
]:
    """Return (fpr, tpr, thresholds, auc). Higher score => more likely member."""
    y = np.concatenate([np.ones_like(scores_member), np.zeros_like(scores_non)])
    s = np.concatenate([scores_member, scores_non])
    order = np.argsort(-s)
    y_sorted = y[order]
    s_sorted = s[order]
    tps = np.cumsum(y_sorted)
    fps = np.cumsum(1 - y_sorted)
    P = max(int(y.sum()), 1)
    N = max(int(len(y) - y.sum()), 1)
    tpr = tps / P
    fpr = fps / N
    # AUC via trapezoid on (fpr, tpr); np.trapezoid is the NumPy 2.x name,
    # np.trapz is the legacy alias retained in NumPy <2.
    _trap = getattr(np, "trapezoid", getattr(np, "trapz", None))
    auc = float(_trap(np.concatenate([[0], tpr, [1]]),
                      np.concatenate([[0], fpr, [1]])))
    return fpr, tpr, s_sorted, auc


def _tpr_at_fpr(fpr: np.ndarray, tpr: np.ndarray, target: float) -> float:
    idx = np.searchsorted(fpr, target, side="right") - 1
    if idx < 0:
        return 0.0
    return float(tpr[idx])


def loss_threshold_attack(
    member_losses: np.ndarray, non_member_losses: np.ndarray
) -> MIAResult:
    """Yeom et al. 2018: members have lower loss than non-members."""
    # Convert to "higher = more likely member" by negating loss
    fpr, tpr, thr, auc = _roc(-member_losses, -non_member_losses)
    tpr_low = _tpr_at_fpr(fpr, tpr, 0.01)
    return MIAResult(
        attack="loss_threshold",
        auc=auc,
        tpr_at_low_fpr=tpr_low,
        threshold=float(-thr[np.searchsorted(fpr, 0.01, side="right") - 1])
        if len(thr) else 0.0,
        n_members=len(member_losses),
        n_non_members=len(non_member_losses),
    )


def gradient_norm_attack(
    member_grad_norms: np.ndarray, non_member_grad_norms: np.ndarray
) -> MIAResult:
    """Members have smaller gradient norms (model is closer to optimum on them)."""
    fpr, tpr, thr, auc = _roc(-member_grad_norms, -non_member_grad_norms)
    tpr_low = _tpr_at_fpr(fpr, tpr, 0.01)
    return MIAResult(
        attack="gradient_norm",
        auc=auc,
        tpr_at_low_fpr=tpr_low,
        threshold=float(-thr[np.searchsorted(fpr, 0.01, side="right") - 1])
        if len(thr) else 0.0,
        n_members=len(member_grad_norms),
        n_non_members=len(non_member_grad_norms),
    )


def lira_attack(
    target_losses: np.ndarray,
    shadow_in_losses: Sequence[np.ndarray],
    shadow_out_losses: Sequence[np.ndarray],
    is_member: np.ndarray,
) -> MIAResult:
    """LiRA (Carlini et al. 2022).

    For each example ``i``:
      - fit Gaussian over shadow_in_losses[i]  (members)  -> mu_in,  sd_in
      - fit Gaussian over shadow_out_losses[i] (non-mem) -> mu_out, sd_out
      - score(i) = log p(target_losses[i] | in) - log p(target_losses[i] | out)

    Higher score => more likely member.
    """
    if not (len(target_losses) == len(shadow_in_losses) == len(shadow_out_losses)
            == len(is_member)):
        raise ValueError("target / shadow / membership arrays must align")

    eps = 1e-6
    scores = np.zeros(len(target_losses))
    for i in range(len(target_losses)):
        in_l = np.asarray(shadow_in_losses[i], dtype=np.float64)
        out_l = np.asarray(shadow_out_losses[i], dtype=np.float64)
        mu_in, sd_in = in_l.mean(), in_l.std() + eps
        mu_out, sd_out = out_l.mean(), out_l.std() + eps
        x = float(target_losses[i])
        log_p_in = -0.5 * ((x - mu_in) / sd_in) ** 2 - np.log(sd_in)
        log_p_out = -0.5 * ((x - mu_out) / sd_out) ** 2 - np.log(sd_out)
        scores[i] = log_p_in - log_p_out

    member_scores = scores[is_member == 1]
    non_scores = scores[is_member == 0]
    fpr, tpr, thr, auc = _roc(member_scores, non_scores)
    return MIAResult(
        attack="lira",
        auc=auc,
        tpr_at_low_fpr=_tpr_at_fpr(fpr, tpr, 0.01),
        threshold=float(thr[np.searchsorted(fpr, 0.01, side="right") - 1])
        if len(thr) else 0.0,
        n_members=int(is_member.sum()),
        n_non_members=int((1 - is_member).sum()),
    )

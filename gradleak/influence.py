"""Influence functions via LiSSA (Linear time Stochastic Second-order Algorithm).

Implements the Koh & Liang (2017) influence-function estimator with the
LiSSA-style truncated Neumann-series Hessian-vector product approximation.
Backend-agnostic: works with any callable that returns scalar loss + gradient
w.r.t. a flat parameter vector.

Reference: Koh, P. W. & Liang, P. (2017). Understanding Black-box Predictions
via Influence Functions. ICML.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Iterable, List, Optional, Sequence, Tuple

import numpy as np


GradFn = Callable[[np.ndarray, dict], np.ndarray]
HvpFn = Callable[[np.ndarray, np.ndarray, dict], np.ndarray]


@dataclass
class LiSSAConfig:
    """Hyper-parameters for the LiSSA inverse-HVP estimator.

    Attributes
    ----------
    damping:
        Tikhonov damping added to the Hessian for numerical stability.
        Typical range: 0.001 - 0.1.
    scale:
        Hessian scale factor; the Neumann series ``sum_i (I - H/scale)^i v``
        converges when ``scale`` upper-bounds the largest eigenvalue of H.
    recursion_depth:
        Number of stochastic Neumann iterations. 100 - 5000 typical.
    n_repeats:
        Number of independent LiSSA chains to average for variance reduction.
    """

    damping: float = 0.01
    scale: float = 25.0
    recursion_depth: int = 500
    n_repeats: int = 1


def inverse_hvp_lissa(
    v: np.ndarray,
    hvp_fn: HvpFn,
    train_batches: Sequence[dict],
    config: LiSSAConfig = LiSSAConfig(),
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """Estimate ``H^{-1} v`` via the LiSSA recursion.

    The recursion is::

        h_0 = v
        h_{j+1} = v + (I - H/scale) h_j - (damping/scale) h_j

    which is the standard Neumann series for ``(H + damping*I)^{-1} v`` after
    rescaling. ``train_batches`` provides minibatches that the user-supplied
    ``hvp_fn`` consumes to form a stochastic Hessian-vector product.
    """
    if rng is None:
        rng = np.random.default_rng(0)
    if len(train_batches) == 0:
        raise ValueError("need at least one training batch")
    avg = np.zeros_like(v)
    for _ in range(config.n_repeats):
        cur = v.copy()
        for _ in range(config.recursion_depth):
            batch = train_batches[int(rng.integers(0, len(train_batches)))]
            hv = hvp_fn(cur, batch, {})
            cur = (
                v
                + cur
                - hv / config.scale
                - (config.damping / config.scale) * cur
            )
        avg += cur / config.scale
    return avg / config.n_repeats


def influence_score(
    test_grad: np.ndarray,
    train_grad: np.ndarray,
    inv_hvp_test: np.ndarray,
) -> float:
    """Compute ``-(test_grad)^T H^{-1} (train_grad)`` ≈ influence of one train
    point on the loss at one test point. We pass ``inv_hvp_test`` precomputed
    for efficiency when scoring many train points against one test point."""
    return float(-np.dot(inv_hvp_test, train_grad))


def top_influential(
    test_grad: np.ndarray,
    train_grads: Iterable[np.ndarray],
    hvp_fn: HvpFn,
    train_batches: Sequence[dict],
    k: int = 10,
    config: LiSSAConfig = LiSSAConfig(),
) -> List[Tuple[int, float]]:
    """Return the top-k training indices by absolute influence on a test loss."""
    inv = inverse_hvp_lissa(test_grad, hvp_fn, train_batches, config)
    scores: List[Tuple[int, float]] = []
    for i, g in enumerate(train_grads):
        scores.append((i, influence_score(test_grad, g, inv)))
    scores.sort(key=lambda x: -abs(x[1]))
    return scores[:k]

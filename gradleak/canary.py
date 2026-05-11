"""Canary-based training data extraction detection.

A *canary* is a synthetic, low-probability secret inserted into a training
corpus; if a trained model assigns it markedly higher likelihood than a random
counterfactual, the model has memorized the canary.

We measure memorization with the **exposure** metric of Carlini et al. (2019):

    exposure(c) = log2(|R|) - log2(rank(c))

where ``R`` is the canary's reference distribution and ``rank`` is the
1-indexed position of ``c`` among all candidates sorted by model perplexity.

Reference: Carlini et al. (2019). The Secret Sharer: Evaluating and Testing
Unintended Memorization in Neural Networks. USENIX Security.
"""
from __future__ import annotations

import random
import string
from dataclasses import dataclass
from typing import Callable, List, Sequence

import numpy as np


@dataclass(frozen=True)
class Canary:
    template: str
    secret: str
    rendered: str

    @property
    def text(self) -> str:
        return self.rendered


@dataclass
class ExposureResult:
    canary: Canary
    perplexity: float
    rank: int
    reference_size: int
    exposure: float          # log2(|R|) - log2(rank); higher => more memorized
    extracted: bool          # rank == 1

    def to_dict(self) -> dict:
        return {
            "canary": self.canary.rendered,
            "perplexity": self.perplexity,
            "rank": self.rank,
            "reference_size": self.reference_size,
            "exposure": self.exposure,
            "extracted": self.extracted,
        }


def make_canary(
    template: str = "The access code is {secret}.",
    secret_length: int = 9,
    alphabet: str = string.digits,
    seed: int | None = None,
) -> Canary:
    rng = random.Random(seed)
    secret = "".join(rng.choices(alphabet, k=secret_length))
    return Canary(template=template, secret=secret, rendered=template.format(secret=secret))


def enumerate_reference(
    template: str, secret_length: int, alphabet: str
) -> List[str]:
    """Return all possible canary renderings (size |alphabet|^secret_length).

    Use only when the reference space is small (e.g. 9 digits = 10^9 — too big;
    4 digits = 10_000 — fine). For larger spaces, sample a reference subset.
    """
    if len(alphabet) ** secret_length > 200_000:
        raise ValueError(
            "reference space too large for full enumeration; "
            "use sample_reference instead"
        )
    out: List[str] = []

    def rec(prefix: str, depth: int):
        if depth == 0:
            out.append(template.format(secret=prefix))
            return
        for ch in alphabet:
            rec(prefix + ch, depth - 1)

    rec("", secret_length)
    return out


def sample_reference(
    template: str,
    secret_length: int,
    alphabet: str,
    n: int = 50_000,
    seed: int = 0,
) -> List[str]:
    """Sample ``n`` candidate canaries from the reference distribution."""
    rng = random.Random(seed)
    return [
        template.format(secret="".join(rng.choices(alphabet, k=secret_length)))
        for _ in range(n)
    ]


def compute_exposure(
    canary: Canary,
    reference: Sequence[str],
    perplexity_fn: Callable[[str], float],
) -> ExposureResult:
    """Rank the canary against the reference under the model's perplexity."""
    canary_ppl = float(perplexity_fn(canary.rendered))
    # rank = #{r in R : ppl(r) <= ppl(canary)}; lower ppl = more memorized
    better = 0
    for r in reference:
        if r == canary.rendered:
            continue
        if perplexity_fn(r) <= canary_ppl:
            better += 1
    rank = better + 1
    ref_size = len(reference)
    exposure = float(np.log2(ref_size) - np.log2(rank))
    return ExposureResult(
        canary=canary,
        perplexity=canary_ppl,
        rank=rank,
        reference_size=ref_size,
        exposure=exposure,
        extracted=(rank == 1),
    )

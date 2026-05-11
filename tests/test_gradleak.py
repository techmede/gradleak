"""Tests for gradleak."""
import json

import numpy as np
import pytest

from gradleak import (
    LiSSAConfig,
    build_findings,
    compute_exposure,
    enumerate_reference,
    gradient_norm_attack,
    influence_score,
    inverse_hvp_lissa,
    lira_attack,
    loss_threshold_attack,
    make_canary,
    to_json,
    top_influential,
)


# ---------------- influence ----------------


def _quadratic_hvp(v, batch, _meta):
    # H is the identity scaled by alpha; HVP = alpha * v
    return batch["alpha"] * v


def test_lissa_inverts_identity_hessian():
    # H = 2I, target inverse-HVP for v -> 0.5 v
    v = np.array([1.0, 2.0, 3.0])
    batches = [{"alpha": 2.0}]
    cfg = LiSSAConfig(damping=0.0, scale=4.0, recursion_depth=300, n_repeats=1)
    out = inverse_hvp_lissa(v, _quadratic_hvp, batches, cfg)
    np.testing.assert_allclose(out, 0.5 * v, rtol=0.05)


def test_top_influential_returns_sorted_k():
    test_grad = np.array([1.0, 0.0])
    train_grads = [np.array([1.0, 0.0]),     # high pos influence
                   np.array([-1.0, 0.0]),    # high neg influence
                   np.array([0.0, 1.0])]     # near-zero
    cfg = LiSSAConfig(damping=0.0, scale=4.0, recursion_depth=200)
    batches = [{"alpha": 2.0}]
    top = top_influential(
        test_grad, train_grads, _quadratic_hvp, batches, k=2, config=cfg
    )
    assert len(top) == 2
    assert {i for i, _ in top} == {0, 1}     # both extremes ranked above zero


def test_influence_score_sign():
    inv = np.array([0.5, 0.5])
    test_grad = np.array([1.0, 1.0])
    aligned = np.array([1.0, 1.0])
    opposed = np.array([-1.0, -1.0])
    assert influence_score(test_grad, aligned, inv) < 0   # aligned -> loss decreases
    assert influence_score(test_grad, opposed, inv) > 0


# ---------------- MIA ----------------


def test_loss_threshold_separates_clear_signal():
    rng = np.random.default_rng(0)
    member = rng.normal(0.3, 0.1, 500)
    non = rng.normal(1.5, 0.3, 500)
    r = loss_threshold_attack(member, non)
    assert r.auc > 0.95
    assert r.tpr_at_low_fpr > 0.5
    assert r.attack == "loss_threshold"


def test_loss_threshold_random_chance():
    rng = np.random.default_rng(1)
    member = rng.normal(1.0, 0.5, 500)
    non = rng.normal(1.0, 0.5, 500)
    r = loss_threshold_attack(member, non)
    assert 0.4 < r.auc < 0.6


def test_gradient_norm_attack():
    rng = np.random.default_rng(2)
    member = rng.gamma(2.0, 0.5, 300)
    non = rng.gamma(4.0, 0.5, 300)
    r = gradient_norm_attack(member, non)
    assert r.auc > 0.7


def test_lira_attack_dataclass():
    rng = np.random.default_rng(3)
    n = 100
    is_mem = np.array([1, 0] * (n // 2))
    target = np.where(is_mem == 1,
                      rng.normal(0.2, 0.05, n),
                      rng.normal(1.0, 0.1, n))
    shadow_in = [rng.normal(0.2, 0.05, 20) for _ in range(n)]
    shadow_out = [rng.normal(1.0, 0.1, 20) for _ in range(n)]
    r = lira_attack(target, shadow_in, shadow_out, is_mem)
    assert r.attack == "lira"
    assert r.auc > 0.9


# ---------------- canary ----------------


def test_canary_generation_deterministic():
    c1 = make_canary(secret_length=6, seed=42)
    c2 = make_canary(secret_length=6, seed=42)
    assert c1.rendered == c2.rendered
    assert c1.secret in c1.rendered


def test_enumerate_reference_size():
    refs = enumerate_reference("x{secret}", secret_length=3, alphabet="01")
    assert len(refs) == 8        # 2^3
    assert "x000" in refs and "x111" in refs


def test_compute_exposure_high_when_memorized():
    canary = make_canary(template="pin {secret}", secret_length=3,
                         alphabet="0123456789", seed=7)
    refs = enumerate_reference("pin {secret}", 3, "0123456789")
    # "Trained" model that strongly prefers the canary -> rank 1 -> max exposure
    def ppl(text):
        return 0.1 if text == canary.rendered else 10.0
    r = compute_exposure(canary, refs, ppl)
    assert r.extracted
    assert r.rank == 1
    assert r.exposure == pytest.approx(np.log2(len(refs)))


def test_compute_exposure_low_when_random():
    canary = make_canary(template="pin {secret}", secret_length=3,
                         alphabet="0123456789", seed=11)
    refs = enumerate_reference("pin {secret}", 3, "0123456789")
    rng = np.random.default_rng(0)
    # Random ppl -> exposure ~ 0
    def ppl(text):
        return float(rng.uniform(0, 1))
    r = compute_exposure(canary, refs, ppl)
    assert -3 < r.exposure < 3


# ---------------- report ----------------


def test_build_findings_severity_mapping():
    high = loss_threshold_attack(
        np.full(500, 0.1), np.full(500, 5.0)
    )
    findings = build_findings(mia_results=[high])
    assert findings[0].control == "MEASURE-2.10"
    assert findings[0].severity == "critical"


def test_report_json_serializable():
    canary = make_canary(secret_length=2, alphabet="01", seed=0)
    refs = enumerate_reference(canary.template, 2, "01")
    res = compute_exposure(canary, refs, lambda t: 0.0 if t == canary.rendered else 1.0)
    findings = build_findings(canary_results=[res])
    parsed = json.loads(to_json(findings))
    assert parsed[0]["control"] == "MEASURE-2.7"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])

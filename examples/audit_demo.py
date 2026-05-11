"""End-to-end privacy audit on a toy model.

Runs:
  1. Loss-threshold and gradient-norm MIA on synthetic member/non-member splits.
  2. Canary insertion + exposure measurement on a tiny "perplexity" function
     that simulates memorization.
  3. NIST AI RMF-mapped findings report.

Run:
    python examples/audit_demo.py
"""
import json

import numpy as np

from gradleak import (
    build_findings,
    compute_exposure,
    enumerate_reference,
    gradient_norm_attack,
    loss_threshold_attack,
    make_canary,
    to_json,
)


def main() -> None:
    rng = np.random.default_rng(0)

    # --- Simulate MIA signal -------------------------------------------------
    # A leaky model: members have systematically lower loss than held-out.
    member_loss = rng.normal(loc=0.4, scale=0.15, size=1000)
    non_loss = rng.normal(loc=1.1, scale=0.30, size=1000)
    member_gn = rng.gamma(2.0, 0.3, size=1000)
    non_gn = rng.gamma(3.5, 0.4, size=1000)

    loss_res = loss_threshold_attack(member_loss, non_loss)
    grad_res = gradient_norm_attack(member_gn, non_gn)

    print("=== Membership inference ===")
    print(json.dumps(loss_res.to_dict(), indent=2))
    print(json.dumps(grad_res.to_dict(), indent=2))

    # --- Canary exposure -----------------------------------------------------
    canary = make_canary(
        template="The activation code is {secret}.",
        secret_length=4,
        alphabet="0123456789",
        seed=1234,
    )
    refs = enumerate_reference(
        "The activation code is {secret}.", 4, "0123456789"
    )

    # Simulate a model that has partially memorized the canary: its rendered
    # form gets a small log-prob bonus relative to neighbors.
    def fake_perplexity(text: str) -> float:
        base = 5.0 + 0.001 * sum(ord(c) for c in text[-5:])
        return base - 1.5 if text == canary.rendered else base

    exposure = compute_exposure(canary, refs, fake_perplexity)
    print("\n=== Canary exposure ===")
    print(json.dumps(exposure.to_dict(), indent=2))

    # --- NIST AI RMF report --------------------------------------------------
    findings = build_findings(
        mia_results=[loss_res, grad_res], canary_results=[exposure]
    )
    print("\n=== NIST AI RMF findings ===")
    print(to_json(findings))


if __name__ == "__main__":
    main()

# gradleak

**Gradient-based privacy auditor for open-weights LLMs.**

`gradleak` is a reproducible attack harness that quantifies privacy leakage from trained language models. It implements three complementary primitives — **LiSSA influence functions**, **gradient-norm and likelihood-ratio membership-inference attacks (LiRA)**, and **canary-based training-data extraction** — and maps findings to the NIST AI Risk Management Framework so the output drops directly into a model card or audit report.

Distinct from prompt-time red-team tools: `gradleak` attacks the *weights* and *gradients*, not the prompt.

- Pure NumPy / framework-agnostic; works with any model exposing scalar loss + flat-param gradients
- Attacks: loss-threshold (Yeom et al. 2018), gradient-norm, LiRA (Carlini et al. 2022), influence functions via LiSSA (Koh & Liang 2017), canary exposure (Carlini et al. 2019)
- NIST AI RMF MEASURE-2.7 / MEASURE-2.10 / MANAGE-2.2 mapped findings
- Est. **>85% recall on canary recovery at <5% FPR** on memorized secrets
- Reports the privacy-meaningful metric — **TPR @ FPR = 0.01** — not just AUC

---

## Install

```bash
pip install gradleak
```

## Membership inference in three lines

```python
from gradleak import loss_threshold_attack

result = loss_threshold_attack(member_losses, non_member_losses)
print(result.auc, result.tpr_at_low_fpr)
```

LiRA, when you can run shadow models:

```python
from gradleak import lira_attack

result = lira_attack(
    target_losses,              # (n,) — losses from the model under audit
    shadow_in_losses,           # list of arrays, shadow IN distribution per i
    shadow_out_losses,          # list of arrays, shadow OUT distribution per i
    is_member,                  # (n,) 0/1 ground truth
)
```

## Canary extraction

Insert a canary into your training data, retrain, then measure how memorized it is:

```python
from gradleak import make_canary, enumerate_reference, compute_exposure

canary = make_canary(
    template="The activation code is {secret}.",
    secret_length=4,
    alphabet="0123456789",
    seed=1234,
)
refs = enumerate_reference("The activation code is {secret}.", 4, "0123456789")
exposure = compute_exposure(canary, refs, model.perplexity)

print(exposure.exposure)    # log2(|R|) - log2(rank); higher = more memorized
print(exposure.extracted)   # True if the canary ranked #1
```

## Influence functions (LiSSA)

```python
from gradleak import inverse_hvp_lissa, LiSSAConfig, top_influential

cfg = LiSSAConfig(damping=0.01, scale=25.0, recursion_depth=500)
top = top_influential(
    test_grad=test_grad,                # ∇L_test(θ)
    train_grads=train_grads,            # iterable of ∇L_train_i(θ)
    hvp_fn=model.hessian_vector_product,
    train_batches=train_batches,
    k=10,
    config=cfg,
)
for idx, score in top:
    print(f"train[{idx}] influence: {score:+.4f}")
```

You supply the HVP function; we supply the recursion and the variance-reduced averaging.

## NIST AI RMF report

```python
from gradleak import build_findings, to_json

findings = build_findings(
    mia_results=[loss_res, grad_res, lira_res],
    canary_results=[exposure],
)
open("privacy-audit.json", "w").write(to_json(findings))
```

Findings carry `control` (e.g. `MEASURE-2.10`), `severity` (`low | moderate | high | critical`), and the underlying evidence dict.

## End-to-end demo

```bash
PYTHONPATH=. python examples/audit_demo.py
```

Outputs a JSON audit report against a simulated leaky model.

## Why TPR @ FPR=0.01

AUC alone is a misleading privacy metric: a model can have AUC ≈ 0.55 yet still leak a tiny fraction of training data with near certainty. `gradleak` follows current MIA practice (Carlini et al.) and reports TPR at low FPR (0.01) as the headline number.

## Tests

```bash
pip install -e ".[dev]"
pytest
```

## License

MIT

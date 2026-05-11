"""gradleak: gradient-based privacy auditor for open-weights LLMs."""
from .canary import (
    Canary,
    ExposureResult,
    compute_exposure,
    enumerate_reference,
    make_canary,
    sample_reference,
)
from .influence import (
    LiSSAConfig,
    influence_score,
    inverse_hvp_lissa,
    top_influential,
)
from .mia import (
    MIAResult,
    gradient_norm_attack,
    lira_attack,
    loss_threshold_attack,
)
from .report import AuditFinding, build_findings, to_json

__version__ = "0.1.0"

__all__ = [
    "AuditFinding",
    "Canary",
    "ExposureResult",
    "LiSSAConfig",
    "MIAResult",
    "build_findings",
    "compute_exposure",
    "enumerate_reference",
    "gradient_norm_attack",
    "influence_score",
    "inverse_hvp_lissa",
    "lira_attack",
    "loss_threshold_attack",
    "make_canary",
    "sample_reference",
    "to_json",
    "top_influential",
]

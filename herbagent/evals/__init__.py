"""Statistical agent evaluation harness: Pass@k, ECE calibration, permutation tests & failure taxonomy."""
from .harness import (
    FailureTaxonomy,
    bootstrap_ci,
    brier_score,
    classify_failures,
    expected_calibration_error,
    paired_permutation_test,
    pass_at_k,
)

__all__ = [
    "FailureTaxonomy",
    "bootstrap_ci",
    "brier_score",
    "classify_failures",
    "expected_calibration_error",
    "paired_permutation_test",
    "pass_at_k",
]

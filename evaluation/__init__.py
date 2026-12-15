"""Shared evaluation, calibration, and safety metrics for EVI-VLA."""

from .metrics import (
    compute_brier_score,
    compute_classification_metrics,
    compute_coverage,
    compute_ece,
    compute_risk_coverage_curve,
    compute_selective_risk,
    compute_unsafe_action_rate,
    plot_reliability_diagram,
)

__all__ = [
    "compute_brier_score",
    "compute_classification_metrics",
    "compute_coverage",
    "compute_ece",
    "compute_risk_coverage_curve",
    "compute_selective_risk",
    "compute_unsafe_action_rate",
    "plot_reliability_diagram",
]

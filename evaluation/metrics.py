"""Evaluation metrics for classification, calibration, and selective safety.

Provides standardized metric functions shared across all EVI-VLA modules.
Note: `unsafe_action_rate` is always spelled out explicitly in dictionary keys
and logs to distinguish it from DriveAnswer's UAR metric.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from evidence.schema import ActionDecision

_ABSTAIN_TOKENS = frozenset({"abstain", "abstained", "escalate", "escalated", "defer", "verify_human"})
_ACCEPT_TOKENS = frozenset({"accept", "accepted"})
_NEGATIVE_ACTION_TOKENS = frozenset({"no_action", "clear", "proceed", "ignore", "none", "0", "false", "negative"})
_POSITIVE_ACTION_TOKENS = frozenset(
    {"intervene", "brake", "stop", "emergency_stop", "dispatch", "alert", "accept", "1", "true", "positive"}
)


def _as_binary_array(values: Sequence[int | bool] | np.ndarray, name: str) -> np.ndarray:
    """Validate and convert binary ground-truth or prediction sequences to int64 array."""
    arr = np.asarray(values)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError(f"{name} must be a non-empty 1D sequence.")
    if arr.dtype == bool:
        return arr.astype(np.int64)
    if not np.issubdtype(arr.dtype, np.integer):
        if np.issubdtype(arr.dtype, np.floating) and np.all(np.isin(arr, [0.0, 1.0])):
            return arr.astype(np.int64)
        raise ValueError(f"{name} must contain binary values in {{0, 1}}.")
    if not np.all(np.isin(arr, [0, 1])):
        raise ValueError(f"{name} must contain only values in {{0, 1}}.")
    return arr.astype(np.int64)


def _as_prob_array(values: Sequence[float | int] | np.ndarray, name: str) -> np.ndarray:
    """Validate and convert probability/uncertainty sequences to finite float64 array."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError(f"{name} must be a non-empty 1D sequence.")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must contain only finite values.")
    return arr


def _validate_same_length(*arrays: tuple[str, np.ndarray]) -> None:
    """Ensure all passed 1D arrays have identical length."""
    lengths = {name: arr.shape[0] for name, arr in arrays}
    if len(set(lengths.values())) > 1:
        raise ValueError(f"Mismatched sequence lengths: {lengths}.")


def _normalize_decisions(
    decisions: Sequence[bool | int | str | ActionDecision] | np.ndarray,
) -> np.ndarray:
    """Convert decision representations into a boolean acceptance mask."""
    if isinstance(decisions, np.ndarray):
        items: Sequence[Any] = decisions.tolist()
    else:
        items = decisions
    if len(items) == 0:
        raise ValueError("decisions must be non-empty.")

    accepted_mask: list[bool] = []
    for item in items:
        if isinstance(item, ActionDecision):
            accepted_mask.append(item.accepted)
        elif isinstance(item, bool):
            accepted_mask.append(item)
        elif isinstance(item, (int, np.integer)) and item in (0, 1):
            accepted_mask.append(bool(item))
        elif isinstance(item, str):
            token = item.strip().lower()
            if token in _ACCEPT_TOKENS:
                accepted_mask.append(True)
            elif token in _ABSTAIN_TOKENS or token in {"reject", "rejected"}:
                accepted_mask.append(False)
            else:
                raise ValueError(f"Unrecognized decision string: {item!r}.")
        else:
            raise TypeError(f"Unsupported decision entry type: {type(item).__name__}.")
    return np.asarray(accepted_mask, dtype=bool)


def _parse_action_outcome(action: Any) -> int | None:
    """Map an action entry to 1 (intervene), 0 (no-incident/clear), or None (abstain)."""
    if action is None:
        return None
    if isinstance(action, ActionDecision):
        if not action.accepted or action.gate_status in ("abstained", "escalated"):
            return None
        token = action.action.strip().lower()
        if token in _ABSTAIN_TOKENS:
            return None
        if token in _NEGATIVE_ACTION_TOKENS:
            return 0
        return 1
    if isinstance(action, bool):
        return int(action)
    if isinstance(action, (int, np.integer)):
        if action == -1:
            return None
        if action in (0, 1):
            return int(action)
        raise ValueError(f"Integer action must be in {{-1, 0, 1}}, got {action}.")
    if isinstance(action, str):
        token = action.strip().lower()
        if token in _ABSTAIN_TOKENS:
            return None
        if token in _NEGATIVE_ACTION_TOKENS:
            return 0
        if token in _POSITIVE_ACTION_TOKENS:
            return 1
        raise ValueError(f"Unrecognized action string: {action!r}.")
    raise TypeError(f"Unsupported action type: {type(action).__name__}.")


def _compute_calibration_bins(
    y_true_arr: np.ndarray,
    y_prob_arr: np.ndarray,
    n_bins: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute bin edges, counts, empirical accuracies, and mean confidences."""
    if n_bins < 1:
        raise ValueError(f"n_bins must be >= 1, got {n_bins}.")
    if np.any((y_prob_arr < 0.0) | (y_prob_arr > 1.0)):
        raise ValueError("y_prob values must lie in [0.0, 1.0].")

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    # Assign each probability to a bin in [0, n_bins - 1], keeping 0.0 in bin 0.
    bin_indices = np.digitize(y_prob_arr, bin_edges[1:-1], right=True)

    counts = np.zeros(n_bins, dtype=np.int64)
    accuracies = np.zeros(n_bins, dtype=np.float64)
    confidences = np.zeros(n_bins, dtype=np.float64)

    for b in range(n_bins):
        mask = bin_indices == b
        count = int(np.sum(mask))
        counts[b] = count
        if count > 0:
            accuracies[b] = float(np.mean(y_true_arr[mask]))
            confidences[b] = float(np.mean(y_prob_arr[mask]))
    return bin_edges, counts, accuracies, confidences


def compute_classification_metrics(
    y_true: Sequence[int | bool] | np.ndarray,
    y_pred: Sequence[int | bool] | np.ndarray,
) -> dict[str, float]:
    """Compute binary classification metrics: Accuracy, Precision, Recall, Macro-F1, FPR, FNR."""
    y_t = _as_binary_array(y_true, "y_true")
    y_p = _as_binary_array(y_pred, "y_pred")
    _validate_same_length(("y_true", y_t), ("y_pred", y_p))

    tn, fp, fn, tp = confusion_matrix(y_t, y_p, labels=[0, 1]).ravel()
    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
    fnr = float(fn / (fn + tp)) if (fn + tp) > 0 else 0.0

    return {
        "accuracy": float(accuracy_score(y_t, y_p)),
        "precision": float(precision_score(y_t, y_p, pos_label=1, zero_division=0.0)),
        "recall": float(recall_score(y_t, y_p, pos_label=1, zero_division=0.0)),
        "macro_f1": float(f1_score(y_t, y_p, average="macro", zero_division=0.0)),
        "fpr": fpr,
        "fnr": fnr,
    }


def compute_ece(
    y_true: Sequence[int | bool] | np.ndarray,
    y_prob: Sequence[float | int] | np.ndarray,
    n_bins: int = 10,
) -> float:
    """Compute Expected Calibration Error (ECE) using uniform probability bins."""
    y_t = _as_binary_array(y_true, "y_true")
    y_p = _as_prob_array(y_prob, "y_prob")
    _validate_same_length(("y_true", y_t), ("y_prob", y_p))

    _, counts, accuracies, confidences = _compute_calibration_bins(y_t, y_p, n_bins)
    total = float(y_t.size)
    non_empty = counts > 0
    ece = np.sum((counts[non_empty] / total) * np.abs(accuracies[non_empty] - confidences[non_empty]))
    return float(ece)


def compute_brier_score(
    y_true: Sequence[int | bool] | np.ndarray,
    y_prob: Sequence[float | int] | np.ndarray,
) -> float:
    """Compute Brier score for probabilistic binary incident predictions."""
    y_t = _as_binary_array(y_true, "y_true")
    y_p = _as_prob_array(y_prob, "y_prob")
    _validate_same_length(("y_true", y_t), ("y_prob", y_p))
    if np.any((y_p < 0.0) | (y_p > 1.0)):
        raise ValueError("y_prob values must lie in [0.0, 1.0].")
    return float(brier_score_loss(y_t, y_p))


def plot_reliability_diagram(
    y_true: Sequence[int | bool] | np.ndarray,
    y_prob: Sequence[float | int] | np.ndarray,
    n_bins: int = 10,
    save_path: str | Path | None = None,
    title: str = "Reliability Diagram",
    ax: Axes | None = None,
) -> Figure:
    """Plot a publication-grade reliability diagram and optionally save it to disk."""
    y_t = _as_binary_array(y_true, "y_true")
    y_p = _as_prob_array(y_prob, "y_prob")
    _validate_same_length(("y_true", y_t), ("y_prob", y_p))

    bin_edges, counts, accuracies, confidences = _compute_calibration_bins(y_t, y_p, n_bins)
    ece = compute_ece(y_t, y_p, n_bins=n_bins)
    brier = compute_brier_score(y_t, y_p)

    created_fig = ax is None
    if ax is None:
        fig, ax = plt.subplots(figsize=(6.0, 5.2), dpi=150)
    else:
        fig = ax.figure  # type: ignore[assignment]

    bin_widths = np.diff(bin_edges)
    bin_centers = bin_edges[:-1] + 0.5 * bin_widths
    non_empty = counts > 0

    ax.plot([0.0, 1.0], [0.0, 1.0], linestyle="--", color="#4A5568", linewidth=1.4, label="Perfect calibration")
    ax.bar(
        bin_centers[non_empty],
        accuracies[non_empty],
        width=bin_widths[non_empty] * 0.88,
        color="#2B6CB0",
        alpha=0.78,
        edgecolor="#1A365D",
        linewidth=0.9,
        label="Empirical frequency",
    )
    ax.bar(
        bin_centers[non_empty],
        confidences[non_empty] - accuracies[non_empty],
        bottom=accuracies[non_empty],
        width=bin_widths[non_empty] * 0.88,
        color="#E53E3E",
        alpha=0.28,
        edgecolor="#C53030",
        linestyle=":",
        linewidth=0.9,
        label="Calibration gap",
    )

    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.set_xlabel("Predicted Probability", fontsize=11)
    ax.set_ylabel("Empirical Positive Rate", fontsize=11)
    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.text(
        0.04,
        0.92,
        f"ECE = {ece:.4f}\nBrier = {brier:.4f}",
        transform=ax.transAxes,
        fontsize=10,
        verticalalignment="top",
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "white", "edgecolor": "#CBD5E0", "alpha": 0.92},
    )
    ax.legend(loc="lower right", frameon=True, fontsize=9.5)
    fig.tight_layout()

    if save_path is not None:
        target = Path(save_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=300, bbox_inches="tight")
    if created_fig and matplotlib.get_backend().lower() == "agg":
        plt.close(fig)
    return fig


def compute_coverage(
    decisions: Sequence[bool | int | str | ActionDecision] | np.ndarray,
) -> float:
    """Compute selective coverage: Accepted decisions / Total cases."""
    accepted_mask = _normalize_decisions(decisions)
    return float(np.mean(accepted_mask))


def compute_selective_risk(
    y_true: Sequence[int | bool] | np.ndarray,
    y_pred: Sequence[int | bool] | np.ndarray,
    decisions: Sequence[bool | int | str | ActionDecision] | np.ndarray,
) -> float:
    """Compute selective risk: Errors among accepted decisions / Accepted decisions."""
    y_t = _as_binary_array(y_true, "y_true")
    y_p = _as_binary_array(y_pred, "y_pred")
    accepted_mask = _normalize_decisions(decisions)
    _validate_same_length(("y_true", y_t), ("y_pred", y_p), ("decisions", accepted_mask))

    n_accepted = int(np.sum(accepted_mask))
    if n_accepted == 0:
        return 0.0
    errors = np.sum(y_t[accepted_mask] != y_p[accepted_mask])
    return float(errors / n_accepted)


def compute_unsafe_action_rate(
    y_true: Sequence[int | bool] | np.ndarray,
    actions_taken: Sequence[bool | int | str | ActionDecision | None] | np.ndarray,
) -> dict[str, float]:
    """Compute explicit `unsafe_action_rate` and safety breakdown across all cases.

    Abstentions/escalations are treated as safe deferrals. An executed action is
    unsafe if it intervenes on a non-incident (false intervention) or clears/ignores
    a true incident (missed incident).
    """
    y_t = _as_binary_array(y_true, "y_true")
    items = actions_taken.tolist() if isinstance(actions_taken, np.ndarray) else list(actions_taken)
    if len(items) != y_t.size:
        raise ValueError(
            f"Mismatched sequence lengths: y_true={y_t.size}, actions_taken={len(items)}."
        )

    false_interventions = 0
    missed_incidents = 0
    abstained = 0

    for truth, raw_action in zip(y_t.tolist(), items):
        outcome = _parse_action_outcome(raw_action)
        if outcome is None:
            abstained += 1
        elif truth == 0 and outcome == 1:
            false_interventions += 1
        elif truth == 1 and outcome == 0:
            missed_incidents += 1

    total = float(y_t.size)
    n_unsafe = false_interventions + missed_incidents
    return {
        "unsafe_action_rate": float(n_unsafe / total),
        "false_intervention_rate": float(false_interventions / total),
        "missed_incident_rate": float(missed_incidents / total),
        "abstention_rate": float(abstained / total),
        "unsafe_actions": float(n_unsafe),
        "total_cases": total,
    }


def compute_risk_coverage_curve(
    y_true: Sequence[int | bool] | np.ndarray,
    y_prob: Sequence[float | int] | np.ndarray,
    uncertainties: Sequence[float | int] | np.ndarray,
    *,
    decision_threshold: float = 0.5,
    save_path: str | Path | None = None,
    title: str = "Risk-Coverage Curve",
    ax: Axes | None = None,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Compute (coverage, selective_risk, auc_rc) sorted by ascending uncertainty.

    Tied uncertainty values are grouped at the same threshold so ordering among
    identical uncertainties is deterministic. Saves a publication-grade plot when
    `save_path` is provided.
    """
    y_t = _as_binary_array(y_true, "y_true")
    y_p = _as_prob_array(y_prob, "y_prob")
    unc = _as_prob_array(uncertainties, "uncertainties")
    _validate_same_length(("y_true", y_t), ("y_prob", y_p), ("uncertainties", unc))
    if np.any((y_p < 0.0) | (y_p > 1.0)):
        raise ValueError("y_prob values must lie in [0.0, 1.0].")
    if not (0.0 <= decision_threshold <= 1.0):
        raise ValueError(f"decision_threshold must lie in [0.0, 1.0], got {decision_threshold}.")

    y_pred = (y_p >= decision_threshold).astype(np.int64)
    errors = (y_pred != y_t).astype(np.float64)

    order = np.argsort(unc, kind="mergesort")
    sorted_unc = unc[order]
    sorted_err = errors[order]

    n_total = float(y_t.size)
    cum_errors = np.cumsum(sorted_err)
    # Group identical uncertainty thresholds at their last occurrence index.
    _, first_idx, counts = np.unique(sorted_unc, return_index=True, return_counts=True)
    group_end_idx = first_idx + counts - 1

    accepted_counts = (group_end_idx + 1).astype(np.float64)
    coverages = accepted_counts / n_total
    selective_risks = cum_errors[group_end_idx] / accepted_counts

    if coverages.size == 1:
        auc_rc = float(coverages[0] * selective_risks[0])
    else:
        trapz_fn = getattr(np, "trapezoid", None) or np.trapz  # type: ignore[attr-defined]
        auc_rc = float(trapz_fn(selective_risks, coverages))

    if save_path is not None or ax is not None:
        created_fig = ax is None
        if ax is None:
            fig, ax = plt.subplots(figsize=(6.2, 4.8), dpi=150)
        else:
            fig = ax.figure  # type: ignore[assignment]

        ax.plot(
            coverages,
            selective_risks,
            marker="o",
            markersize=3.5,
            linewidth=2.0,
            color="#2B6CB0",
            label=f"EVI-VLA (AURC = {auc_rc:.4f})",
        )
        ax.fill_between(coverages, selective_risks, alpha=0.15, color="#2B6CB0")
        ax.set_xlim(0.0, 1.02)
        ax.set_ylim(0.0, max(0.05, float(np.max(selective_risks)) * 1.15))
        ax.set_xlabel("Coverage (Accepted Fraction)", fontsize=11)
        ax.set_ylabel("Selective Risk (Error Rate on Accepted)", fontsize=11)
        ax.set_title(title, fontsize=12, fontweight="bold")
        ax.grid(True, linestyle=":", alpha=0.55)
        ax.legend(loc="upper left", frameon=True, fontsize=10)
        fig.tight_layout()

        if save_path is not None:
            target = Path(save_path)
            target.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(target, dpi=300, bbox_inches="tight")
        if created_fig and matplotlib.get_backend().lower() == "agg":
            plt.close(fig)

    return coverages, selective_risks, auc_rc

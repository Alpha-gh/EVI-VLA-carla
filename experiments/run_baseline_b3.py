"""Baseline B3: Independent 4-camera Qwen3-VL-8B + Majority Vote aggregation."""

from __future__ import annotations

import argparse
import gc
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch

from evaluation.metrics import (
    compute_brier_score,
    compute_classification_metrics,
    compute_coverage,
    compute_ece,
    compute_risk_coverage_curve,
    compute_selective_risk,
    compute_unsafe_action_rate,
    plot_reliability_diagram,
)
from evidence.schema import EvidenceRecord, save_evidence_jsonl
from vlm_agents.qwen_agent import DEFAULT_MODEL_ID, Qwen3VLAgent


def aggregate_majority_vote(records: Sequence[EvidenceRecord]) -> dict[str, Any]:
    """Aggregate per-camera `EvidenceRecord`s via simple majority vote.

    Strictly ignores `not_visible` cameras. If zero visible votes remain,
    returns `accepted=False` (`action="abstain"`), `p_incident=0.5`, `uncertainty=1.0`.
    """
    visible = [r for r in records if r.stance != "not_visible"]
    n_sup = sum(1 for r in visible if r.stance == "supports")
    n_con = sum(1 for r in visible if r.stance == "contradicts")
    n_nv = sum(1 for r in records if r.stance == "not_visible")
    total_visible = n_sup + n_con

    if total_visible == 0:
        return {
            "incident_id": records[0].incident_id if records else "unknown",
            "n_supports": 0,
            "n_contradicts": 0,
            "n_not_visible": n_nv,
            "p_incident": 0.5,
            "uncertainty": 1.0,
            "predicted_label": 0,
            "accepted": False,
            "action": "abstain",
        }

    p_incident = float(n_sup / total_visible)
    predicted_label = 1 if n_sup > n_con else 0
    # Tie (n_sup == n_con) yields maximum vote disagreement uncertainty = 1.0
    disagreement = 1.0 - abs(n_sup - n_con) / float(total_visible)
    mean_conf = float(np.mean([r.confidence for r in visible]))
    uncertainty = max(0.0, min(1.0, 0.5 * disagreement + 0.5 * (1.0 - mean_conf)))

    # Tie on visible votes (n_sup == n_con) -> abstain safely in action evaluation
    accepted = n_sup != n_con
    action = (
        "abstain"
        if not accepted
        else ("dispatch" if predicted_label == 1 else "no_action")
    )

    return {
        "incident_id": records[0].incident_id,
        "n_supports": n_sup,
        "n_contradicts": n_con,
        "n_not_visible": n_nv,
        "p_incident": p_incident,
        "uncertainty": uncertainty,
        "predicted_label": predicted_label,
        "accepted": accepted,
        "action": action,
    }


def evaluate_baseline_b3(
    split_episodes: Sequence[dict[str, Any]],
    agent: Qwen3VLAgent,
    *,
    evidence_out: str | Path = "results/b3_evidence.jsonl",
    metrics_out: str | Path = "results/b3_metrics.json",
    plots_dir: str | Path = "results",
) -> dict[str, Any]:
    """Run Baseline B3 across all 4 cameras per episode and compute all metrics."""
    all_records: list[EvidenceRecord] = []
    y_true: list[int] = []
    y_pred: list[int] = []
    y_prob: list[float] = []
    uncertainties: list[float] = []
    decisions: list[bool] = []
    actions_taken: list[str] = []
    episode_predictions: list[dict[str, Any]] = []

    for ep in split_episodes:
        ep_dir = Path(ep["episode_dir"])
        meta_path = ep_dir / "metadata.json"
        meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {}
        t_start = float(meta.get("start_timestamp") or 0.0)
        t_end = float(meta.get("end_timestamp") or 8.0)
        camera_ids: list[str] = list(ep.get("camera_ids", ["CAM01", "CAM02", "CAM03", "CAM04"]))

        ep_records: list[EvidenceRecord] = []
        for cam_id in camera_ids:
            rec = agent.analyze_camera_clip(
                ep_dir,
                cam_id,
                incident_id=str(ep["episode_id"]),
                incident_type=str(ep["scenario_type"]),
                t_start=t_start,
                t_end=t_end,
            )
            ep_records.append(rec)
            all_records.append(rec)
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        agg = aggregate_majority_vote(ep_records)
        agg["label"] = int(ep["label"])
        episode_predictions.append(agg)

        y_true.append(int(ep["label"]))
        y_pred.append(int(agg["predicted_label"]))
        y_prob.append(float(agg["p_incident"]))
        uncertainties.append(float(agg["uncertainty"]))
        decisions.append(bool(agg["accepted"]))
        actions_taken.append(str(agg["action"]))

    save_evidence_jsonl(all_records, evidence_out)

    cls_metrics = compute_classification_metrics(y_true, y_pred)
    ece = compute_ece(y_true, y_prob, n_bins=10)
    brier = compute_brier_score(y_true, y_prob)
    coverage = compute_coverage(decisions)
    selective_risk = compute_selective_risk(y_true, y_pred, decisions)
    safety = compute_unsafe_action_rate(y_true, actions_taken)

    plots_path = Path(plots_dir)
    plots_path.mkdir(parents=True, exist_ok=True)
    _, _, auc_rc = compute_risk_coverage_curve(
        y_true,
        y_prob,
        uncertainties,
        save_path=plots_path / "b3_risk_coverage.png",
        title="Baseline B3 (Majority Vote) Risk-Coverage Curve",
    )
    plot_reliability_diagram(
        y_true,
        y_prob,
        n_bins=10,
        save_path=plots_path / "b3_reliability.png",
        title="Baseline B3 Reliability Diagram",
    )

    report = {
        "baseline": "B3_Qwen3VL8B_MajorityVote",
        "num_episodes": len(split_episodes),
        "num_evidence_records": len(all_records),
        **cls_metrics,
        "ece": ece,
        "brier_score": brier,
        "coverage": coverage,
        "selective_risk": selective_risk,
        "auc_rc": auc_rc,
        "unsafe_action_rate": safety["unsafe_action_rate"],
        "safety_breakdown": safety,
        "episode_predictions": episode_predictions,
    }
    metrics_path = Path(metrics_out)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main(argv: Sequence[str] | None = None) -> None:
    """CLI entrypoint for running Baseline B3 evaluation on a dataset split."""
    parser = argparse.ArgumentParser(
        description="Run Qwen3-VL-8B Majority-Vote Baseline B3 on a split."
    )
    parser.add_argument("--split", default="datasets/splits/test.json", help="Path to split JSON.")
    parser.add_argument("--model-id", default=DEFAULT_MODEL_ID, help="HuggingFace model ID.")
    parser.add_argument("--adapter-path", default=None, help="Optional LoRA adapter path.")
    parser.add_argument("--evidence-out", default="results/b3_evidence.jsonl", help="Output JSONL.")
    parser.add_argument("--metrics-out", default="results/b3_metrics.json", help="Output metrics JSON.")
    parser.add_argument("--plots-dir", default="results", help="Output directory for plots.")
    args = parser.parse_args(argv)

    episodes = json.loads(Path(args.split).read_text(encoding="utf-8"))
    agent = Qwen3VLAgent(model_id=args.model_id, adapter_path=args.adapter_path)
    report = evaluate_baseline_b3(
        episodes,
        agent,
        evidence_out=args.evidence_out,
        metrics_out=args.metrics_out,
        plots_dir=args.plots_dir,
    )
    summary = {k: v for k, v in report.items() if k != "episode_predictions"}
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":  # pragma: no cover
    main()

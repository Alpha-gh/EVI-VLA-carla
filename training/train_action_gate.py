"""Multi-seed training and gated single-pass test evaluation for LearnedActionGate."""

from __future__ import annotations

import argparse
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
)
from training.tune_action_gate_optuna import (
    GATE_CLASSES,
    GateSample,
    LearnedActionGate,
    _samples_to_tensors,
    evaluate_gate_model,
    load_gate_samples_from_split,
    train_gate_once,
)


def evaluate_on_test_once(
    model: LearnedActionGate,
    test_samples: Sequence[GateSample],
    *,
    abstain_threshold: float = 0.45,
) -> dict[str, float]:
    """Run locked single-pass evaluation on `test.json` and log full safety/calibration metrics."""
    model.eval()
    x, _ = _samples_to_tensors(test_samples)
    with torch.no_grad():
        logits = model(x)
        probs = torch.softmax(logits, dim=-1).cpu().numpy()

    y_true = np.array([s.y_true for s in test_samples], dtype=np.int64)
    y_prob = np.array([s.p_incident for s in test_samples], dtype=np.float64)
    y_pred_cls = np.argmax(probs, axis=-1)
    gate_unc = 1.0 - np.max(probs, axis=-1)
    combined_unc = np.clip(0.5 * gate_unc + 0.5 * np.array([s.uncertainty for s in test_samples]), 0.0, 1.0)

    decisions: list[bool] = []
    actions_taken: list[str] = []
    y_pred_bin: list[int] = []

    for idx, cls_idx in enumerate(y_pred_cls):
        pred_label = GATE_CLASSES[int(cls_idx)]
        if combined_unc[idx] > abstain_threshold or pred_label in ("REQUEST_MORE_EVIDENCE", "HUMAN_REVIEW"):
            decisions.append(False)
            actions_taken.append("abstain")
            y_pred_bin.append(1 if y_prob[idx] >= 0.5 else 0)
        elif pred_label == "ACT":
            decisions.append(True)
            actions_taken.append("dispatch")
            y_pred_bin.append(1)
        else:
            decisions.append(True)
            actions_taken.append("no_action")
            y_pred_bin.append(0)

    cls_metrics = compute_classification_metrics(y_true, y_pred_bin)
    ece = compute_ece(y_true, y_prob, n_bins=10)
    brier = compute_brier_score(y_true, y_prob)
    coverage = compute_coverage(decisions)
    selective_risk = compute_selective_risk(y_true, y_pred_bin, decisions)
    safety = compute_unsafe_action_rate(y_true, actions_taken)
    _, _, auc_rc = compute_risk_coverage_curve(y_true, y_prob, combined_unc)

    return {
        **cls_metrics,
        "ece": ece,
        "brier_score": brier,
        "coverage": coverage,
        "selective_risk": selective_risk,
        "auc_rc": auc_rc,
        "unsafe_action_rate": safety["unsafe_action_rate"],
    }


def train_multiseed_gate(
    train_samples: Sequence[GateSample],
    val_samples: Sequence[GateSample],
    *,
    best_params: dict[str, Any],
    seeds: Sequence[int] = (42, 43, 44),
    epochs: int = 30,
    checkpoint_dir: str | Path = "checkpoints/action_gate",
    test_samples: Sequence[GateSample] | None = None,
    eval_test: bool = False,
    data_source: str = "real_evidence",
    results_out: str | Path = "results/action_gate_results.json",
) -> dict[str, Any]:
    """Train `LearnedActionGate` across multiple seeds and optionally evaluate on test."""
    ckpt_dir = Path(checkpoint_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    abstain_threshold = float(best_params.get("abstain_threshold", 0.45))
    per_seed_val: list[dict[str, float]] = []
    trained_models: list[LearnedActionGate] = []

    for seed in seeds:
        model, val_metrics = train_gate_once(
            train_samples,
            val_samples,
            hidden_dim=int(best_params.get("hidden_dim", 64)),
            dropout=float(best_params.get("dropout", 0.1)),
            lr=float(best_params.get("lr", 1e-3)),
            focal_gamma=float(best_params.get("focal_gamma", 2.0)),
            class_weight_act=float(best_params.get("class_weight_act", 1.5)),
            class_weight_no_action=float(best_params.get("class_weight_no_action", 1.0)),
            abstain_threshold=abstain_threshold,
            epochs=epochs,
            seed=int(seed),
        )
        torch.save(model.state_dict(), ckpt_dir / f"gate_seed_{seed}.pt")
        per_seed_val.append(val_metrics)
        trained_models.append(model)

    metric_keys = list(per_seed_val[0].keys())
    val_summary = {
        k: {
            "mean": float(np.mean([m[k] for m in per_seed_val])),
            "std": float(np.std([m[k] for m in per_seed_val])),
        }
        for k in metric_keys
    }

    report: dict[str, Any] = {
        "data_source": data_source,
        "seeds": list(seeds),
        "best_params": best_params,
        "val_summary_mean_std": val_summary,
        "per_seed_val": per_seed_val,
    }

    if eval_test:
        if test_samples is None:
            raise ValueError("test_samples must be provided when eval_test=True.")
        per_seed_test = [
            evaluate_on_test_once(m, test_samples, abstain_threshold=abstain_threshold)
            for m in trained_models
        ]
        test_keys = list(per_seed_test[0].keys())
        report["test_summary_mean_std"] = {
            k: {
                "mean": float(np.mean([m[k] for m in per_seed_test])),
                "std": float(np.std([m[k] for m in per_seed_test])),
            }
            for k in test_keys
        }
        report["per_seed_test"] = per_seed_test

    out_path = Path(results_out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main(argv: Sequence[str] | None = None) -> None:
    """CLI entrypoint for multi-seed action gate training and optional `--eval_test`."""
    parser = argparse.ArgumentParser(
        description="Train LearnedActionGate across multiple seeds using best_gate_params.json."
    )
    parser.add_argument("--params", default="experiments/best_gate_params.json")
    parser.add_argument("--train-split", default="datasets/splits/train.json")
    parser.add_argument("--val-split", default="datasets/splits/val.json")
    parser.add_argument("--test-split", default="datasets/splits/test.json")
    parser.add_argument(
        "--train-evidence",
        default=None,
        help="Path to real VLM EvidenceRecord JSONL for the training split.",
    )
    parser.add_argument(
        "--val-evidence",
        default=None,
        help="Path to real VLM EvidenceRecord JSONL for the validation split.",
    )
    parser.add_argument(
        "--test-evidence",
        default=None,
        help="Path to real VLM EvidenceRecord JSONL for the test split.",
    )
    parser.add_argument(
        "--evidence-jsonl",
        default=None,
        help="Legacy shared EvidenceRecord JSONL fallback (used if per-split flags omitted).",
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--checkpoint-dir", default="checkpoints/action_gate")
    parser.add_argument("--out", default="results/action_gate_results.json")
    parser.add_argument("--eval_test", action="store_true", help="Evaluate once on test.json.")
    args = parser.parse_args(argv)

    params_payload = json.loads(Path(args.params).read_text(encoding="utf-8"))
    best_params = params_payload.get("best_params", params_payload)

    train_ev = args.train_evidence or args.evidence_jsonl
    val_ev = args.val_evidence or args.evidence_jsonl
    test_ev = args.test_evidence or args.evidence_jsonl
    if train_ev and val_ev and (not args.eval_test or test_ev):
        data_source = "real_evidence"
    elif train_ev or val_ev or test_ev:
        data_source = "mixed_real_and_oracle_fallback"
    else:
        data_source = "oracle_fallback"

    train_samples = load_gate_samples_from_split(args.train_split, evidence_jsonl=train_ev)
    val_samples = load_gate_samples_from_split(args.val_split, evidence_jsonl=val_ev)
    test_samples = (
        load_gate_samples_from_split(args.test_split, evidence_jsonl=test_ev)
        if args.eval_test
        else None
    )

    report = train_multiseed_gate(
        train_samples,
        val_samples,
        best_params=best_params,
        seeds=args.seeds,
        epochs=args.epochs,
        checkpoint_dir=args.checkpoint_dir,
        test_samples=test_samples,
        eval_test=args.eval_test,
        data_source=data_source,
        results_out=args.out,
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":  # pragma: no cover
    main()

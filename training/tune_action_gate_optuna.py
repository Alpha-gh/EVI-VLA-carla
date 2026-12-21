"""Learned Action-Conditioned Policy Gate + Optuna Validation Tuning."""

from __future__ import annotations

import argparse
import json
import logging
import random
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import optuna
import torch
import torch.nn as nn
import torch.nn.functional as F
from optuna.pruners import MedianPruner
from optuna.samplers import TPESampler

from action_policy.action_gate import CostSensitiveActionGate, load_action_policy_config
from evaluation.metrics import (
    compute_coverage,
    compute_risk_coverage_curve,
    compute_selective_risk,
    compute_unsafe_action_rate,
)
from evidence.schema import EvidenceRecord, load_evidence_jsonl

LOGGER = logging.getLogger("evi_vla.tune_action_gate_optuna")

GATE_CLASSES: tuple[str, ...] = (
    "ACT",
    "REQUEST_MORE_EVIDENCE",
    "HUMAN_REVIEW",
    "NO_ACTION",
)
ACTION_TIERS: tuple[str, ...] = (
    "LOG_FOR_REVIEW",
    "TRAFFIC_OPERATOR_ALERT",
    "REQUEST_EMERGENCY_RESPONSE",
)
FEATURE_DIM = 10  # [p, u, k_sup, k_con, k_nv, mean_blur, mean_occ, tier_onehot(3)]


@dataclass(frozen=True)
class GateSample:
    """Single feature/label tuple for training or evaluating `LearnedActionGate`."""

    incident_id: str
    features: list[float]
    target_class: int  # index into GATE_CLASSES
    y_true: int  # binary ground truth incident label {0, 1}
    p_incident: float
    uncertainty: float
    proposed_action: str


def build_gate_features(
    *,
    p_incident: float,
    uncertainty: float,
    k_supports: int,
    k_contradicts: int,
    k_not_visible: int,
    mean_blur: float,
    mean_occlusion: float,
    proposed_action: str,
) -> list[float]:
    """Build the 10-D input vector for `LearnedActionGate`."""
    tier_onehot = [1.0 if proposed_action == tier else 0.0 for tier in ACTION_TIERS]
    return [
        float(p_incident),
        float(uncertainty),
        float(k_supports),
        float(k_contradicts),
        float(k_not_visible),
        float(mean_blur),
        float(mean_occlusion),
        *tier_onehot,
    ]


class LearnedActionGate(nn.Module):
    """Lightweight PyTorch MLP predicting 4-way selective action-gate decisions."""

    def __init__(
        self,
        in_features: int = FEATURE_DIM,
        hidden_dim: int = 64,
        dropout: float = 0.1,
        num_classes: int = len(GATE_CLASSES),
    ) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class FocalCostLoss(nn.Module):
    """Class-weighted Focal Loss emphasizing safety-critical gate boundaries."""

    def __init__(self, gamma: float = 2.0, class_weights: torch.Tensor | None = None) -> None:
        super().__init__()
        self.gamma = gamma
        self.register_buffer("class_weights", class_weights)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce = F.cross_entropy(logits, targets, weight=self.class_weights, reduction="none")
        pt = torch.exp(-ce)
        focal = ((1.0 - pt) ** self.gamma) * ce
        return focal.mean()


def generate_synthetic_gate_samples(
    n_samples: int = 120,
    *,
    seed: int = 42,
    policy_config_path: str | Path = "configs/action_policy.yaml",
) -> list[GateSample]:
    """Generate synthetic gate samples labeled by the Bayes-optimal oracle policy."""
    rng = random.Random(seed)
    gate = CostSensitiveActionGate(load_action_policy_config(policy_config_path))
    samples: list[GateSample] = []

    for idx in range(n_samples):
        y_true = 1 if (idx % 2 == 0) else 0
        tier = ACTION_TIERS[idx % len(ACTION_TIERS)]
        if y_true == 1:
            p = max(0.0, min(1.0, rng.gauss(0.84, 0.16)))
            u = max(0.0, min(1.0, rng.betavariate(1.5, 4.5)))
            k_sup = rng.randint(1, 4)
            k_con = 1 if rng.random() < 0.12 else 0
        else:
            p = max(0.0, min(1.0, rng.gauss(0.18, 0.16)))
            u = max(0.0, min(1.0, rng.betavariate(1.5, 4.0)))
            k_sup = 1 if p > 0.45 else 0
            k_con = rng.randint(0, 1) if u > 0.35 else 0

        k_nv = max(0, 4 - k_sup - k_con)
        mean_blur = round(rng.uniform(0.0, 0.55), 3)
        mean_occ = round(rng.uniform(0.0, 0.55), 3)
        quality = max(0.0, 1.0 - 0.5 * (mean_blur + mean_occ))

        oracle = gate.evaluate(
            p_incident=p,
            uncertainty=u,
            proposed_action=tier,
            k_supports=k_sup,
            k_contradicts=k_con,
            k_not_visible=k_nv,
            sensor_quality=quality,
            incident_id=f"syn_{idx:04d}",
        )
        cls_name = "HUMAN_REVIEW" if oracle.decision == "ABSTAIN" else str(oracle.decision)
        target_idx = GATE_CLASSES.index(cls_name)
        feats = build_gate_features(
            p_incident=p,
            uncertainty=u,
            k_supports=k_sup,
            k_contradicts=k_con,
            k_not_visible=k_nv,
            mean_blur=mean_blur,
            mean_occlusion=mean_occ,
            proposed_action=tier,
        )
        samples.append(
            GateSample(
                incident_id=f"syn_{idx:04d}",
                features=feats,
                target_class=target_idx,
                y_true=y_true,
                p_incident=p,
                uncertainty=u,
                proposed_action=tier,
            )
        )
    return samples


def fuse_episode_evidence(records: Sequence[EvidenceRecord]) -> dict[str, float | int]:
    """Fuse per-camera `EvidenceRecord`s into reliability-weighted `(p, u)` and topology features."""
    k_sup = sum(1 for r in records if r.stance == "supports")
    k_con = sum(1 for r in records if r.stance == "contradicts")
    k_nv = sum(1 for r in records if r.stance == "not_visible")
    active = [r for r in records if r.sensor_status != "missing"]
    mean_blur = float(np.mean([r.quality.blur for r in active])) if active else 1.0
    mean_occ = float(np.mean([r.quality.occlusion for r in active])) if active else 1.0

    visible = [r for r in records if r.stance != "not_visible"]
    if not visible:
        return {
            "k_supports": k_sup,
            "k_contradicts": k_con,
            "k_not_visible": k_nv,
            "mean_blur": mean_blur,
            "mean_occlusion": mean_occ,
            "p_incident": 0.5,
            "uncertainty": 1.0,
        }

    sup_weight = 0.0
    con_weight = 0.0
    vis_confs: list[float] = []
    for r in visible:
        q_score = max(0.1, 1.0 - 0.5 * (r.quality.blur + r.quality.occlusion))
        status_scale = 0.5 if r.sensor_status == "degraded" else 1.0
        w = max(0.05, float(r.confidence) * q_score * status_scale)
        vis_confs.append(float(r.confidence))
        if r.stance == "supports":
            sup_weight += w
        else:
            con_weight += w

    total_w = sup_weight + con_weight
    p = float(sup_weight / total_w) if total_w > 0.0 else 0.5
    disagreement = 1.0 - abs(2.0 * p - 1.0)
    mean_conf = float(np.mean(vis_confs)) if vis_confs else 0.0
    missing_ratio = float(k_nv / max(1, len(records)))
    u = float(np.clip(0.5 * disagreement + 0.3 * (1.0 - mean_conf) + 0.2 * missing_ratio, 0.0, 1.0))

    return {
        "k_supports": k_sup,
        "k_contradicts": k_con,
        "k_not_visible": k_nv,
        "mean_blur": mean_blur,
        "mean_occlusion": mean_occ,
        "p_incident": p,
        "uncertainty": u,
    }


def load_gate_samples_from_split(
    split_path: str | Path,
    *,
    evidence_jsonl: str | Path | None = None,
    policy_config_path: str | Path = "configs/action_policy.yaml",
    strict_evidence: bool = True,
) -> list[GateSample]:
    """Construct `GateSample` list from a split JSON and `EvidenceRecord` JSONL.

    When `evidence_jsonl` is provided, every episode in `split_path` must be
    present unless `strict_evidence=False` (preventing silent oracle leakage).
    When `evidence_jsonl` is `None`, falls back to synthetic oracle values and
    emits a loud warning.
    """
    episodes = json.loads(Path(split_path).read_text(encoding="utf-8"))
    by_incident: dict[str, list[EvidenceRecord]] = {}
    has_evidence_file = evidence_jsonl is not None
    if has_evidence_file:
        ev_path = Path(evidence_jsonl)  # type: ignore[arg-type]
        if not ev_path.is_file():
            raise FileNotFoundError(f"Evidence JSONL not found: {ev_path}")
        for rec in load_evidence_jsonl(ev_path):
            by_incident.setdefault(rec.incident_id, []).append(rec)
    else:
        warning_msg = (
            f"[WARNING] No evidence JSONL provided for {split_path}; "
            "falling back to ORACLE (label-derived) p/u values! "
            "Pass --train-evidence / --val-evidence / --test-evidence for real VLM evaluation."
        )
        LOGGER.warning(warning_msg)
        print(warning_msg, flush=True)

    gate = CostSensitiveActionGate(load_action_policy_config(policy_config_path))
    samples: list[GateSample] = []
    missing_episodes: list[str] = []

    for idx, ep in enumerate(episodes):
        ep_id = str(ep["episode_id"])
        y_true = int(ep["label"])
        tier = ACTION_TIERS[idx % len(ACTION_TIERS)]
        recs = by_incident.get(ep_id, [])

        if recs:
            fused = fuse_episode_evidence(recs)
            k_sup = int(fused["k_supports"])
            k_con = int(fused["k_contradicts"])
            k_nv = int(fused["k_not_visible"])
            mean_blur = float(fused["mean_blur"])
            mean_occ = float(fused["mean_occlusion"])
            p = float(fused["p_incident"])
            u = float(fused["uncertainty"])
        else:
            if has_evidence_file and strict_evidence:
                missing_episodes.append(ep_id)
                continue
            k_sup = 2 if y_true == 1 else 0
            k_con = 0 if y_true == 1 else 2
            k_nv = 2
            mean_blur = 0.30 if ep.get("is_degraded") else 0.10
            mean_occ = 0.25 if ep.get("is_degraded") else 0.10
            p = 0.85 if y_true == 1 else 0.15
            u = 0.20 if ep.get("is_degraded") else 0.10

        quality = max(0.0, 1.0 - 0.5 * (mean_blur + mean_occ))
        oracle = gate.evaluate(
            p_incident=p,
            uncertainty=u,
            proposed_action=tier,
            k_supports=k_sup,
            k_contradicts=k_con,
            k_not_visible=k_nv,
            sensor_quality=quality,
            incident_id=ep_id,
        )
        cls_name = "HUMAN_REVIEW" if oracle.decision == "ABSTAIN" else str(oracle.decision)
        samples.append(
            GateSample(
                incident_id=ep_id,
                features=build_gate_features(
                    p_incident=p,
                    uncertainty=u,
                    k_supports=k_sup,
                    k_contradicts=k_con,
                    k_not_visible=k_nv,
                    mean_blur=mean_blur,
                    mean_occlusion=mean_occ,
                    proposed_action=tier,
                ),
                target_class=GATE_CLASSES.index(cls_name),
                y_true=y_true,
                p_incident=p,
                uncertainty=u,
                proposed_action=tier,
            )
        )

    if missing_episodes:
        preview = ", ".join(missing_episodes[:5])
        raise ValueError(
            f"{len(missing_episodes)} episode(s) in {split_path} are missing from "
            f"{evidence_jsonl} (e.g., {preview}). Refusing silent oracle fallback."
        )
    return samples


def _samples_to_tensors(samples: Sequence[GateSample]) -> tuple[torch.Tensor, torch.Tensor]:
    x = torch.tensor([s.features for s in samples], dtype=torch.float32)
    y = torch.tensor([s.target_class for s in samples], dtype=torch.long)
    return x, y


def evaluate_gate_model(
    model: LearnedActionGate,
    samples: Sequence[GateSample],
    *,
    abstain_threshold: float = 0.45,
) -> dict[str, float]:
    """Evaluate `LearnedActionGate` for accuracy, coverage, AURC, and `unsafe_action_rate`."""
    model.eval()
    x, _ = _samples_to_tensors(samples)
    with torch.no_grad():
        logits = model(x)
        probs = torch.softmax(logits, dim=-1).cpu().numpy()

    y_true = np.array([s.y_true for s in samples], dtype=np.int64)
    y_prob = np.array([s.p_incident for s in samples], dtype=np.float64)
    y_pred_cls = np.argmax(probs, axis=-1)
    gate_unc = 1.0 - np.max(probs, axis=-1)
    combined_unc = np.clip(0.5 * gate_unc + 0.5 * np.array([s.uncertainty for s in samples]), 0.0, 1.0)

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
        else:  # NO_ACTION
            decisions.append(True)
            actions_taken.append("no_action")
            y_pred_bin.append(0)

    coverage = compute_coverage(decisions)
    selective_risk = compute_selective_risk(y_true, y_pred_bin, decisions)
    safety = compute_unsafe_action_rate(y_true, actions_taken)
    _, _, auc_rc = compute_risk_coverage_curve(y_true, y_prob, combined_unc)
    gate_acc = float(np.mean(y_pred_cls == np.array([s.target_class for s in samples])))

    return {
        "gate_accuracy": gate_acc,
        "coverage": coverage,
        "selective_risk": selective_risk,
        "auc_rc": auc_rc,
        "unsafe_action_rate": safety["unsafe_action_rate"],
    }


def train_gate_once(
    train_samples: Sequence[GateSample],
    val_samples: Sequence[GateSample],
    *,
    hidden_dim: int = 64,
    dropout: float = 0.1,
    lr: float = 1e-3,
    focal_gamma: float = 2.0,
    class_weight_act: float = 1.5,
    class_weight_no_action: float = 1.0,
    abstain_threshold: float = 0.45,
    epochs: int = 25,
    seed: int = 42,
    trial: optuna.Trial | None = None,
    target_max_uar: float = 0.05,
    target_min_coverage: float = 0.70,
    penalty_weight: float = 5.0,
    coverage_penalty_weight: float = 5.0,
) -> tuple[LearnedActionGate, dict[str, float]]:
    """Train one `LearnedActionGate` instance and return `(model, val_metrics)`."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    model = LearnedActionGate(hidden_dim=hidden_dim, dropout=dropout)
    weights = torch.tensor(
        [class_weight_act, 1.2, 1.2, class_weight_no_action],
        dtype=torch.float32,
    )
    criterion = FocalCostLoss(gamma=focal_gamma, class_weights=weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

    x_train, y_train = _samples_to_tensors(train_samples)
    best_metrics: dict[str, float] = {}

    for epoch in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad()
        logits = model(x_train)
        loss = criterion(logits, y_train)
        loss.backward()
        optimizer.step()

        if trial is not None and (epoch % 5 == 0 or epoch == epochs):
            metrics = evaluate_gate_model(model, val_samples, abstain_threshold=abstain_threshold)
            uar_pen = penalty_weight * max(0.0, metrics["unsafe_action_rate"] - target_max_uar)
            cov_pen = coverage_penalty_weight * max(0.0, target_min_coverage - metrics["coverage"])
            trial.report(float(metrics["auc_rc"] + uar_pen + cov_pen), step=epoch)
            if trial.should_prune():
                raise optuna.TrialPruned()
            best_metrics = metrics

    if not best_metrics:
        best_metrics = evaluate_gate_model(model, val_samples, abstain_threshold=abstain_threshold)
    return model, best_metrics


def run_optuna_study(
    train_samples: Sequence[GateSample],
    val_samples: Sequence[GateSample],
    *,
    n_trials: int = 30,
    epochs: int = 25,
    target_max_uar: float = 0.05,
    target_min_coverage: float = 0.70,
    penalty_weight: float = 5.0,
    coverage_penalty_weight: float = 5.0,
    storage_url: str = "sqlite:///experiments/optuna_studies.db",
    study_name: str = "evi_vla_action_gate",
    best_params_out: str | Path = "experiments/best_gate_params.json",
    data_source: str = "real_evidence",
    seed: int = 42,
) -> dict[str, Any]:
    """Run Optuna hyperparameter tuning strictly on validation data.

    Minimizes `auc_rc` with explicit penalties for exceeding `target_max_uar`
    and falling below `target_min_coverage` (preventing abstention collapse).
    """
    if storage_url.startswith("sqlite:///"):
        db_file = Path(storage_url.replace("sqlite:///", "", 1))
        db_file.parent.mkdir(parents=True, exist_ok=True)

    def objective(trial: optuna.Trial) -> float:
        hidden_dim = trial.suggest_categorical("hidden_dim", [32, 64, 128])
        dropout = trial.suggest_float("dropout", 0.0, 0.35)
        lr = trial.suggest_float("lr", 5e-4, 5e-3, log=True)
        focal_gamma = trial.suggest_float("focal_gamma", 0.5, 3.0)
        class_weight_act = trial.suggest_float("class_weight_act", 0.8, 3.0)
        class_weight_no_action = trial.suggest_float("class_weight_no_action", 0.8, 2.5)
        abstain_threshold = trial.suggest_float("abstain_threshold", 0.35, 0.80)

        _, val_metrics = train_gate_once(
            train_samples,
            val_samples,
            hidden_dim=hidden_dim,
            dropout=dropout,
            lr=lr,
            focal_gamma=focal_gamma,
            class_weight_act=class_weight_act,
            class_weight_no_action=class_weight_no_action,
            abstain_threshold=abstain_threshold,
            epochs=epochs,
            seed=seed,
            trial=trial,
            target_max_uar=target_max_uar,
            target_min_coverage=target_min_coverage,
            penalty_weight=penalty_weight,
            coverage_penalty_weight=coverage_penalty_weight,
        )
        uar = val_metrics["unsafe_action_rate"]
        cov = val_metrics["coverage"]
        uar_penalty = penalty_weight * max(0.0, uar - target_max_uar)
        cov_penalty = coverage_penalty_weight * max(0.0, target_min_coverage - cov)
        trial.set_user_attr("val_metrics", val_metrics)
        trial.set_user_attr("uar_penalty", float(uar_penalty))
        trial.set_user_attr("coverage_penalty", float(cov_penalty))
        return float(val_metrics["auc_rc"] + uar_penalty + cov_penalty)

    study = optuna.create_study(
        study_name=study_name,
        storage=storage_url,
        direction="minimize",
        sampler=TPESampler(seed=seed),
        pruner=MedianPruner(n_startup_trials=2, n_warmup_steps=5),
        load_if_exists=True,
    )
    study.optimize(objective, n_trials=n_trials)

    best_trial = study.best_trial
    best_val_metrics = best_trial.user_attrs.get("val_metrics", {})
    if best_val_metrics and best_val_metrics.get("coverage", 0.0) < target_min_coverage:
        LOGGER.warning(
            "Best Optuna trial achieved coverage=%.3f below target_min_coverage=%.3f.",
            best_val_metrics.get("coverage", 0.0),
            target_min_coverage,
        )

    result = {
        "study_name": study_name,
        "data_source": data_source,
        "n_trials": len(study.trials),
        "target_max_unsafe_action_rate": target_max_uar,
        "target_min_coverage": target_min_coverage,
        "best_objective_value": float(best_trial.value),
        "best_params": dict(best_trial.params),
        "best_val_metrics": best_val_metrics,
    }
    out_path = Path(best_params_out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def main(argv: Sequence[str] | None = None) -> None:
    """CLI entrypoint for Optuna tuning of `LearnedActionGate` on validation split."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    parser = argparse.ArgumentParser(
        description="Tune LearnedActionGate hyperparameters on val split with Optuna."
    )
    parser.add_argument("--train-split", default="datasets/splits/train.json")
    parser.add_argument("--val-split", default="datasets/splits/val.json")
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
        "--evidence-jsonl",
        default=None,
        help="Legacy shared EvidenceRecord JSONL fallback (used if --train/--val-evidence omitted).",
    )
    parser.add_argument("--n-trials", type=int, default=30)
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--target-max-uar", type=float, default=0.05)
    parser.add_argument(
        "--target-min-coverage",
        type=float,
        default=0.70,
        help="Minimum validation coverage enforced via Optuna penalty (default: 0.70).",
    )
    parser.add_argument(
        "--coverage-penalty-weight",
        type=float,
        default=5.0,
        help="Penalty multiplier for coverage below --target-min-coverage (default: 5.0).",
    )
    parser.add_argument("--storage", default="sqlite:///experiments/optuna_studies.db")
    parser.add_argument("--study-name", default="evi_vla_action_gate")
    parser.add_argument("--out", default="experiments/best_gate_params.json")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    train_ev = args.train_evidence or args.evidence_jsonl
    val_ev = args.val_evidence or args.evidence_jsonl
    data_source = "real_evidence" if (train_ev and val_ev) else "oracle_fallback"

    train_samples = load_gate_samples_from_split(args.train_split, evidence_jsonl=train_ev)
    val_samples = load_gate_samples_from_split(args.val_split, evidence_jsonl=val_ev)
    res = run_optuna_study(
        train_samples,
        val_samples,
        n_trials=args.n_trials,
        epochs=args.epochs,
        target_max_uar=args.target_max_uar,
        target_min_coverage=args.target_min_coverage,
        coverage_penalty_weight=args.coverage_penalty_weight,
        storage_url=args.storage,
        study_name=args.study_name,
        best_params_out=args.out,
        data_source=data_source,
        seed=args.seed,
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":  # pragma: no cover
    main()

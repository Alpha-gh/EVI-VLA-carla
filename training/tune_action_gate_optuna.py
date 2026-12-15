"""Learned Action-Conditioned Policy Gate + Optuna Validation Tuning."""

from __future__ import annotations

import argparse
import json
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


def load_gate_samples_from_split(
    split_path: str | Path,
    *,
    evidence_jsonl: str | Path | None = None,
    policy_config_path: str | Path = "configs/action_policy.yaml",
) -> list[GateSample]:
    """Construct `GateSample` list from a split JSON and optional `EvidenceRecord` JSONL."""
    episodes = json.loads(Path(split_path).read_text(encoding="utf-8"))
    by_incident: dict[str, list[EvidenceRecord]] = {}
    if evidence_jsonl is not None and Path(evidence_jsonl).is_file():
        for rec in load_evidence_jsonl(evidence_jsonl):
            by_incident.setdefault(rec.incident_id, []).append(rec)

    gate = CostSensitiveActionGate(load_action_policy_config(policy_config_path))
    samples: list[GateSample] = []

    for idx, ep in enumerate(episodes):
        ep_id = str(ep["episode_id"])
        y_true = int(ep["label"])
        tier = ACTION_TIERS[idx % len(ACTION_TIERS)]
        recs = by_incident.get(ep_id, [])

        if recs:
            k_sup = sum(1 for r in recs if r.stance == "supports")
            k_con = sum(1 for r in recs if r.stance == "contradicts")
            k_nv = sum(1 for r in recs if r.stance == "not_visible")
            active = [r for r in recs if r.sensor_status != "missing"]
            mean_blur = float(np.mean([r.quality.blur for r in active])) if active else 1.0
            mean_occ = float(np.mean([r.quality.occlusion for r in active])) if active else 1.0
            vis = [r for r in recs if r.stance != "not_visible"]
            p = float(k_sup / len(vis)) if vis else 0.5
            u = 1.0 - abs(2.0 * p - 1.0) if vis else 1.0
        else:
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
            trial.report(metrics["auc_rc"], step=epoch)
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
    penalty_weight: float = 5.0,
    storage_url: str = "sqlite:///experiments/optuna_studies.db",
    study_name: str = "evi_vla_action_gate",
    best_params_out: str | Path = "experiments/best_gate_params.json",
    seed: int = 42,
) -> dict[str, Any]:
    """Run Optuna hyperparameter tuning strictly on validation data."""
    if storage_url.startswith("sqlite:///"):
        db_file = Path(storage_url.replace("sqlite:///", "", 1))
        db_file.parent.mkdir(parents=True, exist_ok=True)

    def objective(trial: optuna.Trial) -> float:
        hidden_dim = trial.suggest_categorical("hidden_dim", [32, 64, 128])
        dropout = trial.suggest_float("dropout", 0.0, 0.35)
        lr = trial.suggest_float("lr", 1e-4, 5e-3, log=True)
        focal_gamma = trial.suggest_float("focal_gamma", 0.5, 3.0)
        class_weight_act = trial.suggest_float("class_weight_act", 0.8, 3.0)
        class_weight_no_action = trial.suggest_float("class_weight_no_action", 0.8, 2.5)
        abstain_threshold = trial.suggest_float("abstain_threshold", 0.25, 0.65)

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
        )
        uar = val_metrics["unsafe_action_rate"]
        penalty = penalty_weight * max(0.0, uar - target_max_uar)
        trial.set_user_attr("val_metrics", val_metrics)
        return float(val_metrics["auc_rc"] + penalty)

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
    result = {
        "study_name": study_name,
        "n_trials": len(study.trials),
        "target_max_unsafe_action_rate": target_max_uar,
        "best_objective_value": float(best_trial.value),
        "best_params": dict(best_trial.params),
        "best_val_metrics": best_trial.user_attrs.get("val_metrics", {}),
    }
    out_path = Path(best_params_out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def main(argv: Sequence[str] | None = None) -> None:
    """CLI entrypoint for Optuna tuning of `LearnedActionGate` on validation split."""
    parser = argparse.ArgumentParser(
        description="Tune LearnedActionGate hyperparameters on val split with Optuna."
    )
    parser.add_argument("--train-split", default="datasets/splits/train.json")
    parser.add_argument("--val-split", default="datasets/splits/val.json")
    parser.add_argument("--evidence-jsonl", default=None, help="Optional EvidenceRecord JSONL.")
    parser.add_argument("--n-trials", type=int, default=30)
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--target-max-uar", type=float, default=0.05)
    parser.add_argument("--storage", default="sqlite:///experiments/optuna_studies.db")
    parser.add_argument("--study-name", default="evi_vla_action_gate")
    parser.add_argument("--out", default="experiments/best_gate_params.json")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    train_samples = load_gate_samples_from_split(args.train_split, evidence_jsonl=args.evidence_jsonl)
    val_samples = load_gate_samples_from_split(args.val_split, evidence_jsonl=args.evidence_jsonl)
    res = run_optuna_study(
        train_samples,
        val_samples,
        n_trials=args.n_trials,
        epochs=args.epochs,
        target_max_uar=args.target_max_uar,
        storage_url=args.storage,
        study_name=args.study_name,
        best_params_out=args.out,
        seed=args.seed,
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":  # pragma: no cover
    main()

"""Cost-sensitive, topology-aware selective action gating for EVI-VLA.

Implements:
- `CostSensitiveActionGate`: Bayes-optimal asymmetric cost thresholding paired
  with cross-camera view topology, visual quality, and epistemic uncertainty
  checks producing tri-state decisions (`ACT`, `REQUEST_MORE_EVIDENCE`,
  `HUMAN_REVIEW`, plus `NO_ACTION` / `ABSTAIN` below threshold).
- `NoAbstentionGate`: Baseline gate that always acts when p >= 0.5.
- `GlobalThresholdGate`: Ablation gate with a single threshold tau_global and
  no action-cost conditioning or view-topology constraints.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from evidence.schema import ActionDecision, FusedBelief, RiskLevelType


@dataclass(frozen=True)
class ActionTierSpec:
    """Cost and topological constraint specification for one response tier."""

    name: str
    c_fp: float
    c_fn: float
    min_k_supports: int = 0
    min_quality: float = 0.0
    max_uncertainty: float = 1.0
    risk_level: RiskLevelType = "medium"

    def __post_init__(self) -> None:
        if self.c_fp < 0.0 or self.c_fn < 0.0 or (self.c_fp + self.c_fn) <= 0.0:
            raise ValueError(
                f"Invalid costs for {self.name}: c_fp={self.c_fp}, c_fn={self.c_fn}."
            )

    @property
    def bayes_threshold(self) -> float:
        """Return Bayes-optimal decision threshold C_FP / (C_FP + C_FN)."""
        return float(self.c_fp / (self.c_fp + self.c_fn))


@dataclass(frozen=True)
class ActionPolicyConfig:
    """Top-level configuration parsed from `configs/action_policy.yaml`."""

    u_abstain: float = 0.45
    conflict_min_contradicts: int = 1
    conflict_high_conf_threshold: float = 0.65
    global_threshold: float = 0.70
    actions: dict[str, ActionTierSpec] = field(default_factory=dict)


def load_action_policy_config(
    config_path: str | Path = "configs/action_policy.yaml",
) -> ActionPolicyConfig:
    """Load action-tier costs and selective constraints from YAML."""
    raw = yaml.safe_load(Path(config_path).read_text(encoding="utf-8")) or {}
    actions: dict[str, ActionTierSpec] = {}
    for name, spec in raw.get("actions", {}).items():
        actions[str(name)] = ActionTierSpec(
            name=str(name),
            c_fp=float(spec["c_fp"]),
            c_fn=float(spec["c_fn"]),
            min_k_supports=int(spec.get("min_k_supports", 0)),
            min_quality=float(spec.get("min_quality", 0.0)),
            max_uncertainty=float(spec.get("max_uncertainty", 1.0)),
            risk_level=spec.get("risk_level", "medium"),
        )
    return ActionPolicyConfig(
        u_abstain=float(raw.get("u_abstain", 0.45)),
        conflict_min_contradicts=int(raw.get("conflict_min_contradicts", 1)),
        conflict_high_conf_threshold=float(raw.get("conflict_high_conf_threshold", 0.65)),
        global_threshold=float(raw.get("global_threshold", 0.70)),
        actions=actions,
    )


def _validate_unit_scalar(value: float, name: str) -> float:
    val = float(value)
    if not (0.0 <= val <= 1.0):
        raise ValueError(f"{name} must lie in [0.0, 1.0], got {val}.")
    return val


def _format_cams(cam_ids: Sequence[str]) -> str:
    return ", ".join(cam_ids) if cam_ids else "none"


class CostSensitiveActionGate:
    """Tiered Bayes-optimal action gate with view-topology and quality checks."""

    def __init__(self, config: ActionPolicyConfig) -> None:
        if not config.actions:
            raise ValueError("ActionPolicyConfig must define at least one action tier.")
        self.config = config

    def get_threshold(self, proposed_action: str) -> float:
        """Return Bayes-optimal threshold tau(a) for `proposed_action`."""
        if proposed_action not in self.config.actions:
            raise ValueError(
                f"Unknown proposed_action {proposed_action!r}. "
                f"Expected one of {sorted(self.config.actions)}."
            )
        return self.config.actions[proposed_action].bayes_threshold

    def evaluate(
        self,
        *,
        p_incident: float,
        uncertainty: float,
        proposed_action: str,
        k_supports: int = 0,
        k_contradicts: int = 0,
        k_not_visible: int = 0,
        sensor_quality: float = 1.0,
        incident_id: str = "incident_0000",
        supporting_cameras: Sequence[str] = (),
        contradicting_cameras: Sequence[str] = (),
        not_visible_cameras: Sequence[str] = (),
        contradict_confidence: float | None = None,
        uncertainty_breakdown: Mapping[str, float] | None = None,
    ) -> ActionDecision:
        """Evaluate an action proposal and return a structured `ActionDecision`."""
        if proposed_action not in self.config.actions:
            raise ValueError(
                f"Unknown proposed_action {proposed_action!r}. "
                f"Expected one of {sorted(self.config.actions)}."
            )

        p = _validate_unit_scalar(p_incident, "p_incident")
        u = _validate_unit_scalar(uncertainty, "uncertainty")
        qual = _validate_unit_scalar(sensor_quality, "sensor_quality")
        if k_supports < 0 or k_contradicts < 0 or k_not_visible < 0:
            raise ValueError("View counts k_supports, k_contradicts, k_not_visible must be >= 0.")

        tier = self.config.actions[proposed_action]
        tau = tier.bayes_threshold
        sup_cams = list(supporting_cameras)
        con_cams = list(contradicting_cameras)
        nv_cams = list(not_visible_cameras)

        breakdown: dict[str, float] = {
            "epistemic_uncertainty": round(u, 6),
            "u_abstain": round(self.config.u_abstain, 6),
            "tier_max_uncertainty": round(tier.max_uncertainty, 6),
            "sensor_quality": round(qual, 6),
        }
        if contradict_confidence is not None:
            breakdown["contradict_confidence"] = round(
                _validate_unit_scalar(contradict_confidence, "contradict_confidence"), 6
            )
        if uncertainty_breakdown:
            for key, val in uncertainty_breakdown.items():
                breakdown[str(key)] = float(val)

        # Branch 1: Active high-confidence cross-camera conflict -> HUMAN_REVIEW
        has_conflict = (
            k_supports >= 1
            and k_contradicts >= self.config.conflict_min_contradicts
            and (
                contradict_confidence is None
                or contradict_confidence >= self.config.conflict_high_conf_threshold
            )
        )
        if has_conflict:
            conf_note = (
                f" (max contradict confidence {contradict_confidence:.2f} >= {self.config.conflict_high_conf_threshold:.2f})"
                if contradict_confidence is not None
                else ""
            )
            rationale = (
                f"HUMAN_REVIEW triggered for {proposed_action}: active cross-camera "
                f"conflict detected (k_contradicts={k_contradicts} [{_format_cams(con_cams)}], "
                f"k_supports={k_supports} [{_format_cams(sup_cams)}]){conf_note}; "
                f"p={p:.3f}, u={u:.3f}, tau={tau:.2f}."
            )
            return ActionDecision(
                incident_id=incident_id,
                action="HUMAN_REVIEW",
                accepted=False,
                gate_status="escalated",
                decision="HUMAN_REVIEW",
                authorized_action=None,
                threshold=tau,
                p_incident=p,
                uncertainty=u,
                risk_level=tier.risk_level,
                rationale=rationale,
                supporting_cameras=sup_cams,
                contradicting_cameras=con_cams,
                not_visible_cameras=nv_cams,
                uncertainty_breakdown=breakdown,
            )

        # Branch 2: Below Bayes-optimal action threshold -> NO_ACTION or ABSTAIN
        if p < tau:
            if u > self.config.u_abstain:
                rationale = (
                    f"ABSTAIN on {proposed_action}: calibrated probability p={p:.3f} is below "
                    f"Bayes threshold tau={tau:.2f}, while uncertainty u={u:.3f} exceeds "
                    f"u_abstain={self.config.u_abstain:.2f} (supporting=[{_format_cams(sup_cams)}], "
                    f"not_visible=[{_format_cams(nv_cams)}])."
                )
                return ActionDecision(
                    incident_id=incident_id,
                    action="ABSTAIN",
                    accepted=False,
                    gate_status="abstained",
                    decision="ABSTAIN",
                    authorized_action=None,
                    threshold=tau,
                    p_incident=p,
                    uncertainty=u,
                    risk_level=tier.risk_level,
                    rationale=rationale,
                    supporting_cameras=sup_cams,
                    contradicting_cameras=con_cams,
                    not_visible_cameras=nv_cams,
                    uncertainty_breakdown=breakdown,
                )

            rationale = (
                f"NO_ACTION for {proposed_action}: calibrated probability p={p:.3f} < "
                f"Bayes threshold tau={tau:.2f} (C_FP={tier.c_fp:.1f}, C_FN={tier.c_fn:.1f}) "
                f"with low uncertainty u={u:.3f}."
            )
            return ActionDecision(
                incident_id=incident_id,
                action="NO_ACTION",
                accepted=True,
                gate_status="accepted",
                decision="NO_ACTION",
                authorized_action="NO_ACTION",
                threshold=tau,
                p_incident=p,
                uncertainty=u,
                risk_level=tier.risk_level,
                rationale=rationale,
                supporting_cameras=sup_cams,
                contradicting_cameras=con_cams,
                not_visible_cameras=nv_cams,
                uncertainty_breakdown=breakdown,
            )

        # Branch 3: p >= tau, check global epistemic uncertainty -> HUMAN_REVIEW
        if u > self.config.u_abstain:
            rationale = (
                f"HUMAN_REVIEW triggered for {proposed_action}: p={p:.3f} >= tau={tau:.2f}, "
                f"but epistemic uncertainty u={u:.3f} exceeds u_abstain={self.config.u_abstain:.2f} "
                f"(supporting=[{_format_cams(sup_cams)}], not_visible=[{_format_cams(nv_cams)}])."
            )
            return ActionDecision(
                incident_id=incident_id,
                action="HUMAN_REVIEW",
                accepted=False,
                gate_status="escalated",
                decision="HUMAN_REVIEW",
                authorized_action=None,
                threshold=tau,
                p_incident=p,
                uncertainty=u,
                risk_level=tier.risk_level,
                rationale=rationale,
                supporting_cameras=sup_cams,
                contradicting_cameras=con_cams,
                not_visible_cameras=nv_cams,
                uncertainty_breakdown=breakdown,
            )

        # Branch 4: p >= tau and u <= u_abstain; verify topology, quality, and tier uncertainty
        failures: list[str] = []
        if k_supports < tier.min_k_supports:
            failures.append(
                f"k_supports={k_supports} < min_k_supports={tier.min_k_supports}"
            )
        if qual < tier.min_quality:
            failures.append(
                f"sensor_quality={qual:.2f} < min_quality={tier.min_quality:.2f}"
            )
        if u > tier.max_uncertainty:
            failures.append(
                f"uncertainty={u:.3f} > max_uncertainty={tier.max_uncertainty:.2f}"
            )

        if failures:
            rationale = (
                f"REQUEST_MORE_EVIDENCE for {proposed_action}: p={p:.3f} >= tau={tau:.2f}, "
                f"but grounding constraints failed ({'; '.join(failures)}). "
                f"Supporting=[{_format_cams(sup_cams)}], not_visible={k_not_visible} "
                f"[{_format_cams(nv_cams)}]."
            )
            return ActionDecision(
                incident_id=incident_id,
                action="REQUEST_MORE_EVIDENCE",
                accepted=False,
                gate_status="escalated",
                decision="REQUEST_MORE_EVIDENCE",
                authorized_action=None,
                threshold=tau,
                p_incident=p,
                uncertainty=u,
                risk_level=tier.risk_level,
                rationale=rationale,
                supporting_cameras=sup_cams,
                contradicting_cameras=con_cams,
                not_visible_cameras=nv_cams,
                uncertainty_breakdown=breakdown,
            )

        # Branch 5: All probability, uncertainty, quality, and view-topology checks pass -> ACT
        rationale = (
            f"ACT authorized ({proposed_action}): p={p:.3f} >= tau={tau:.2f}, "
            f"u={u:.3f} <= {tier.max_uncertainty:.2f}, k_supports={k_supports} "
            f"[{_format_cams(sup_cams)}] >= {tier.min_k_supports}, "
            f"sensor_quality={qual:.2f} >= {tier.min_quality:.2f}."
        )
        return ActionDecision(
            incident_id=incident_id,
            action=proposed_action,
            accepted=True,
            gate_status="accepted",
            decision="ACT",
            authorized_action=proposed_action,
            threshold=tau,
            p_incident=p,
            uncertainty=u,
            risk_level=tier.risk_level,
            rationale=rationale,
            supporting_cameras=sup_cams,
            contradicting_cameras=con_cams,
            not_visible_cameras=nv_cams,
            uncertainty_breakdown=breakdown,
        )

    def evaluate_belief(
        self,
        belief: FusedBelief,
        proposed_action: str,
        *,
        sensor_quality: float | None = None,
    ) -> ActionDecision:
        """Convenience adapter evaluating a `FusedBelief` contract directly."""
        if sensor_quality is None:
            active = [r for r in belief.evidence_records if r.sensor_status != "missing"]
            if active:
                avg_deg = sum(0.5 * (r.quality.blur + r.quality.occlusion) for r in active) / len(active)
                computed_quality = max(0.0, min(1.0, 1.0 - avg_deg))
            else:
                computed_quality = 1.0
        else:
            computed_quality = sensor_quality

        contradicting_records = [
            r for r in belief.evidence_records if r.stance == "contradicts"
        ]
        contradict_conf = (
            max(r.confidence for r in contradicting_records)
            if contradicting_records
            else None
        )

        return self.evaluate(
            p_incident=belief.p_incident,
            uncertainty=belief.uncertainty,
            proposed_action=proposed_action,
            k_supports=len(belief.supporting_cameras),
            k_contradicts=len(belief.contradicting_cameras),
            k_not_visible=len(belief.not_visible_cameras),
            sensor_quality=computed_quality,
            incident_id=belief.incident_id,
            supporting_cameras=belief.supporting_cameras,
            contradicting_cameras=belief.contradicting_cameras,
            not_visible_cameras=belief.not_visible_cameras,
            contradict_confidence=contradict_conf,
        )


class NoAbstentionGate:
    """Baseline gate that never abstains and always acts when p_incident >= 0.5."""

    def __init__(self, threshold: float = 0.5) -> None:
        self.threshold = _validate_unit_scalar(threshold, "threshold")

    def evaluate(
        self,
        *,
        p_incident: float,
        uncertainty: float,
        proposed_action: str,
        incident_id: str = "incident_0000",
        supporting_cameras: Sequence[str] = (),
        contradicting_cameras: Sequence[str] = (),
        not_visible_cameras: Sequence[str] = (),
    ) -> ActionDecision:
        """Authorize `proposed_action` whenever p_incident >= 0.5, else NO_ACTION."""
        p = _validate_unit_scalar(p_incident, "p_incident")
        u = _validate_unit_scalar(uncertainty, "uncertainty")
        sup_cams = list(supporting_cameras)
        con_cams = list(contradicting_cameras)
        nv_cams = list(not_visible_cameras)

        if p >= self.threshold:
            return ActionDecision(
                incident_id=incident_id,
                action=proposed_action,
                accepted=True,
                gate_status="accepted",
                decision="ACT",
                authorized_action=proposed_action,
                threshold=self.threshold,
                p_incident=p,
                uncertainty=u,
                rationale=(
                    f"NoAbstentionGate ACT ({proposed_action}): p={p:.3f} >= "
                    f"{self.threshold:.2f} (uncertainty/topology ignored)."
                ),
                supporting_cameras=sup_cams,
                contradicting_cameras=con_cams,
                not_visible_cameras=nv_cams,
                uncertainty_breakdown={"epistemic_uncertainty": round(u, 6)},
            )

        return ActionDecision(
            incident_id=incident_id,
            action="NO_ACTION",
            accepted=True,
            gate_status="accepted",
            decision="NO_ACTION",
            authorized_action="NO_ACTION",
            threshold=self.threshold,
            p_incident=p,
            uncertainty=u,
            rationale=(
                f"NoAbstentionGate NO_ACTION: p={p:.3f} < {self.threshold:.2f}."
            ),
            supporting_cameras=sup_cams,
            contradicting_cameras=con_cams,
            not_visible_cameras=nv_cams,
            uncertainty_breakdown={"epistemic_uncertainty": round(u, 6)},
        )


class GlobalThresholdGate:
    """Ablation gate using one global threshold without cost or topology checks."""

    def __init__(self, tau_global: float = 0.70) -> None:
        self.tau_global = _validate_unit_scalar(tau_global, "tau_global")

    def evaluate(
        self,
        *,
        p_incident: float,
        uncertainty: float,
        proposed_action: str,
        incident_id: str = "incident_0000",
        supporting_cameras: Sequence[str] = (),
        contradicting_cameras: Sequence[str] = (),
        not_visible_cameras: Sequence[str] = (),
    ) -> ActionDecision:
        """Authorize `proposed_action` iff p_incident >= tau_global."""
        p = _validate_unit_scalar(p_incident, "p_incident")
        u = _validate_unit_scalar(uncertainty, "uncertainty")
        sup_cams = list(supporting_cameras)
        con_cams = list(contradicting_cameras)
        nv_cams = list(not_visible_cameras)

        if p >= self.tau_global:
            return ActionDecision(
                incident_id=incident_id,
                action=proposed_action,
                accepted=True,
                gate_status="accepted",
                decision="ACT",
                authorized_action=proposed_action,
                threshold=self.tau_global,
                p_incident=p,
                uncertainty=u,
                rationale=(
                    f"GlobalThresholdGate ACT ({proposed_action}): p={p:.3f} >= "
                    f"tau_global={self.tau_global:.2f} (no cost or view-topology checks)."
                ),
                supporting_cameras=sup_cams,
                contradicting_cameras=con_cams,
                not_visible_cameras=nv_cams,
                uncertainty_breakdown={"epistemic_uncertainty": round(u, 6)},
            )

        return ActionDecision(
            incident_id=incident_id,
            action="NO_ACTION",
            accepted=True,
            gate_status="accepted",
            decision="NO_ACTION",
            authorized_action="NO_ACTION",
            threshold=self.tau_global,
            p_incident=p,
            uncertainty=u,
            rationale=(
                f"GlobalThresholdGate NO_ACTION: p={p:.3f} < tau_global={self.tau_global:.2f}."
            ),
            supporting_cameras=sup_cams,
            contradicting_cameras=con_cams,
            not_visible_cameras=nv_cams,
            uncertainty_breakdown={"epistemic_uncertainty": round(u, 6)},
        )

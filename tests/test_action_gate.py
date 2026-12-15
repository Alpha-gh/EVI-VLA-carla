"""Unit tests for Task 4: CostSensitiveActionGate and ablation baselines."""

from __future__ import annotations

from pathlib import Path

import pytest

from action_policy.action_gate import (
    CostSensitiveActionGate,
    GlobalThresholdGate,
    NoAbstentionGate,
    load_action_policy_config,
)
from evaluation.metrics import (
    compute_coverage,
    compute_selective_risk,
    compute_unsafe_action_rate,
)
from evidence.schema import EvidenceRecord, FusedBelief, QualityMetrics


def _gate() -> CostSensitiveActionGate:
    cfg_path = Path(__file__).resolve().parents[1] / "configs" / "action_policy.yaml"
    return CostSensitiveActionGate(load_action_policy_config(cfg_path))


class TestActionPolicyThresholds:
    """Verify asymmetric Bayes-optimal thresholds from configs/action_policy.yaml."""

    def test_bayes_optimal_thresholds(self) -> None:
        gate = _gate()
        assert gate.get_threshold("LOG_FOR_REVIEW") == pytest.approx(0.10)
        assert gate.get_threshold("TRAFFIC_OPERATOR_ALERT") == pytest.approx(0.25)
        assert gate.get_threshold("REQUEST_EMERGENCY_RESPONSE") == pytest.approx(0.80)


class TestCostSensitiveActionGate:
    """Verify ACT, REQUEST_MORE_EVIDENCE, HUMAN_REVIEW, NO_ACTION, and ABSTAIN."""

    def test_act_branches_across_tiers(self) -> None:
        gate = _gate()

        d_emergency = gate.evaluate(
            incident_id="inc_01",
            p_incident=0.88,
            uncertainty=0.12,
            proposed_action="REQUEST_EMERGENCY_RESPONSE",
            k_supports=2,
            k_contradicts=0,
            k_not_visible=2,
            sensor_quality=0.90,
            supporting_cameras=["CAM01", "CAM02"],
            not_visible_cameras=["CAM03", "CAM04"],
        )
        assert d_emergency.decision == "ACT"
        assert d_emergency.accepted is True
        assert d_emergency.gate_status == "accepted"
        assert d_emergency.authorized_action == "REQUEST_EMERGENCY_RESPONSE"
        assert d_emergency.supporting_cameras == ["CAM01", "CAM02"]
        assert "CAM01" in d_emergency.rationale

        d_alert = gate.evaluate(
            incident_id="inc_02",
            p_incident=0.40,
            uncertainty=0.20,
            proposed_action="TRAFFIC_OPERATOR_ALERT",
            k_supports=1,
            sensor_quality=0.75,
            supporting_cameras=["CAM03"],
        )
        assert d_alert.decision == "ACT"
        assert d_alert.authorized_action == "TRAFFIC_OPERATOR_ALERT"

        d_log = gate.evaluate(
            incident_id="inc_03",
            p_incident=0.15,
            uncertainty=0.30,
            proposed_action="LOG_FOR_REVIEW",
            k_supports=0,
            sensor_quality=0.10,
        )
        assert d_log.decision == "ACT"
        assert d_log.authorized_action == "LOG_FOR_REVIEW"

    def test_request_more_evidence_on_topology_quality_or_tier_uncertainty(self) -> None:
        gate = _gate()

        # Single supporting camera cannot authorize emergency dispatch
        d_single_cam = gate.evaluate(
            incident_id="inc_04",
            p_incident=0.92,
            uncertainty=0.10,
            proposed_action="REQUEST_EMERGENCY_RESPONSE",
            k_supports=1,
            k_not_visible=3,
            sensor_quality=0.95,
            supporting_cameras=["CAM01"],
            not_visible_cameras=["CAM02", "CAM03", "CAM04"],
        )
        assert d_single_cam.decision == "REQUEST_MORE_EVIDENCE"
        assert d_single_cam.accepted is False
        assert d_single_cam.gate_status == "escalated"
        assert d_single_cam.authorized_action is None
        assert "k_supports=1" in d_single_cam.rationale

        # Blurred / occluded visual quality fails TRAFFIC_OPERATOR_ALERT quality gate
        d_low_qual = gate.evaluate(
            incident_id="inc_05",
            p_incident=0.75,
            uncertainty=0.15,
            proposed_action="TRAFFIC_OPERATOR_ALERT",
            k_supports=2,
            sensor_quality=0.15,
            supporting_cameras=["CAM01", "CAM02"],
        )
        assert d_low_qual.decision == "REQUEST_MORE_EVIDENCE"
        assert "sensor_quality" in d_low_qual.rationale

        # Moderate uncertainty (0.32 > 0.25 tier max, <= 0.45 u_abstain) requests evidence
        d_tier_unc = gate.evaluate(
            incident_id="inc_06",
            p_incident=0.90,
            uncertainty=0.32,
            proposed_action="REQUEST_EMERGENCY_RESPONSE",
            k_supports=2,
            sensor_quality=0.85,
            supporting_cameras=["CAM01", "CAM04"],
        )
        assert d_tier_unc.decision == "REQUEST_MORE_EVIDENCE"
        assert "uncertainty=0.320" in d_tier_unc.rationale

    def test_human_review_on_conflict_and_high_uncertainty(self) -> None:
        gate = _gate()

        # High-confidence conflict across cameras -> HUMAN_REVIEW
        d_conflict = gate.evaluate(
            incident_id="inc_07",
            p_incident=0.85,
            uncertainty=0.20,
            proposed_action="REQUEST_EMERGENCY_RESPONSE",
            k_supports=2,
            k_contradicts=1,
            sensor_quality=0.90,
            supporting_cameras=["CAM01", "CAM02"],
            contradicting_cameras=["CAM04"],
            contradict_confidence=0.82,
        )
        assert d_conflict.decision == "HUMAN_REVIEW"
        assert d_conflict.accepted is False
        assert d_conflict.gate_status == "escalated"
        assert d_conflict.contradicting_cameras == ["CAM04"]
        assert "CAM04" in d_conflict.rationale

        # Low-confidence contradiction noise should NOT escalate to HUMAN_REVIEW
        d_low_conf_contra = gate.evaluate(
            incident_id="inc_07b",
            p_incident=0.88,
            uncertainty=0.15,
            proposed_action="REQUEST_EMERGENCY_RESPONSE",
            k_supports=2,
            k_contradicts=1,
            sensor_quality=0.90,
            supporting_cameras=["CAM01", "CAM02"],
            contradicting_cameras=["CAM04"],
            contradict_confidence=0.20,
        )
        assert d_low_conf_contra.decision == "ACT"

        # High epistemic uncertainty u > u_abstain -> HUMAN_REVIEW
        d_high_u = gate.evaluate(
            incident_id="inc_08",
            p_incident=0.85,
            uncertainty=0.60,
            proposed_action="REQUEST_EMERGENCY_RESPONSE",
            k_supports=2,
            sensor_quality=0.90,
        )
        assert d_high_u.decision == "HUMAN_REVIEW"
        assert d_high_u.accepted is False

    def test_no_action_and_abstain_below_threshold(self) -> None:
        gate = _gate()

        d_no_action = gate.evaluate(
            incident_id="inc_09",
            p_incident=0.60,
            uncertainty=0.12,
            proposed_action="REQUEST_EMERGENCY_RESPONSE",
            k_supports=2,
            sensor_quality=0.95,
        )
        assert d_no_action.decision == "NO_ACTION"
        assert d_no_action.accepted is True
        assert d_no_action.authorized_action == "NO_ACTION"

        d_abstain = gate.evaluate(
            incident_id="inc_10",
            p_incident=0.40,
            uncertainty=0.60,
            proposed_action="REQUEST_EMERGENCY_RESPONSE",
            k_supports=1,
            sensor_quality=0.80,
        )
        assert d_abstain.decision == "ABSTAIN"
        assert d_abstain.accepted is False
        assert d_abstain.gate_status == "abstained"

    def test_evaluate_fused_belief_end_to_end(self) -> None:
        gate = _gate()
        records = [
            EvidenceRecord(
                incident_id="carla_0042",
                dataset="carla",
                camera_id="CAM01",
                t_start=12.0,
                t_end=14.0,
                incident_type="rear_end_collision",
                observation="sedan rear-ends stopped car",
                stance="supports",
                objects=[],
                confidence=0.88,
                quality=QualityMetrics(blur=0.05, occlusion=0.05),
                sensor_status="ok",
                model="qwen3-vl-8b",
            ),
            EvidenceRecord(
                incident_id="carla_0042",
                dataset="carla",
                camera_id="CAM02",
                t_start=12.0,
                t_end=14.0,
                incident_type="rear_end_collision",
                observation="impact visible from NE corner",
                stance="supports",
                objects=[],
                confidence=0.84,
                quality=QualityMetrics(blur=0.10, occlusion=0.10),
                sensor_status="ok",
                model="qwen3-vl-8b",
            ),
        ]
        belief = FusedBelief(
            incident_id="carla_0042",
            incident_type="rear_end_collision",
            t_start=12.0,
            t_end=14.0,
            p_incident=0.89,
            uncertainty=0.11,
            supporting_cameras=["CAM01", "CAM02"],
            evidence_records=records,
        )
        decision = gate.evaluate_belief(belief, "REQUEST_EMERGENCY_RESPONSE")
        assert decision.decision == "ACT"
        assert decision.accepted is True


class TestAblationGatesAndMetricsIntegration:
    """Verify NoAbstentionGate, GlobalThresholdGate, and evaluation metrics integration."""

    def test_no_abstention_gate(self) -> None:
        gate = NoAbstentionGate()
        d1 = gate.evaluate(
            p_incident=0.55,
            uncertainty=0.90,
            proposed_action="REQUEST_EMERGENCY_RESPONSE",
        )
        assert d1.decision == "ACT"
        assert d1.accepted is True

        d2 = gate.evaluate(
            p_incident=0.45,
            uncertainty=0.90,
            proposed_action="REQUEST_EMERGENCY_RESPONSE",
        )
        assert d2.decision == "NO_ACTION"
        assert d2.accepted is True

    def test_global_threshold_gate(self) -> None:
        gate = GlobalThresholdGate(tau_global=0.70)
        # Ignores LOG_FOR_REVIEW's low cost threshold (0.10)
        d_low = gate.evaluate(
            p_incident=0.35,
            uncertainty=0.10,
            proposed_action="LOG_FOR_REVIEW",
        )
        assert d_low.decision == "NO_ACTION"

        # Ignores REQUEST_EMERGENCY_RESPONSE's 0.80 threshold & topology
        d_high = gate.evaluate(
            p_incident=0.75,
            uncertainty=0.80,
            proposed_action="REQUEST_EMERGENCY_RESPONSE",
        )
        assert d_high.decision == "ACT"

    def test_metrics_integration_with_gate_decisions(self) -> None:
        gate = _gate()
        y_true = [1, 0, 1]
        y_pred = [1, 0, 0]
        decisions = [
            gate.evaluate(
                incident_id="c1",
                p_incident=0.90,
                uncertainty=0.10,
                proposed_action="REQUEST_EMERGENCY_RESPONSE",
                k_supports=2,
                sensor_quality=0.90,
            ),
            gate.evaluate(
                incident_id="c2",
                p_incident=0.20,
                uncertainty=0.10,
                proposed_action="REQUEST_EMERGENCY_RESPONSE",
                k_supports=0,
                sensor_quality=0.90,
            ),
            gate.evaluate(
                incident_id="c3",
                p_incident=0.85,
                uncertainty=0.15,
                proposed_action="REQUEST_EMERGENCY_RESPONSE",
                k_supports=1,  # triggers REQUEST_MORE_EVIDENCE (safe deferral)
                sensor_quality=0.90,
            ),
        ]
        assert compute_coverage(decisions) == pytest.approx(2 / 3)
        assert compute_selective_risk(y_true, y_pred, decisions) == pytest.approx(0.0)
        safety = compute_unsafe_action_rate(y_true, decisions)
        assert safety["unsafe_action_rate"] == pytest.approx(0.0)
        assert safety["abstention_rate"] == pytest.approx(1 / 3)

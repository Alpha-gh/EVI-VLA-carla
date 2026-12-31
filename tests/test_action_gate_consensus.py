from action_policy.action_gate import CostSensitiveActionGate, load_action_policy_config


def test_unanimous_contradicts_returns_no_action_not_human_review() -> None:
    gate = CostSensitiveActionGate(load_action_policy_config("configs/action_policy.yaml"))
    d = gate.evaluate(
        incident_id="unanimous_neg_0001",
        p_incident=0.05,
        uncertainty=0.10,
        proposed_action="REQUEST_EMERGENCY_RESPONSE",
        k_supports=0,
        k_contradicts=4,
        k_not_visible=0,
        sensor_quality=0.90,
        contradict_confidence=0.92,
        contradicting_cameras=["CAM01", "CAM02", "CAM03", "CAM04"],
    )
    assert d.decision == "NO_ACTION"
    assert d.accepted is True
    assert d.gate_status == "accepted"


def test_true_mixed_conflict_still_escalates_to_human_review() -> None:
    gate = CostSensitiveActionGate(load_action_policy_config("configs/action_policy.yaml"))
    d = gate.evaluate(
        incident_id="mixed_conflict_0001",
        p_incident=0.75,
        uncertainty=0.35,
        proposed_action="REQUEST_EMERGENCY_RESPONSE",
        k_supports=3,
        k_contradicts=1,
        k_not_visible=0,
        sensor_quality=0.85,
        contradict_confidence=0.85,
        supporting_cameras=["CAM01", "CAM02", "CAM03"],
        contradicting_cameras=["CAM04"],
    )
    assert d.decision == "HUMAN_REVIEW"
    assert d.accepted is False
    assert d.gate_status == "escalated"

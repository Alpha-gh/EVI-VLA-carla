"""Unit tests for Task 1: Pydantic v2 evidence contracts and evaluation metrics."""

from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib
import numpy as np
import pytest
from pydantic import ValidationError

matplotlib.use("Agg")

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
from evidence.schema import (
    ActionDecision,
    DetectedObject,
    EvidenceRecord,
    FusedBelief,
    QualityMetrics,
    deserialize_evidence,
    load_evidence_jsonl,
    save_evidence_jsonl,
    serialize_evidence,
    serialize_evidence_batch,
    validate_evidence_batch,
)

SAMPLE_EVIDENCE_JSON = json.dumps(
    {
        "incident_id": "carla_0042",
        "dataset": "carla",
        "camera_id": "CAM02",
        "t_start": 12.4,
        "t_end": 14.0,
        "incident_type": "vehicle_collision",
        "observation": "white sedan hits stationary van",
        "stance": "supports",
        "objects": [{"track_id": 17, "class": "car", "bbox": [412, 220, 590, 330]}],
        "confidence": 0.81,
        "quality": {"blur": 0.10, "occlusion": 0.05},
        "sensor_status": "ok",
        "model": "qwen3-vl-8b",
    }
)


def _make_record(**overrides: object) -> EvidenceRecord:
    payload: dict[str, object] = json.loads(SAMPLE_EVIDENCE_JSON)
    payload.update(overrides)
    return EvidenceRecord.model_validate(payload)


class TestEvidenceSchema:
    """Validation and serialization tests for EVI-VLA Pydantic v2 contracts."""

    def test_exact_json_contract_roundtrip(self) -> None:
        record = deserialize_evidence(SAMPLE_EVIDENCE_JSON)
        assert record.incident_id == "carla_0042"
        assert record.stance == "supports"
        assert record.sensor_status == "ok"
        assert record.objects[0].object_class == "car"
        assert record.objects[0].bbox == [412, 220, 590, 330]

        re_serialized = serialize_evidence(record)
        parsed = json.loads(re_serialized)
        assert parsed["objects"][0]["class"] == "car"
        assert "object_class" not in parsed["objects"][0]
        assert deserialize_evidence(re_serialized) == record

    @pytest.mark.parametrize("stance", ["supports", "contradicts", "not_visible"])
    def test_valid_stances_preserved(self, stance: str) -> None:
        record = _make_record(stance=stance)
        assert record.stance == stance

    @pytest.mark.parametrize("bad_stance", ["unknown", "refutes", "", "uncertain"])
    def test_invalid_stance_rejected(self, bad_stance: str) -> None:
        with pytest.raises(ValidationError):
            _make_record(stance=bad_stance)

    @pytest.mark.parametrize("status", ["ok", "degraded", "missing"])
    def test_valid_sensor_status(self, status: str) -> None:
        record = _make_record(sensor_status=status)
        assert record.sensor_status == status

    def test_invalid_sensor_status_rejected(self) -> None:
        with pytest.raises(ValidationError):
            _make_record(sensor_status="offline")

    def test_strict_types_and_extra_forbid(self) -> None:
        # Extra fields rejected
        with pytest.raises(ValidationError):
            _make_record(unexpected_field="nope")

        # String-encoded float rejected by strict validation
        with pytest.raises(ValidationError):
            _make_record(confidence="0.81")

        # Boolean rejected for numeric fields
        with pytest.raises(ValidationError):
            _make_record(confidence=True)

        # NaN rejected
        with pytest.raises(ValidationError):
            _make_record(confidence=math.nan)

    def test_temporal_and_bbox_invariants(self) -> None:
        with pytest.raises(ValidationError):
            _make_record(t_start=15.0, t_end=14.0)

        with pytest.raises(ValidationError):
            DetectedObject(track_id=1, object_class="car", bbox=[100, 50, 90, 80])

        with pytest.raises(ValidationError):
            DetectedObject(track_id=1, object_class="car", bbox=[-1, 0, 10, 10])

        with pytest.raises(ValidationError):
            QualityMetrics(blur=1.2, occlusion=0.1)

    def test_batch_and_jsonl_helpers(self, tmp_path: Path) -> None:
        r1 = _make_record(camera_id="CAM01", stance="supports")
        r2 = _make_record(camera_id="CAM03", stance="not_visible", sensor_status="degraded")

        batch_json = serialize_evidence_batch([r1, r2])
        validated = validate_evidence_batch(batch_json)
        assert validated == [r1, r2]

        jsonl_path = tmp_path / "evidence.jsonl"
        save_evidence_jsonl([r1, r2], jsonl_path)
        loaded = load_evidence_jsonl(jsonl_path)
        assert loaded == [r1, r2]

    def test_fused_belief_and_action_decision(self) -> None:
        belief = FusedBelief(
            incident_id="carla_0042",
            incident_type="vehicle_collision",
            t_start=12.4,
            t_end=14.0,
            p_incident=0.88,
            uncertainty=0.12,
            supporting_cameras=["CAM01", "CAM02"],
            not_visible_cameras=["CAM03"],
            camera_weights={"CAM01": 0.55, "CAM02": 0.45},
        )
        assert belief.p_incident == pytest.approx(0.88)

        decision = ActionDecision(
            incident_id="carla_0042",
            action="dispatch_emergency",
            accepted=True,
            gate_status="accepted",
            p_incident=0.88,
            uncertainty=0.12,
            risk_level="high",
            supporting_cameras=["CAM01", "CAM02"],
        )
        assert decision.accepted is True

        with pytest.raises(ValidationError):
            ActionDecision(
                incident_id="carla_0042",
                action="abstain",
                accepted=True,
                gate_status="abstained",
                p_incident=0.51,
                uncertainty=0.49,
            )


class TestEvaluationMetrics:
    """Tests for classification, calibration, and selective safety metrics."""

    def test_classification_metrics(self) -> None:
        # TP=2, FP=1, FN=1, TN=2 -> acc=4/6, prec=2/3, rec=2/3, fpr=1/3, fnr=1/3
        y_true = [1, 1, 1, 0, 0, 0]
        y_pred = [1, 1, 0, 1, 0, 0]
        metrics = compute_classification_metrics(y_true, y_pred)

        assert metrics["accuracy"] == pytest.approx(4 / 6)
        assert metrics["precision"] == pytest.approx(2 / 3)
        assert metrics["recall"] == pytest.approx(2 / 3)
        assert metrics["macro_f1"] == pytest.approx(2 / 3)
        assert metrics["fpr"] == pytest.approx(1 / 3)
        assert metrics["fnr"] == pytest.approx(1 / 3)

    def test_calibration_metrics_and_plot(self, tmp_path: Path) -> None:
        y_true = [0, 0, 1, 1]
        y_prob = [0.0, 0.0, 1.0, 1.0]
        assert compute_ece(y_true, y_prob, n_bins=5) == pytest.approx(0.0)
        assert compute_brier_score(y_true, y_prob) == pytest.approx(0.0)

        y_prob_noisy = [0.2, 0.4, 0.6, 0.8]
        ece = compute_ece(y_true, y_prob_noisy, n_bins=5)
        brier = compute_brier_score(y_true, y_prob_noisy)
        assert ece > 0.0
        assert brier == pytest.approx((0.04 + 0.16 + 0.16 + 0.04) / 4)

        out_path = tmp_path / "reliability.png"
        plot_reliability_diagram(y_true, y_prob_noisy, n_bins=5, save_path=out_path)
        assert out_path.exists()
        assert out_path.stat().st_size > 0

    def test_coverage_and_selective_risk(self) -> None:
        y_true = [1, 0, 1, 0]
        y_pred = [1, 0, 0, 1]
        decisions = [True, True, False, False]

        assert compute_coverage(decisions) == pytest.approx(0.5)
        assert compute_selective_risk(y_true, y_pred, decisions) == pytest.approx(0.0)
        assert compute_selective_risk(y_true, y_pred, [False, False, False, False]) == pytest.approx(0.0)

        action_objs = [
            ActionDecision(
                incident_id="i1",
                action="dispatch_emergency",
                accepted=True,
                gate_status="accepted",
                p_incident=0.9,
                uncertainty=0.1,
            ),
            ActionDecision(
                incident_id="i2",
                action="abstain",
                accepted=False,
                gate_status="abstained",
                p_incident=0.5,
                uncertainty=0.6,
            ),
        ]
        assert compute_coverage(action_objs) == pytest.approx(0.5)

    def test_unsafe_action_rate_explicit_keys(self) -> None:
        y_true = [1, 0, 1, 0]
        # Case 0: intervene on true incident (safe)
        # Case 1: intervene on non-incident (unsafe false intervention)
        # Case 2: abstain on true incident (safe deferral)
        # Case 3: no_action on non-incident (safe)
        actions = ["dispatch", "dispatch", "abstain", "no_action"]
        result = compute_unsafe_action_rate(y_true, actions)

        assert "unsafe_action_rate" in result
        assert "uar" not in result
        assert result["unsafe_action_rate"] == pytest.approx(0.25)
        assert result["false_intervention_rate"] == pytest.approx(0.25)
        assert result["missed_incident_rate"] == pytest.approx(0.0)
        assert result["abstention_rate"] == pytest.approx(0.25)

    def test_risk_coverage_curve_and_plot(self, tmp_path: Path) -> None:
        y_true = np.array([1, 0, 1, 0, 1, 0])
        y_prob = np.array([0.95, 0.05, 0.85, 0.15, 0.20, 0.80])
        uncertainties = np.array([0.05, 0.08, 0.15, 0.20, 0.70, 0.80])

        out_path = tmp_path / "rc_curve.png"
        coverages, risks, auc_rc = compute_risk_coverage_curve(
            y_true, y_prob, uncertainties, save_path=out_path
        )
        assert coverages.shape == risks.shape
        assert coverages[-1] == pytest.approx(1.0)
        # First 4 certain predictions are all correct -> 0 risk; last 2 are wrong -> 2/6 risk
        assert risks[0] == pytest.approx(0.0)
        assert risks[3] == pytest.approx(0.0)
        assert risks[-1] == pytest.approx(2 / 6)
        assert auc_rc >= 0.0
        assert out_path.exists()
        assert out_path.stat().st_size > 0

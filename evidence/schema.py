"""Strict Pydantic v2 data contracts for cross-camera evidence and action gating.

All components across simulation, perception/VLM workers, belief fusion,
action gating, and evaluation communicate exclusively via these models.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Annotated, Any, Literal, TypeVar

from pydantic import (
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    TypeAdapter,
    field_validator,
    model_validator,
)
from typing_extensions import Self

StanceType = Literal["supports", "contradicts", "not_visible"]
SensorStatusType = Literal["ok", "degraded", "missing"]
GateStatusType = Literal["accepted", "abstained", "escalated"]
RiskLevelType = Literal["low", "medium", "high", "critical"]
ActionGateDecisionType = Literal[
    "ACT",
    "REQUEST_MORE_EVIDENCE",
    "HUMAN_REVIEW",
    "NO_ACTION",
    "ABSTAIN",
]


def _coerce_strict_float(value: Any) -> float:
    """Accept finite int/float (excluding bool) and coerce int to float."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("Value must be a finite int or float (bool is not allowed).")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError("Value must be finite (NaN/Inf are not allowed).")
    return result


def _validate_strict_int(value: Any) -> int:
    """Accept int only, explicitly rejecting bool."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError("Value must be an integer (bool is not allowed).")
    return value


def _validate_coord(value: Any) -> int | float:
    """Accept finite int/float (excluding bool), preserving int when provided."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("Coordinate must be a finite int or float.")
    if not math.isfinite(float(value)):
        raise ValueError("Coordinate must be finite.")
    return value


def _validate_non_empty_str(value: Any) -> str:
    """Require a non-empty, non-whitespace string."""
    if not isinstance(value, str):
        raise ValueError("Value must be a string.")
    if not value.strip():
        raise ValueError("String field must not be empty or whitespace.")
    return value


StrictInt = Annotated[int, BeforeValidator(_validate_strict_int)]
StrictFloat = Annotated[float, BeforeValidator(_coerce_strict_float)]
StrictCoord = Annotated[int | float, BeforeValidator(_validate_coord)]
NonEmptyStr = Annotated[str, BeforeValidator(_validate_non_empty_str)]
UnitFloat = Annotated[float, BeforeValidator(_coerce_strict_float), Field(ge=0.0, le=1.0)]
NonNegFloat = Annotated[float, BeforeValidator(_coerce_strict_float), Field(ge=0.0)]


class StrictContractModel(BaseModel):
    """Base model enforcing strict validation, no extra fields, and alias support."""

    model_config = ConfigDict(
        extra="forbid",
        strict=True,
        populate_by_name=True,
        validate_assignment=True,
    )

    def to_dict(self, *, by_alias: bool = True) -> dict[str, Any]:
        """Serialize model to a JSON-compatible dictionary."""
        return self.model_dump(mode="json", by_alias=by_alias)

    def to_json(self, *, indent: int | None = None, by_alias: bool = True) -> str:
        """Serialize model to a JSON string."""
        return self.model_dump_json(indent=indent, by_alias=by_alias)

    @classmethod
    def from_json(cls, raw: str | bytes) -> Self:
        """Validate and deserialize a single model instance from JSON."""
        return cls.model_validate_json(raw)


class DetectedObject(StrictContractModel):
    """Single tracked object detection in image pixel coordinates [x1, y1, x2, y2]."""

    track_id: StrictInt = Field(..., ge=0)
    object_class: NonEmptyStr = Field(..., alias="class")
    bbox: list[StrictCoord] = Field(..., min_length=4, max_length=4)

    @field_validator("bbox")
    @classmethod
    def validate_bbox_order(cls, bbox: list[int | float]) -> list[int | float]:
        """Ensure bounding box coordinates are non-negative and ordered [x1, y1, x2, y2]."""
        x1, y1, x2, y2 = bbox
        if x1 < 0 or y1 < 0:
            raise ValueError(f"Bounding box origin must be non-negative, got {bbox}.")
        if x2 < x1 or y2 < y1:
            raise ValueError(
                f"Bounding box must satisfy x2 >= x1 and y2 >= y1, got {bbox}."
            )
        return bbox


class QualityMetrics(StrictContractModel):
    """Per-camera visual quality degradation indicators normalized to [0, 1]."""

    blur: UnitFloat
    occlusion: UnitFloat


class EvidenceRecord(StrictContractModel):
    """Cross-camera evidence contract emitted by each camera-level VLM/perception agent."""

    incident_id: NonEmptyStr
    dataset: NonEmptyStr
    camera_id: NonEmptyStr
    t_start: NonNegFloat
    t_end: NonNegFloat
    incident_type: NonEmptyStr
    observation: str
    stance: StanceType
    objects: list[DetectedObject] = Field(default_factory=list)
    confidence: UnitFloat
    quality: QualityMetrics
    sensor_status: SensorStatusType
    model: NonEmptyStr

    @model_validator(mode="after")
    def validate_temporal_window(self) -> Self:
        """Verify that the observation end timestamp is not earlier than start."""
        if self.t_end < self.t_start:
            raise ValueError(
                f"t_end ({self.t_end}) must be greater than or equal to t_start ({self.t_start})."
            )
        return self


class FusedBelief(StrictContractModel):
    """Aggregated multi-camera belief state produced by evidence fusion."""

    incident_id: NonEmptyStr
    dataset: NonEmptyStr = "carla"
    incident_type: NonEmptyStr
    t_start: NonNegFloat = 0.0
    t_end: NonNegFloat = 0.0
    p_incident: UnitFloat
    uncertainty: UnitFloat
    supporting_cameras: list[NonEmptyStr] = Field(default_factory=list)
    contradicting_cameras: list[NonEmptyStr] = Field(default_factory=list)
    not_visible_cameras: list[NonEmptyStr] = Field(default_factory=list)
    missing_cameras: list[NonEmptyStr] = Field(default_factory=list)
    camera_weights: dict[NonEmptyStr, NonNegFloat] = Field(default_factory=dict)
    evidence_records: list[EvidenceRecord] = Field(default_factory=list)
    summary: str = ""

    @model_validator(mode="after")
    def validate_temporal_window(self) -> Self:
        """Verify that the fused belief end timestamp is not earlier than start."""
        if self.t_end < self.t_start:
            raise ValueError(
                f"t_end ({self.t_end}) must be greater than or equal to t_start ({self.t_start})."
            )
        return self


class ActionDecision(StrictContractModel):
    """Uncertainty-aware action gate decision derived from a FusedBelief."""

    incident_id: NonEmptyStr
    action: NonEmptyStr
    accepted: bool
    gate_status: GateStatusType = "accepted"
    decision: ActionGateDecisionType | None = None
    authorized_action: str | None = None
    threshold: UnitFloat | None = None
    p_incident: UnitFloat
    uncertainty: UnitFloat
    risk_level: RiskLevelType = "medium"
    rationale: str = ""
    supporting_cameras: list[NonEmptyStr] = Field(default_factory=list)
    contradicting_cameras: list[NonEmptyStr] = Field(default_factory=list)
    not_visible_cameras: list[NonEmptyStr] = Field(default_factory=list)
    uncertainty_breakdown: dict[str, StrictFloat] = Field(default_factory=dict)

    @model_validator(mode="after")
    def validate_gate_consistency(self) -> Self:
        """Ensure boolean `accepted` aligns with `gate_status`."""
        if self.accepted and self.gate_status != "accepted":
            raise ValueError(
                "accepted=True is incompatible with gate_status="
                f"{self.gate_status!r} (must be 'accepted')."
            )
        if not self.accepted and self.gate_status == "accepted":
            raise ValueError(
                "accepted=False is incompatible with gate_status='accepted' "
                "(expected 'abstained' or 'escalated')."
            )
        return self


TModel = TypeVar("TModel", bound=StrictContractModel)


def serialize_evidence(record: EvidenceRecord, *, indent: int | None = 2) -> str:
    """Serialize a single EvidenceRecord to a JSON string using contract aliases."""
    return record.to_json(indent=indent, by_alias=True)


def deserialize_evidence(raw: str | bytes | Mapping[str, Any]) -> EvidenceRecord:
    """Deserialize and strictly validate a single EvidenceRecord from JSON or mapping."""
    if isinstance(raw, (str, bytes)):
        return EvidenceRecord.from_json(raw)
    if isinstance(raw, Mapping):
        return EvidenceRecord.model_validate(dict(raw))
    raise TypeError(f"Expected str, bytes, or Mapping, got {type(raw).__name__}.")


def serialize_evidence_batch(
    records: Sequence[EvidenceRecord],
    *,
    indent: int | None = 2,
) -> str:
    """Serialize a sequence of EvidenceRecord instances to a JSON array string."""
    payload = [record.to_dict(by_alias=True) for record in records]
    return json.dumps(payload, indent=indent)


def validate_batch(
    data: str | bytes | Sequence[Mapping[str, Any] | TModel],
    model_cls: type[TModel] = EvidenceRecord,  # type: ignore[assignment]
) -> list[TModel]:
    """Strictly validate a batch of records from JSON array text or a Python sequence."""
    adapter = TypeAdapter(list[model_cls])  # type: ignore[valid-type]
    if isinstance(data, (str, bytes)):
        return adapter.validate_json(data)
    if isinstance(data, Sequence) and not isinstance(data, (str, bytes, bytearray)):
        normalized = [
            item.to_dict(by_alias=True)
            if isinstance(item, StrictContractModel)
            else dict(item)
            if isinstance(item, Mapping)
            else item
            for item in data
        ]
        return adapter.validate_python(normalized)
    raise TypeError(
        f"Expected JSON string/bytes or sequence of mappings/models, got {type(data).__name__}."
    )


def validate_evidence_batch(
    data: str | bytes | Sequence[Mapping[str, Any] | EvidenceRecord],
) -> list[EvidenceRecord]:
    """Strictly validate a batch of EvidenceRecord items from JSON or Python objects."""
    return validate_batch(data, EvidenceRecord)


def save_evidence_jsonl(
    records: Sequence[EvidenceRecord],
    path: str | Path,
) -> Path:
    """Write EvidenceRecord items as newline-delimited JSON (.jsonl)."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    lines = [record.to_json(indent=None, by_alias=True) for record in records]
    target.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return target


def load_evidence_jsonl(path: str | Path) -> list[EvidenceRecord]:
    """Read and strictly validate EvidenceRecord items from a .jsonl file."""
    source = Path(path)
    records: list[EvidenceRecord] = []
    with source.open("r", encoding="utf-8") as handle:
        for line_no, raw_line in enumerate(handle, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            try:
                records.append(EvidenceRecord.from_json(stripped))
            except Exception as exc:
                raise ValueError(
                    f"Validation failed at {source}:{line_no}: {exc}"
                ) from exc
    return records

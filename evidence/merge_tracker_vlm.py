"""Merge Student 1 tracker/Re-ID/quality JSONL with VLM EvidenceRecord JSONL."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from evidence.schema import EvidenceRecord, load_evidence_jsonl


def merge_records(vlm_jsonl: Path, tracker_jsonl: Path, out_jsonl: Path) -> int:
    vlm_recs = load_evidence_jsonl(vlm_jsonl)
    trk_recs = load_evidence_jsonl(tracker_jsonl)
    trk_map = {(r.incident_id, r.camera_id): r for r in trk_recs}

    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    matched = 0
    overridden_missing = 0

    with out_jsonl.open("w", encoding="utf-8") as fout:
        for vrec in vlm_recs:
            data = vrec.model_dump(by_alias=True)
            trec = trk_map.get((vrec.incident_id, vrec.camera_id))
            if trec is not None:
                matched += 1
                tdata = trec.model_dump(by_alias=True)
                data["objects"] = tdata["objects"]
                data["quality"] = tdata["quality"]
                data["sensor_status"] = tdata["sensor_status"]
                data["model"] = f"{vrec.model}+{trec.model}"
                if trec.sensor_status == "missing":
                    data["stance"] = "not_visible"
                    data["confidence"] = 0.0
                    overridden_missing += 1

            merged = EvidenceRecord.model_validate(data)
            fout.write(merged.to_json(indent=None, by_alias=True) + "\n")

    print(
        f"[PASS] Merged {len(vlm_recs)} records -> {out_jsonl} "
        f"(tracker matched: {matched}/{len(vlm_recs)}, missing-cam overrides: {overridden_missing})"
    )
    return len(vlm_recs)


def main() -> None:
    p = argparse.ArgumentParser(description="Merge Student 1 tracker JSONL into VLM JSONL.")
    p.add_argument("--vlm-jsonl", type=Path, required=True)
    p.add_argument("--tracker-jsonl", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    merge_records(args.vlm_jsonl, args.tracker_jsonl, args.out)


if __name__ == "__main__":
    main()
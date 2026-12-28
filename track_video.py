import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from ultralytics import YOLO


def select_device(requested: str) -> str:
    if requested != "auto":
        return requested
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch, "xpu") and torch.xpu.is_available():
        return "xpu"
    return "cpu"


def compute_crop_blur(crop_bgr: np.ndarray) -> float:
    """Calibrated blur score in (0, 1] (lower = sharper, higher = blurrier)."""
    if crop_bgr.size == 0 or crop_bgr.shape[0] < 8 or crop_bgr.shape[1] < 8:
        return 1.0
    gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, (128, 128), interpolation=cv2.INTER_AREA)
    lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    return round(float(np.clip(1.0 / (1.0 + (lap_var / 350.0)), 0.0, 1.0)), 4)


def compute_box_occlusion(box, all_boxes, frame_w: int, frame_h: int) -> float:
    """Estimates occlusion in [0, 1] from overlap with other boxes + border truncation."""
    x1, y1, x2, y2 = box
    area = max((x2 - x1) * (y2 - y1), 1.0)
    max_overlap = 0.0
    for ox1, oy1, ox2, oy2 in all_boxes:
        if (
            abs(ox1 - x1) < 1e-2
            and abs(oy1 - y1) < 1e-2
            and abs(ox2 - x2) < 1e-2
            and abs(oy2 - y2) < 1e-2
        ):
            continue
        ix1, iy1 = max(x1, ox1), max(y1, oy1)
        ix2, iy2 = min(x2, ox2), min(y2, oy2)
        inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
        if inter > 0:
            max_overlap = max(max_overlap, inter / area)

    edge_penalty = (
        0.25
        if (x1 <= 5 or y1 <= 5 or x2 >= frame_w - 5 or y2 >= frame_h - 5)
        else 0.0
    )
    return round(float(np.clip(max(max_overlap, edge_penalty), 0.0, 1.0)), 4)


def parse_args():
    p = argparse.ArgumentParser(
        description="EVI-VLA Reusable Single-Camera Tracker (YOLO26-m + ByteTrack + Quality Estimation)"
    )
    p.add_argument("--video", required=True, help="Path to input video file (.mp4, .avi)")
    p.add_argument("--incident-id", default=None, help="Incident/scenario ID (default: video filename)")
    p.add_argument("--dataset", default="carla", help="Dataset tag: carla | wts | cityflowv2")
    p.add_argument("--camera-id", default="CAM01", help="Camera identifier (e.g., CAM01, c006)")
    p.add_argument("--out-dir", default="results/tracked_output", help="Output directory")
    p.add_argument("--model", default="yolo26m.pt", help="Ultralytics YOLO weights path")
    p.add_argument("--tracker", default="bytetrack.yaml", help="Tracker config (bytetrack.yaml or botsort.yaml)")
    p.add_argument("--imgsz", type=int, default=640, help="Inference image size")
    p.add_argument("--conf", type=float, default=0.25, help="Detection confidence threshold")
    p.add_argument(
        "--classes",
        type=int,
        nargs="+",
        default=[0, 2, 3, 5, 7],
        help="COCO class IDs (default: 0=person, 2=car, 3=motorcycle, 5=bus, 7=truck)",
    )
    p.add_argument("--window-sec", type=float, default=2.0, help="Evidence record window length in seconds")
    p.add_argument("--t-offset", type=float, default=0.0, help="Camera sync start-time offset (seconds)")
    p.add_argument("--device", default="auto", help="Compute device: auto | cuda | xpu | cpu")
    p.add_argument("--max-frames", type=int, default=0, help="Stop after N frames (0 = full video)")
    p.add_argument(
        "--include-extra-uq",
        action="store_true",
        help="Include extra per-object quality/uncertainty keys (off by default for strict schema.py)",
    )
    p.add_argument("--save-video", action="store_true", help="Save annotated tracking preview video")
    return p.parse_args()


def main():
    args = parse_args()
    video_path = Path(args.video)
    if not video_path.exists():
        raise FileNotFoundError(f"Video not found: {video_path}")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    incident_id = args.incident_id or video_path.stem
    device = select_device(args.device)

    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 10.0
    frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()

    writer = None
    if args.save_video:
        out_vid = out_dir / f"{incident_id}_{args.camera_id}_tracked.mp4"
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(out_vid), fourcc, fps, (frame_w, frame_h))

    print(f"[EVI-VLA Tracker] Video={video_path.name} | Device={device} | Model={args.model} | FPS={fps:.1f}")
    model = YOLO(args.model)

    rows = []
    frame_idx = 0
    t0 = time.time()

    results = model.track(
        source=str(video_path),
        tracker=args.tracker,
        imgsz=args.imgsz,
        conf=args.conf,
        classes=args.classes,
        device=device,
        stream=True,
        persist=True,
        verbose=False,
    )

    for res in results:
        frame_idx += 1
        timestamp = max(0.0, round(args.t_offset + (frame_idx - 1) / fps, 3))
        frame_bgr = res.orig_img

        if res.boxes is not None and res.boxes.id is not None:
            boxes = res.boxes.xyxy.cpu().numpy()
            ids = res.boxes.id.int().cpu().tolist()
            clss = res.boxes.cls.int().cpu().tolist()
            confs = res.boxes.conf.cpu().tolist()
            all_boxes_list = boxes.tolist()

            for box, tid, cls_id, conf in zip(boxes, ids, clss, confs):
                x1, y1, x2, y2 = [float(v) for v in box]
                ix1, iy1 = max(0, int(x1)), max(0, int(y1))
                ix2, iy2 = min(frame_w, int(x2)), min(frame_h, int(y2))

                blur = compute_crop_blur(frame_bgr[iy1:iy2, ix1:ix2])
                occ = compute_box_occlusion((x1, y1, x2, y2), all_boxes_list, frame_w, frame_h)

                rows.append({
                    "incident_id": incident_id,
                    "camera_id": args.camera_id,
                    "frame": frame_idx,
                    "timestamp": timestamp,
                    "track_id": max(0, int(tid)),
                    "class": model.names[cls_id],
                    "x1": max(0.0, round(x1, 1)),
                    "y1": max(0.0, round(y1, 1)),
                    "x2": max(0.0, round(x2, 1)),
                    "y2": max(0.0, round(y2, 1)),
                    "confidence": round(float(np.clip(conf, 0.0, 1.0)), 4),
                    "blur": blur,
                    "occlusion": occ,
                })

        if writer is not None:
            writer.write(res.plot())

        if args.max_frames > 0 and frame_idx >= args.max_frames:
            break

    if writer is not None:
        writer.release()

    elapsed = time.time() - t0
    run_fps = frame_idx / max(elapsed, 1e-6)

    # 1. Save per-frame tracks CSV
    out_csv = out_dir / f"{incident_id}_{args.camera_id}_tracks.csv"
    df = pd.DataFrame(rows)
    df.to_csv(out_csv, index=False)

    # 2. Export windowed evidence JSONL in strict shared team schema
    out_jsonl = out_dir / f"{incident_id}_{args.camera_id}_evidence.jsonl"
    records = []

    if len(df) > 0:
        df["window_id"] = ((df["timestamp"] - args.t_offset) // args.window_sec).astype(int)
        for win_id, grp in df.groupby("window_id"):
            t_start = max(0.0, round(float(grp["timestamp"].min()), 3))
            t_end = max(t_start, round(float(grp["timestamp"].max()), 3))

            objects = []
            win_blurs, win_occs = [], []
            for tid, obj_grp in grp.groupby("track_id"):
                best = obj_grp.loc[obj_grp["confidence"].idxmax()]
                win_blurs.append(float(best["blur"]))
                win_occs.append(float(best["occlusion"]))

                bx1 = max(0.0, round(float(best["x1"]), 1))
                by1 = max(0.0, round(float(best["y1"]), 1))
                bx2 = max(bx1, round(float(best["x2"]), 1))
                by2 = max(by1, round(float(best["y2"]), 1))

                obj_entry = {
                    "track_id": max(0, int(tid)),
                    "class": str(best["class"]),
                    "bbox": [bx1, by1, bx2, by2],
                }
                if args.include_extra_uq:
                    obj_entry["det_confidence"] = round(float(best["confidence"]), 4)
                    obj_entry["quality"] = {
                        "blur": round(float(best["blur"]), 4),
                        "occlusion": round(float(best["occlusion"]), 4),
                    }
                objects.append(obj_entry)

            mean_blur = round(float(np.clip(np.mean(win_blurs), 0.0, 1.0)), 4)
            mean_occ = round(float(np.clip(np.mean(win_occs), 0.0, 1.0)), 4)
            mean_conf = round(float(np.clip(grp["confidence"].mean(), 0.0, 1.0)), 4)
            sensor_status = "degraded" if (mean_blur > 0.70 or mean_occ > 0.50) else "ok"

            class_counts = pd.Series([o["class"] for o in objects]).value_counts().to_dict()
            obs_summary = ", ".join(f"{cnt} {cls}" for cls, cnt in class_counts.items())

            rec = {
                "incident_id": f"{incident_id}_w{int(win_id):04d}",
                "dataset": args.dataset,
                "camera_id": args.camera_id,
                "t_start": t_start,
                "t_end": t_end,
                "incident_type": "unknown",
                "observation": f"Tracked {obs_summary} in {args.camera_id}",
                "stance": "supports",
                "objects": objects,
                "confidence": mean_conf,
                "quality": {"blur": mean_blur, "occlusion": mean_occ},
                "sensor_status": sensor_status,
                "model": f"{Path(args.model).stem}+{Path(args.tracker).stem}",
            }
            if args.include_extra_uq:
                rec["uncertainty"] = {
                    "visual_quality_risk": round(float(0.5 * mean_blur + 0.5 * mean_occ), 4),
                }
            records.append(rec)
    else:
        t0_safe = max(0.0, round(args.t_offset, 3))
        records.append({
            "incident_id": f"{incident_id}_w0000",
            "dataset": args.dataset,
            "camera_id": args.camera_id,
            "t_start": t0_safe,
            "t_end": max(t0_safe, round(args.t_offset + frame_idx / fps, 3)),
            "incident_type": "unknown",
            "observation": f"No tracked vehicles or pedestrians visible in {args.camera_id}",
            "stance": "not_visible",
            "objects": [],
            "confidence": 0.0,
            "quality": {"blur": 0.0, "occlusion": 0.0},
            "sensor_status": "ok",
            "model": f"{Path(args.model).stem}+{Path(args.tracker).stem}",
        })

    with out_jsonl.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec) + "\n")

    print(
        f"Done in {elapsed:.1f}s ({run_fps:.2f} FPS) | "
        f"Frames: {frame_idx} | Detections: {len(df)} | Windows: {len(records)}"
    )
    print(f"Tracks CSV    -> {out_csv}")
    print(f"Evidence JSON -> {out_jsonl}")


if __name__ == "__main__":
    main()
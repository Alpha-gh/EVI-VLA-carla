import argparse
import contextlib
import io
import json
import sys
import tempfile
import time
from pathlib import Path

import cv2

import track_video


def load_done_keys(out_jsonl: Path) -> set[tuple[str, str]]:
    done: set[tuple[str, str]] = set()
    if not out_jsonl.exists():
        return done
    for line in out_jsonl.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        obj = json.loads(line)
        inc, cam = obj.get("incident_id"), obj.get("camera_id")
        if inc and cam:
            done.add((str(inc), str(cam)))
    return done


def frames_to_mp4(frames: list[Path], out_mp4: Path, fps: float) -> None:
    first = cv2.imread(str(frames[0]))
    if first is None:
        raise RuntimeError(f"Failed to read frame: {frames[0]}")
    h, w = first.shape[:2]
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_mp4), fourcc, fps, (w, h))
    if not writer.isOpened():
        raise RuntimeError(f"VideoWriter failed to open: {out_mp4}")
    writer.write(first)
    for fp in frames[1:]:
        img = cv2.imread(str(fp))
        if img is None:
            continue
        if img.shape[1] != w or img.shape[0] != h:
            img = cv2.resize(img, (w, h))
        writer.write(img)
    writer.release()


def reset_tracker_state(model) -> None:
    pred = getattr(model, "predictor", None)
    if pred is not None:
        for trk in getattr(pred, "trackers", []):
            if hasattr(trk, "reset"):
                trk.reset()
        pred.trackers = []
        if hasattr(pred, "vid_path"):
            pred.vid_path = [None] * len(pred.vid_path) if isinstance(pred.vid_path, list) else None
    try:
        from ultralytics.trackers.basetrack import BaseTrack
        BaseTrack.reset_id()
    except Exception:
        pass


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--split", type=Path, required=True)
    p.add_argument("--out-jsonl", type=Path, required=True)
    p.add_argument("--model", default="yolo26m.pt")
    p.add_argument("--tracker", default="bytetrack.yaml")
    p.add_argument("--device", default="cuda")
    p.add_argument("--max-clips", type=int, default=0, help="0 = all clips")
    args = p.parse_args()

    raw = json.loads(args.split.read_text(encoding="utf-8"))
    items = raw if isinstance(raw, list) else raw.get("episodes", [])
    total_pairs = sum(len(it.get("camera_ids", ["CAM01", "CAM02", "CAM03", "CAM04"])) for it in items)

    args.out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    done = load_done_keys(args.out_jsonl)

    # Load YOLO once and reuse across all clips
    cached_model = track_video.YOLO(args.model)
    track_video.YOLO = lambda _model_path: cached_model

    processed = 0
    skipped_done = 0
    missing_cams: list[str] = []
    t_all = time.perf_counter()

    with args.out_jsonl.open("a", encoding="utf-8") as fout:
        for item in items:
            ep_id = str(item["episode_id"])
            ep_dir = Path(item["episode_dir"])
            cam_ids = item.get("camera_ids", ["CAM01", "CAM02", "CAM03", "CAM04"])

            meta_path = ep_dir / "metadata.json"
            meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
            fps = float(meta.get("fps", 10.0))
            start_ts = float(meta.get("start_timestamp", 0.0))

            for cam_id in cam_ids:
                if (ep_id, cam_id) in done:
                    skipped_done += 1
                    continue

                cam_dir = ep_dir / cam_id
                frames = sorted(cam_dir.glob("*.png")) if cam_dir.exists() else []
                if not frames:
                    missing_cams.append(f"{ep_id}/{cam_id}")
                    continue

                window_sec = max(1.0, (len(frames) / fps) + 0.5)
                t0 = time.perf_counter()

                with tempfile.TemporaryDirectory() as tmp:
                    tmp_path = Path(tmp)
                    tmp_mp4 = tmp_path / f"{ep_id}_{cam_id}.mp4"
                    tmp_out = tmp_path / "trk_out"
                    tmp_out.mkdir()

                    frames_to_mp4(frames, tmp_mp4, fps)
                    reset_tracker_state(cached_model)

                    orig_argv = sys.argv
                    sys.argv = [
                        "track_video.py",
                        "--video", str(tmp_mp4),
                        "--incident-id", ep_id,
                        "--dataset", "carla",
                        "--camera-id", cam_id,
                        "--out-dir", str(tmp_out),
                        "--model", args.model,
                        "--tracker", args.tracker,
                        "--window-sec", f"{window_sec:.3f}",
                        "--t-offset", f"{start_ts:.3f}",
                        "--device", args.device,
                    ]
                    buf = io.StringIO()
                    try:
                        with contextlib.redirect_stdout(buf):
                            track_video.main()
                    except Exception:
                        print(buf.getvalue())
                        raise
                    finally:
                        sys.argv = orig_argv

                    jsonl_files = sorted(tmp_out.rglob("*.jsonl"))
                    if not jsonl_files:
                        raise RuntimeError(f"No .jsonl produced for {ep_id}/{cam_id} in {tmp_out}")

                    emitted = []
                    for jf in jsonl_files:
                        emitted.extend(
                            ln.strip() for ln in jf.read_text(encoding="utf-8").splitlines() if ln.strip()
                        )
                    if len(emitted) != 1:
                        print(f"[WARN] {ep_id}/{cam_id} emitted {len(emitted)} records (expected 1)")

                    for ln in emitted:
                        obj = json.loads(ln)
                        # Strip track_video.py's _w0000 suffix so merge_tracker_vlm.py matches ep_id
                        obj["incident_id"] = ep_id
                        fout.write(json.dumps(obj) + "\n")
                    fout.flush()

                done.add((ep_id, cam_id))
                processed += 1
                dt = time.perf_counter() - t0
                avg = (time.perf_counter() - t_all) / processed
                print(
                    f"[{skipped_done + processed}/{total_pairs}] {ep_id}/{cam_id} "
                    f"({len(frames)}f @ {fps:g}fps) -> {len(emitted)} rec in {dt:.2f}s (avg {avg:.2f}s/clip)"
                )

                if args.max_clips and processed >= args.max_clips:
                    break
            if args.max_clips and processed >= args.max_clips:
                break

    total_dt = time.perf_counter() - t_all
    print(
        f"[DONE] processed={processed}, skipped_existing={skipped_done}, "
        f"missing_empty_cams={len(missing_cams)}, elapsed={total_dt:.1f}s -> {args.out_jsonl}"
    )
    if missing_cams:
        print("Missing/empty cameras (first 10):", missing_cams[:10])


if __name__ == "__main__":
    main()

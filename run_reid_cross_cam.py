import argparse
import json
import shutil
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torchvision import transforms
from ultralytics import YOLO

from reid.extract_s02_reid_v2 import ResNet50ReID

CLASS_NAMES = {0: "person", 2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}
VEHICLE_CLASSES = {"car", "motorcycle", "bus", "truck"}
SAMPLES_PER_TRACK = 8


def load_reid_cuda(ckpt_path: Path, device: str):
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    img_size = tuple(ckpt.get("img_size", (224, 224)))
    model = ResNet50ReID(ckpt["num_classes"])
    model.load_state_dict(ckpt["model"])
    model.eval().to(device)
    tf = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize(img_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    return model, tf


@torch.no_grad()
def encode_crops_tta(model, tf, crops_rgb: list[np.ndarray], device: str, batch_size: int = 64) -> np.ndarray:
    feats = []
    for i in range(0, len(crops_rgb), batch_size):
        batch = torch.stack([tf(c) for c in crops_rgb[i : i + batch_size]]).to(device)
        e1 = model(batch)
        e2 = model(torch.flip(batch, dims=[3]))
        feats.append(F.normalize(e1 + e2, dim=1).cpu().numpy().astype(np.float32))
    return np.vstack(feats)


def load_missing_cams(evidence_jsonl: Path | None) -> set[tuple[str, str]]:
    missing: set[tuple[str, str]] = set()
    if evidence_jsonl is None or not evidence_jsonl.exists():
        return missing
    for line in evidence_jsonl.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if r.get("sensor_status") == "missing":
            missing.add((str(r["incident_id"]), str(r["camera_id"])))
    return missing


def reset_tracker_state(model) -> None:
    pred = getattr(model, "predictor", None)
    if pred is not None:
        for trk in getattr(pred, "trackers", []):
            if hasattr(trk, "reset"):
                trk.reset()
        if hasattr(pred, "trackers"):
            delattr(pred, "trackers")
    try:
        from ultralytics.trackers.basetrack import BaseTrack
        BaseTrack.reset_id()
    except Exception:
        pass


def match_episode_vehicles(tracklets: list[dict], sim_thresh: float) -> tuple[list[dict], list[float], int, int]:
    """Greedy 1-to-1 same-class cosine matching across distinct cameras."""
    veh = [t for t in tracklets if t["class"] in VEHICLE_CLASSES]
    by_cam: dict[str, list[dict]] = {}
    for t in veh:
        by_cam.setdefault(t["camera_id"], []).append(t)

    cams = sorted(by_cam.keys())
    pairs: list[dict] = []
    top1_sims: list[float] = []

    parent = {i: i for i in range(len(veh))}
    idx_map = {(t["camera_id"], t["track_id"]): i for i, t in enumerate(veh)}

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb

    for i in range(len(cams)):
        for j in range(i + 1, len(cams)):
            ca, cb = cams[i], cams[j]
            la, lb = by_cam[ca], by_cam[cb]
            ea = np.vstack([t["emb"] for t in la])
            eb = np.vstack([t["emb"] for t in lb])
            sim_mat = ea @ eb.T

            candidates = []
            for ai, ta in enumerate(la):
                best_for_a = -1.0
                for bi, tb in enumerate(lb):
                    if ta["class"] != tb["class"]:
                        continue
                    s = float(sim_mat[ai, bi])
                    if s > best_for_a:
                        best_for_a = s
                    if s >= sim_thresh:
                        candidates.append((s, ai, bi))
                if best_for_a >= 0.0:
                    top1_sims.append(best_for_a)

            candidates.sort(key=lambda x: x[0], reverse=True)
            used_a, used_b = set(), set()
            for s, ai, bi in candidates:
                if ai in used_a or bi in used_b:
                    continue
                used_a.add(ai)
                used_b.add(bi)
                ta, tb = la[ai], lb[bi]
                pairs.append({
                    "cam_a": ca,
                    "track_id_a": int(ta["track_id"]),
                    "cam_b": cb,
                    "track_id_b": int(tb["track_id"]),
                    "class": ta["class"],
                    "cosine_sim": round(s, 4),
                })
                union(idx_map[(ca, ta["track_id"])], idx_map[(cb, tb["track_id"])])

    comp_cams: dict[int, set[str]] = {}
    for k, t in enumerate(veh):
        comp_cams.setdefault(find(k), set()).add(t["camera_id"])
    multi_cam_comps = [cs for cs in comp_cams.values() if len(cs) >= 2]
    max_span = max((len(cs) for cs in comp_cams.values()), default=0)
    return pairs, top1_sims, len(multi_cam_comps), max_span


def save_shard_atomic(ep_npz: Path, ep_meta: Path, ep_id: str, active_cams: int, ep_tracklets: list[dict]) -> None:
    tmp_npz = ep_npz.with_suffix(".tmp.npz")
    tmp_meta = ep_meta.with_suffix(".tmp.json")

    if ep_tracklets:
        np.savez_compressed(
            tmp_npz,
            episode_ids=np.array([ep_id] * len(ep_tracklets)),
            cam_ids=np.array([t["camera_id"] for t in ep_tracklets]),
            track_ids=np.array([t["track_id"] for t in ep_tracklets], dtype=np.int32),
            classes=np.array([t["class"] for t in ep_tracklets]),
            t_starts=np.array([t["t_start"] for t in ep_tracklets], dtype=np.float64),
            t_ends=np.array([t["t_end"] for t in ep_tracklets], dtype=np.float64),
            n_crops=np.array([t["n_crops"] for t in ep_tracklets], dtype=np.int32),
            embeddings=np.vstack([t["emb"] for t in ep_tracklets]).astype(np.float32),
        )
    else:
        np.savez_compressed(
            tmp_npz,
            episode_ids=np.empty((0,), dtype="<U1"),
            cam_ids=np.empty((0,), dtype="<U1"),
            track_ids=np.empty((0,), dtype=np.int32),
            classes=np.empty((0,), dtype="<U1"),
            t_starts=np.empty((0,), dtype=np.float64),
            t_ends=np.empty((0,), dtype=np.float64),
            n_crops=np.empty((0,), dtype=np.int32),
            embeddings=np.empty((0, 2048), dtype=np.float32),
        )
    tmp_npz.replace(ep_npz)

    tmp_meta.write_text(json.dumps({"episode_id": ep_id, "active_cams": active_cams}), encoding="utf-8")
    tmp_meta.replace(ep_meta)


def load_shard_tracklets(ep_npz: Path, ep_meta: Path) -> tuple[int, list[dict]]:
    meta = json.loads(ep_meta.read_text(encoding="utf-8"))
    active_cams = int(meta["active_cams"])
    tracklets: list[dict] = []
    with np.load(ep_npz, allow_pickle=False) as d:
        n = len(d["track_ids"])
        for i in range(n):
            tracklets.append({
                "camera_id": str(d["cam_ids"][i]),
                "track_id": int(d["track_ids"][i]),
                "class": str(d["classes"][i]),
                "t_start": float(d["t_starts"][i]),
                "t_ends": float(d["t_ends"][i]),
                "n_crops": int(d["n_crops"][i]),
                "emb": d["embeddings"][i].astype(np.float32),
            })
    return active_cams, tracklets


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--split", type=Path, required=True)
    p.add_argument("--evidence-jsonl", type=Path, default=None)
    p.add_argument("--out-npz", type=Path, required=True)
    p.add_argument("--out-matches", type=Path, required=True)
    p.add_argument("--yolo-model", default="yolo26m.pt")
    p.add_argument("--reid-ckpt", type=Path, default=Path("checkpoints/reid_resnet50_cityflow_v2.pth"))
    p.add_argument("--tracker", default="bytetrack.yaml")
    p.add_argument("--conf", type=float, default=0.25)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--sim-thresh", type=float, default=0.70)
    p.add_argument("--device", default="cuda")
    p.add_argument("--max-episodes", type=int, default=0)
    p.add_argument("--keep-cache", action="store_true")
    args = p.parse_args()

    raw = json.loads(args.split.read_text(encoding="utf-8"))
    items = raw if isinstance(raw, list) else raw.get("episodes", [])
    if args.max_episodes > 0:
        items = items[: args.max_episodes]

    missing_cams = load_missing_cams(args.evidence_jsonl)
    cache_dir = args.out_npz.parent / f".{args.out_npz.stem}_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    args.out_npz.parent.mkdir(parents=True, exist_ok=True)
    args.out_matches.parent.mkdir(parents=True, exist_ok=True)

    todo = []
    for item in items:
        ep_id = str(item["episode_id"])
        if not ((cache_dir / f"{ep_id}.npz").exists() and (cache_dir / f"{ep_id}.json").exists()):
            todo.append(item)

    print(
        f"Split episodes={len(items)} | cached={len(items) - len(todo)} | to_run={len(todo)} "
        f"| skipping {len(missing_cams)} missing cams"
    )

    t_start_all = time.perf_counter()
    if todo:
        yolo = YOLO(args.yolo_model)
        reid_model, reid_tf = load_reid_cuda(args.reid_ckpt, args.device)

        for idx, item in enumerate(todo, 1):
            ep_id = str(item["episode_id"])
            ep_dir = Path(item["episode_dir"])
            cam_ids = item.get("camera_ids", ["CAM01", "CAM02", "CAM03", "CAM04"])

            meta_path = ep_dir / "metadata.json"
            meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
            fps = float(meta.get("fps", 10.0))
            start_ts = float(meta.get("start_timestamp", 0.0))

            t0 = time.perf_counter()
            ep_tracklets: list[dict] = []
            active_cams = 0

            for cam_id in cam_ids:
                if (ep_id, cam_id) in missing_cams:
                    continue
                cam_dir = ep_dir / cam_id
                frames = sorted(cam_dir.glob("*.png")) if cam_dir.exists() else []
                if not frames:
                    continue
                active_cams += 1
                reset_tracker_state(yolo)

                obs_by_tid: dict[int, list[tuple[float, str, np.ndarray]]] = {}
                for f_idx, fp in enumerate(frames):
                    img = cv2.imread(str(fp))
                    if img is None:
                        continue
                    h, w = img.shape[:2]
                    res = yolo.track(
                        source=img,
                        persist=True,
                        tracker=args.tracker,
                        classes=list(CLASS_NAMES.keys()),
                        conf=args.conf,
                        imgsz=args.imgsz,
                        verbose=False,
                        device=args.device,
                    )[0]
                    boxes = res.boxes
                    if boxes is None or boxes.id is None:
                        continue

                    xyxy = boxes.xyxy.cpu().numpy()
                    tids = boxes.id.int().cpu().numpy()
                    clss = boxes.cls.int().cpu().numpy()
                    ts = start_ts + f_idx / fps

                    for (x1, y1, x2, y2), tid, cid in zip(xyxy, tids, clss):
                        ix1, iy1 = max(0, int(x1)), max(0, int(y1))
                        ix2, iy2 = min(w, int(x2)), min(h, int(y2))
                        if ix2 - ix1 < 10 or iy2 - iy1 < 10:
                            continue
                        obs_by_tid.setdefault(int(tid), []).append(
                            (ts, CLASS_NAMES.get(int(cid), "unknown"), img[iy1:iy2, ix1:ix2].copy())
                        )

                flat_crops: list[np.ndarray] = []
                flat_tids: list[int] = []
                tid_meta: dict[int, tuple[str, float, float, int]] = {}
                for tid, obs in sorted(obs_by_tid.items()):
                    idxs = np.linspace(0, len(obs) - 1, min(SAMPLES_PER_TRACK, len(obs)), dtype=int)
                    cls_name = Counter(o[1] for o in obs).most_common(1)[0][0]
                    tid_meta[tid] = (cls_name, obs[0][0], obs[-1][0], len(idxs))
                    for k in idxs:
                        flat_crops.append(cv2.cvtColor(obs[k][2], cv2.COLOR_BGR2RGB))
                        flat_tids.append(tid)

                if not flat_crops:
                    continue
                embs = encode_crops_tta(reid_model, reid_tf, flat_crops, args.device)
                tid_embs: dict[int, list[np.ndarray]] = {}
                for tid, e in zip(flat_tids, embs):
                    tid_embs.setdefault(tid, []).append(e)

                for tid, elist in sorted(tid_embs.items()):
                    mean_emb = np.mean(elist, axis=0)
                    mean_emb = (mean_emb / (np.linalg.norm(mean_emb) + 1e-8)).astype(np.float32)
                    cls_name, t_s, t_e, n_c = tid_meta[tid]
                    ep_tracklets.append({
                        "camera_id": cam_id,
                        "track_id": tid,
                        "class": cls_name,
                        "t_start": t_s,
                        "t_end": t_e,
                        "n_crops": n_c,
                        "emb": mean_emb,
                    })

            save_shard_atomic(cache_dir / f"{ep_id}.npz", cache_dir / f"{ep_id}.json", ep_id, active_cams, ep_tracklets)
            pairs, _, n_multi, max_span = match_episode_vehicles(ep_tracklets, args.sim_thresh)
            dt = time.perf_counter() - t0
            print(
                f"[{idx}/{len(todo)}] {ep_id} | cams={active_cams} trk={len(ep_tracklets)} "
                f"pairs={len(pairs)} matched_veh={n_multi} span={max_span} ({dt:.2f}s)"
            )

    # Assemble final merged NPZ + matches JSONL cleanly from cached shards
    m_ep, m_cam, m_tid, m_cls, m_ts, m_te, m_nc, m_emb = [], [], [], [], [], [], [], []
    all_top1_sims: list[float] = []
    total_pairs = 0
    eps_with_match = 0

    with args.out_matches.open("w", encoding="utf-8") as fout:
        for item in items:
            ep_id = str(item["episode_id"])
            active_cams, ep_tracklets = load_shard_tracklets(cache_dir / f"{ep_id}.npz", cache_dir / f"{ep_id}.json")

            pairs, top1_sims, n_multi, max_span = match_episode_vehicles(ep_tracklets, args.sim_thresh)
            all_top1_sims.extend(top1_sims)
            total_pairs += len(pairs)
            if pairs:
                eps_with_match += 1

            fout.write(json.dumps({
                "episode_id": ep_id,
                "active_cams": active_cams,
                "n_tracklets": len(ep_tracklets),
                "n_vehicle_tracklets": sum(1 for t in ep_tracklets if t["class"] in VEHICLE_CLASSES),
                "sim_thresh": args.sim_thresh,
                "n_cross_cam_pairs": len(pairs),
                "n_matched_vehicles": n_multi,
                "max_cam_span": max_span,
                "mean_pair_sim": round(float(np.mean([p_["cosine_sim"] for p_ in pairs])), 4) if pairs else 0.0,
                "cross_cam_pairs": pairs,
            }) + "\n")

            if ep_tracklets:
                m_ep.append(np.array([ep_id] * len(ep_tracklets)))
                m_cam.append(np.array([t["camera_id"] for t in ep_tracklets]))
                m_tid.append(np.array([t["track_id"] for t in ep_tracklets], dtype=np.int32))
                m_cls.append(np.array([t["class"] for t in ep_tracklets]))
                m_ts.append(np.array([t["t_start"] for t in ep_tracklets], dtype=np.float64))
                m_te.append(np.array([t["t_ends"] for t in ep_tracklets], dtype=np.float64))
                m_nc.append(np.array([t["n_crops"] for t in ep_tracklets], dtype=np.int32))
                m_emb.append(np.vstack([t["emb"] for t in ep_tracklets]).astype(np.float32))

    tmp_final = args.out_npz.with_suffix(".tmp.npz")
    if m_ep:
        np.savez_compressed(
            tmp_final,
            episode_ids=np.concatenate(m_ep),
            cam_ids=np.concatenate(m_cam),
            track_ids=np.concatenate(m_tid),
            classes=np.concatenate(m_cls),
            t_starts=np.concatenate(m_ts),
            t_ends=np.concatenate(m_te),
            n_crops=np.concatenate(m_nc),
            embeddings=np.vstack(m_emb),
        )
        n_total_emb = int(sum(len(x) for x in m_tid))
    else:
        np.savez_compressed(
            tmp_final,
            episode_ids=np.empty((0,), dtype="<U1"),
            cam_ids=np.empty((0,), dtype="<U1"),
            track_ids=np.empty((0,), dtype=np.int32),
            classes=np.empty((0,), dtype="<U1"),
            t_starts=np.empty((0,), dtype=np.float64),
            t_ends=np.empty((0,), dtype=np.float64),
            n_crops=np.empty((0,), dtype=np.int32),
            embeddings=np.empty((0, 2048), dtype=np.float32),
        )
        n_total_emb = 0
    tmp_final.replace(args.out_npz)

    if not args.keep_cache:
        shutil.rmtree(cache_dir, ignore_errors=True)

    if all_top1_sims:
        qs = np.percentile(all_top1_sims, [10, 25, 50, 75, 90, 99])
        print(
            "Top-1 same-class cross-cam cosine sim percentiles "
            f"(p10/p25/p50/p75/p90/p99): {[round(float(v), 3) for v in qs]}"
        )
    print(
        f"[DONE] {n_total_emb} embeddings -> {args.out_npz} "
        f"| eps_with_match={eps_with_match}/{len(items)} | total_pairs={total_pairs} "
        f"| elapsed={time.perf_counter() - t_start_all:.1f}s"
    )


if __name__ == "__main__":
    main()

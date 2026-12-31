import json
from collections import defaultdict
from pathlib import Path
import numpy as np

VEHICLE_CLASSES = {"car", "motorcycle", "bus", "truck"}


def norm_rows(x: np.ndarray) -> np.ndarray:
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-8)


def load_degraded_cams(ev_path: Path) -> set[tuple[str, str]]:
    out = set()
    for ln in ev_path.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        r = json.loads(ln)
        if r.get("sensor_status") == "degraded":
            out.add((str(r["incident_id"]), str(r["camera_id"])))
    return out


def ep_center(emb: np.ndarray, ep_arr: np.ndarray) -> np.ndarray:
    out = emb.copy().astype(np.float32)
    for ep in set(str(x) for x in ep_arr):
        idx = np.where(ep_arr == ep)[0]
        if len(idx) >= 2:
            out[idx] = norm_rows(emb[idx] - emb[idx].mean(axis=0))
    return out


def calibrate_val_thresh(val_npz: Path, val_split: Path, quantile: float = 0.92) -> float:
    raw = json.loads(val_split.read_text(encoding="utf-8"))
    items = raw if isinstance(raw, list) else raw.get("episodes", [])
    deg_map = {str(it["episode_id"]): str(it.get("degradation", "unknown")) for it in items}

    with np.load(val_npz, allow_pickle=False) as d:
        vm = np.isin(d["classes"], list(VEHICLE_CLASSES))
        ep_arr, cam_arr, cls_arr = d["episode_ids"][vm], d["cam_ids"][vm], d["classes"][vm]
        emb_ctr = ep_center(d["embeddings"][vm].astype(np.float32), ep_arr)

    clean_cos = []
    for ep in sorted(set(str(x) for x in ep_arr)):
        if deg_map.get(ep) not in ("clean", "clear_noon"):
            continue
        idx = np.where(ep_arr == ep)[0]
        cams = sorted(set(str(cam_arr[i]) for i in idx))
        for ai in range(len(cams)):
            for bi in range(ai + 1, len(cams)):
                ia = [i for i in idx if str(cam_arr[i]) == cams[ai]]
                ib = [i for i in idx if str(cam_arr[i]) == cams[bi]]
                sm = emb_ctr[ia] @ emb_ctr[ib].T
                for ri, gi in enumerate(ia):
                    for ci, gj in enumerate(ib):
                        if cls_arr[gi] == cls_arr[gj]:
                            clean_cos.append(float(sm[ri, ci]))
    return float(np.quantile(clean_cos, quantile))


def export_split(split: str, thr: float) -> None:
    split_path = Path(f"datasets/splits/{split}.json")
    npz_path = Path(f"results/carla_reid_{split}.npz")
    ev_path = Path(f"results/ft4b_v2_{split}_merged_v2_evidence.jsonl")
    out_path = Path(f"results/carla_cross_cam_{split}_ep_centered.jsonl")

    raw = json.loads(split_path.read_text(encoding="utf-8"))
    items = raw if isinstance(raw, list) else raw.get("episodes", [])
    all_eps = [str(it["episode_id"]) for it in items]
    degraded_cams = load_degraded_cams(ev_path)

    with np.load(npz_path, allow_pickle=False) as d:
        vm = np.isin(d["classes"], list(VEHICLE_CLASSES))
        ep_arr = d["episode_ids"][vm]
        cam_arr = d["cam_ids"][vm]
        tid_arr = d["track_ids"][vm]
        cls_arr = d["classes"][vm]
        emb_ctr = ep_center(d["embeddings"][vm].astype(np.float32), ep_arr)

    by_ep = defaultdict(list)
    for i, ep in enumerate(ep_arr):
        by_ep[str(ep)].append(i)

    tot_pairs, tot_clean_pairs, eps_matched = 0, 0, 0
    with out_path.open("w", encoding="utf-8") as fout:
        for ep_id in all_eps:
            idxs = by_ep.get(ep_id, [])
            by_cam = defaultdict(list)
            for i in idxs:
                by_cam[str(cam_arr[i])].append(i)
            cams = sorted(by_cam.keys())

            pairs = []
            for ai in range(len(cams)):
                for bi in range(ai + 1, len(cams)):
                    ca, cb = cams[ai], cams[bi]
                    ia, ib = by_cam[ca], by_cam[cb]
                    sm = emb_ctr[ia] @ emb_ctr[ib].T
                    cands = [
                        (float(sm[ri, ci]), ia[ri], ib[ci])
                        for ri in range(len(ia))
                        for ci in range(len(ib))
                        if cls_arr[ia[ri]] == cls_arr[ib[ci]] and sm[ri, ci] >= thr
                    ]
                    cands.sort(key=lambda x: x[0], reverse=True)
                    ua, ub = set(), set()
                    for s, gi, gj in cands:
                        if gi in ua or gj in ub:
                            continue
                        ua.add(gi); ub.add(gj)
                        touches_deg = (ep_id, ca) in degraded_cams or (ep_id, cb) in degraded_cams
                        pairs.append({
                            "cam_a": ca,
                            "track_id_a": int(tid_arr[gi]),
                            "cam_b": cb,
                            "track_id_b": int(tid_arr[gj]),
                            "class": str(cls_arr[gi]),
                            "centered_cos": round(s, 4),
                            "touches_degraded": bool(touches_deg),
                        })

            clean_pairs = [p for p in pairs if not p["touches_degraded"]]
            tot_pairs += len(pairs)
            tot_clean_pairs += len(clean_pairs)
            if pairs:
                eps_matched += 1

            fout.write(json.dumps({
                "episode_id": ep_id,
                "active_cams": len(cams),
                "sim_thresh_centered": round(thr, 4),
                "n_pairs": len(pairs),
                "n_pairs_blur_gated": len(clean_pairs),
                "cross_cam_pairs": pairs,
            }) + "\n")

    print(
        f"{split:5s} | eps_matched={eps_matched}/{len(all_eps)} | total_pairs={tot_pairs} "
        f"| blur_gated_pairs={tot_clean_pairs} -> {out_path}"
    )


def main() -> None:
    thr = calibrate_val_thresh(
        Path("results/carla_reid_val.npz"),
        Path("datasets/splits/val.json"),
        quantile=0.92,
    )
    print(f"Calibrated val per-episode-centered threshold (92nd pct clean+clear_noon): {thr:.4f}")
    for split in ["val", "test", "train"]:
        export_split(split, thr)


if __name__ == "__main__":
    main()

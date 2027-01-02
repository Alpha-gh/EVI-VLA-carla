from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from action_policy.action_gate import CostSensitiveActionGate, load_action_policy_config
from eval_phase4_ablation import fuse_evidence, load_split_meta
from finalize_phase5_benchmark import ALPHA, CONFLICT_PENALTY, load_ep_centered, load_ev_by_ep

FIG_DIR = Path("results/figures")
FIG_DIR.mkdir(parents=True, exist_ok=True)
TIER = "REQUEST_EMERGENCY_RESPONSE"
CAMS = ["CAM01", "CAM02", "CAM03", "CAM04"]
STANCE_COLORS = {
    "supports": "#2ca02c",
    "contradicts": "#d62728",
    "not_visible": "#7f7f7f",
}

CASES = [
    ("sudden_braking_no_crash_0005", "Hard Negative — Re-ID Conflict Escalation"),
    ("normal_traffic_0006", "Clear Negative — Branch 1 Consensus Fix"),
    ("side_impact_collision_0004__night", "Night Positive — Ep-Centered Re-ID Corroboration"),
]


def load_mid_frame_rgb(ep_dir: Path, cam_id: str) -> np.ndarray | None:
    cam_dir = ep_dir / cam_id
    if not cam_dir.exists():
        return None
    frames = sorted(cam_dir.glob("*.png"))
    if not frames:
        return None
    bgr = cv2.imread(str(frames[len(frames) // 2]))
    if bgr is None:
        return None
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def main() -> None:
    cfg = load_action_policy_config("configs/action_policy.yaml")
    gate = CostSensitiveActionGate(cfg)
    test_meta = load_split_meta(Path("datasets/splits/test.json"))
    test_ev = load_ev_by_ep(Path("results/ft4b_v2_test_merged_v2_evidence.jsonl"))
    test_m, thr = load_ep_centered(
        Path("results/carla_cross_cam_test_ep_centered.jsonl"),
        blur_gated=True,
    )

    fig, axes = plt.subplots(len(CASES), len(CAMS), figsize=(10.8, 7.2))
    fig.subplots_adjust(left=0.02, right=0.98, top=0.88, bottom=0.03, wspace=0.05, hspace=0.44)

    for r_idx, (ep_id, short_tag) in enumerate(CASES):
        item = test_meta[ep_id]
        ep_dir = Path(item["episode_dir"])
        y = int(item["label"])
        recs = test_ev[ep_id]
        rec_by_cam = {r.camera_id: r for r in recs}

        f0 = fuse_evidence(recs, [], mode="flat", sim_thresh=thr)
        f1 = fuse_evidence(
            recs,
            test_m.get(ep_id, []),
            mode="reid_graph",
            alpha=ALPHA,
            conflict_penalty=CONFLICT_PENALTY,
            sim_thresh=thr,
        )
        d = gate.evaluate(
            p_incident=f1["p"],
            uncertainty=f1["u"],
            proposed_action=TIER,
            k_supports=f1["k_sup"],
            k_contradicts=f1["k_con"],
            k_not_visible=f1["k_nv"],
            sensor_quality=f1["sensor_quality"],
            incident_id=ep_id,
            supporting_cameras=f1["sup_cams"],
            contradicting_cameras=f1["con_cams"],
            not_visible_cameras=f1["nv_cams"],
            contradict_confidence=f1["con_conf"],
        )

        print(
            f"Row {r_idx+1}: {ep_id} (y={y}) | p: {f0['p']:.3f}->{f1['p']:.3f} "
            f"| u: {f0['u']:.3f}->{f1['u']:.3f} | agree={f1['reid_agree_edges']} "
            f"conf={f1['reid_conflict_edges']} | Gate={d.decision}"
        )

        for c_idx, cam_id in enumerate(CAMS):
            ax = axes[r_idx, c_idx]
            img = load_mid_frame_rgb(ep_dir, cam_id)
            rec = rec_by_cam.get(cam_id)

            if img is not None:
                ax.imshow(img)
            else:
                ax.imshow(np.zeros((180, 320, 3), dtype=np.uint8))
                ax.text(
                    0.5, 0.5, "MISSING FEED", transform=ax.transAxes,
                    color="white", ha="center", va="center", fontsize=8, fontweight="bold",
                )

            stance = rec.stance if rec is not None else "not_visible"
            conf = float(rec.confidence) if rec is not None else 0.0
            status = rec.sensor_status if rec is not None else "missing"
            col = STANCE_COLORS.get(stance, "#7f7f7f")

            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_edgecolor(col)
                sp.set_linewidth(2.3)

            badge = f"{cam_id}: {stance} (conf={conf:.2f}, {status})"
            ax.set_title(badge, fontsize=7.6, color=col, pad=3, fontweight="bold")

        pos = axes[r_idx, 0].get_position()
        header = (
            f"{short_tag}  |  {ep_id} (y={y})  |  "
            f"p: {f0['p']:.3f}->{f1['p']:.3f}, u: {f0['u']:.3f}->{f1['u']:.3f}  |  "
            f"Re-ID agree={f1['reid_agree_edges']}, conf={f1['reid_conflict_edges']}  |  "
            f"ActionGate: {d.decision}"
        )
        fig.text(
            0.50, pos.y1 + 0.044, header,
            ha="center", va="bottom", fontsize=8.3, fontweight="bold", color="#1a1a1a",
        )

    fig.savefig(FIG_DIR / "fig5_qualitative_cases.png", dpi=300)
    fig.savefig(FIG_DIR / "fig5_qualitative_cases.pdf")
    plt.close(fig)
    print(f"[DONE] Saved -> {FIG_DIR / 'fig5_qualitative_cases.png'} & .pdf")


if __name__ == "__main__":
    main()

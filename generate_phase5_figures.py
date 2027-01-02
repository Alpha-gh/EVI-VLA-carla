import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from eval_phase4_ablation import VEHICLE_CLASSES, fuse_evidence, load_split_meta
from finalize_phase5_benchmark import (
    ALPHA,
    CONFLICT_PENALTY,
    load_ev_by_ep,
    load_raw_blur_gated,
)

FIG_DIR = Path("results/figures")
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.labelsize": 9,
    "legend.fontsize": 7.5,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "savefig.dpi": 300,
})


def risk_coverage_curve(y_true, p_vals, u_vals, tau=0.80):
    order = np.argsort(np.array(u_vals))
    yt = np.array(y_true)[order]
    yp = (np.array(p_vals)[order] >= tau).astype(int)
    errs = (yt != yp).astype(float)
    cov = np.arange(1, len(errs) + 1) / len(errs)
    risk = np.cumsum(errs) / np.arange(1, len(errs) + 1)
    fn = getattr(np, "trapezoid", None) or np.trapz
    return cov, risk, float(fn(risk, cov))


def reliability_bins(y_true, p_vals, n_bins=10):
    yt, pv = np.array(y_true, float), np.array(p_vals, float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    xs, ys = [], []
    ece = 0.0
    for i in range(n_bins):
        m = (pv >= edges[i]) & (pv < edges[i + 1] if i < n_bins - 1 else pv <= edges[i + 1])
        if m.sum():
            acc, conf = float(yt[m].mean()), float(pv[m].mean())
            xs.append(conf); ys.append(acc)
            ece += (m.sum() / len(yt)) * abs(acc - conf)
    return xs, ys, ece, float(np.mean((pv - yt) ** 2))


def norm_rows(x):
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-8)


def main() -> None:
    test_meta = load_split_meta(Path("datasets/splits/test.json"))
    test_eps = sorted(test_meta)
    y_test = [int(test_meta[e]["label"]) for e in test_eps]

    test_ev_path = Path("results/ft4b_v2_test_merged_v2_evidence.jsonl")
    ft_ev = load_ev_by_ep(test_ev_path)
    b3_ev = load_ev_by_ep(Path("results/b3_evidence.jsonl"))
    v3_m, thr_v3 = load_raw_blur_gated(Path("results/carla_cross_cam_v3_test.jsonl"), test_ev_path)

    with Path("results/b1_carla_test_episodes.csv").open("r", encoding="utf-8-sig") as f:
        b1_rows = {r["episode_id"].strip(): r for r in csv.DictReader(f)}
    p_b1 = [float(b1_rows[e]["y_prob"]) for e in test_eps]
    u_b1 = [float(b1_rows[e]["uncertainty"]) for e in test_eps]

    p_b3, u_b3, p_flat, u_flat, p_v3, u_v3 = [], [], [], [], [], []
    for ep in test_eps:
        fb = fuse_evidence(b3_ev[ep], [], mode="flat")
        p_b3.append(fb["p"]); u_b3.append(fb["u"])
        f0 = fuse_evidence(ft_ev[ep], [], mode="flat")
        p_flat.append(f0["p"]); u_flat.append(f0["u"])
        f3 = fuse_evidence(ft_ev[ep], v3_m.get(ep, []), mode="reid_graph", alpha=ALPHA, conflict_penalty=CONFLICT_PENALTY, sim_thresh=thr_v3)
        p_v3.append(f3["p"]); u_v3.append(f3["u"])

    p5 = json.loads(Path("results/phase5_final_tables.json").read_text(encoding="utf-8"))
    hi_abl = p5["test_h5_ablation"]["REQUEST_EMERGENCY_RESPONSE"]

    # --- Fig 1: Risk-Coverage Curve (B1, B3, ft4b_v2 Flat, ReID v3) ---
    fig, ax = plt.subplots(figsize=(5.6, 3.8))
    cb1, rb1, ab1 = risk_coverage_curve(y_test, p_b1, u_b1, tau=0.50)
    cb3, rb3, ab3 = risk_coverage_curve(y_test, p_b3, u_b3, tau=0.80)
    cf, rf, af = risk_coverage_curve(y_test, p_flat, u_flat, tau=0.80)
    cv3, rv3, av3 = risk_coverage_curve(y_test, p_v3, u_v3, tau=0.80)

    ax.plot(cb1, rb1, linestyle=":", color="#8c564b", linewidth=1.5, label=f"B1 Tracker (AUC-RC={ab1:.3f})")
    ax.plot(cb3, rb3, linestyle="--", color="#7f7f7f", linewidth=1.4, label=f"B3 Zero-Shot (AUC-RC={ab3:.3f})")
    ax.plot(cf, rf, color="#1f77b4", linewidth=1.8, label=f"ft4b_v2 Flat (AUC-RC={af:.3f})")
    ax.plot(cv3, rv3, color="#2ca02c", linewidth=1.8, linestyle="-.", label=f"ft4b_v2 + ReID v3 (AUC-RC={av3:.3f})")

    for key, mk, col, lbl in [
        ("ft4b_v2 Flat (NoAbstain)", "o", "#d62728", "No Abstain"),
        ("ft4b_v2 Flat (GlobalThresh)", "s", "#ff7f0e", "Global Thresh"),
        ("ft4b_v2 Flat (AdaptiveUnc)", "^", "#9467bd", "Adaptive U"),
        ("ft4b_v2 + ReID v3 Blur-Gated (ActionGate)", "*", "#111111", "ActionGate (v3)"),
    ]:
        m = hi_abl[key]
        ax.scatter(
            [m["coverage"]], [m["selective_risk"]],
            marker=mk, s=95 if mk == "*" else 50, color=col, zorder=5,
            label=f"{lbl} ({m['coverage']:.2f}, {m['selective_risk']:.3f})",
        )

    ax.set_xlabel("Coverage (Fraction Accepted)")
    ax.set_ylabel("Selective Risk (Error on Accepted)")
    ax.set_title("Risk-Coverage Curve (CARLA Test, Emergency Tier)")
    ax.set_xlim(0.0, 1.04)
    ax.set_ylim(-0.02, 0.85)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper left", ncol=2, frameon=True, fontsize=6.6)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig1_risk_coverage.png")
    fig.savefig(FIG_DIR / "fig1_risk_coverage.pdf")
    plt.close(fig)

    # --- Fig 2: Reliability Diagram (B1, B3, ft4b_v2 Flat, ReID v3) ---
    fig, ax = plt.subplots(figsize=(4.8, 3.9))
    ax.plot([0, 1], [0, 1], "k--", linewidth=1.0, label="Perfect Calibration")
    for lbl, pv, sty, col in [
        ("B1 Tracker", p_b1, "d:", "#8c564b"),
        ("B3 Zero-Shot", p_b3, "s--", "#7f7f7f"),
        ("ft4b_v2 Flat", p_flat, "o-", "#1f77b4"),
        ("+ ReID v3", p_v3, "^-.", "#2ca02c"),
    ]:
        bx, by, ece, bri = reliability_bins(y_test, pv)
        ax.plot(bx, by, sty, color=col, markersize=4.5, label=f"{lbl} (ECE={ece:.3f}, Brier={bri:.3f})")

    ax.set_xlabel("Predicted Probability (Bin Mean)")
    ax.set_ylabel("Empirical Positive Frequency")
    ax.set_title("Reliability Diagram (CARLA Test, n=85)")
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.02)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper left", frameon=True, fontsize=7.0)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig2_reliability_diagram.png")
    fig.savefig(FIG_DIR / "fig2_reliability_diagram.pdf")
    plt.close(fig)

    # --- Fig 3: 1/2/3/4-Camera View Scaling ---
    cam_abl = p5["test_camera_ablation_high_tier"]
    ks = [1, 2, 3, 4]
    covs = [cam_abl[f"{k}_cam"]["coverage"] for k in ks]
    srsk = [cam_abl[f"{k}_cam"]["selective_risk"] for k in ks]
    briers = [cam_abl[f"{k}_cam"]["brier"] for k in ks]

    fig, ax1 = plt.subplots(figsize=(5.0, 3.4))
    l1, = ax1.plot(ks, covs, "o-", color="#1f77b4", linewidth=2.0, label="Coverage")
    ax1.set_xlabel("Number of Active Cameras (k)")
    ax1.set_ylabel("Coverage", color="#1f77b4")
    ax1.set_xticks(ks)
    ax1.set_ylim(0.0, 1.0)
    ax1.grid(True, alpha=0.3)

    ax2 = ax1.twinx()
    l2, = ax2.plot(ks, briers, "s--", color="#d62728", linewidth=1.8, label="Brier Score")
    l3, = ax2.plot(ks, srsk, "^-.", color="#2ca02c", linewidth=1.8, label="Selective Risk")
    ax2.set_ylabel("Brier Score / Selective Risk", color="#333333")
    ax2.set_ylim(0.0, 0.20)

    ax1.legend([l1, l2, l3], [l1.get_label(), l2.get_label(), l3.get_label()], loc="center right")
    ax1.set_title("Multi-Camera Scaling (ReID v3, Avg over C(4,k) Subsets)")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig3_camera_ablation.png")
    fig.savefig(FIG_DIR / "fig3_camera_ablation.pdf")
    plt.close(fig)

    # --- Fig 4: Closed-Loop Re-ID Hubness (v2 Raw -> v2 EpCtr -> v3 Raw) + Test Degradation ---
    val_meta = load_split_meta(Path("datasets/splits/val.json"))
    degs_reid = ["clean", "clear_noon", "dense_fog", "heavy_rain", "motion_blur", "night"]

    def tail_rates_from_npz(npz_path: Path, center: bool, fixed_thr: float | None):
        with np.load(npz_path, allow_pickle=False) as d:
            vm = np.isin(d["classes"], list(VEHICLE_CLASSES))
            ep_a, cam_a, cls_a = d["episode_ids"][vm], d["cam_ids"][vm], d["classes"][vm]
            emb = d["embeddings"][vm].astype(np.float32)
        if center:
            out = emb.copy()
            for ep in set(str(x) for x in ep_a):
                idx = np.where(ep_a == ep)[0]
                if len(idx) >= 2:
                    out[idx] = norm_rows(emb[idx] - emb[idx].mean(axis=0))
            emb = out
        pool = defaultdict(list)
        for ep in sorted(set(str(x) for x in ep_a)):
            dg = str(val_meta[ep].get("degradation"))
            if dg not in degs_reid:
                continue
            idx = np.where(ep_a == ep)[0]
            cams = sorted(set(str(cam_a[i]) for i in idx))
            for ai in range(len(cams)):
                for bi in range(ai + 1, len(cams)):
                    ia = [i for i in idx if str(cam_a[i]) == cams[ai]]
                    ib = [i for i in idx if str(cam_a[i]) == cams[bi]]
                    sm = emb[ia] @ emb[ib].T
                    for ri, gi in enumerate(ia):
                        for ci, gj in enumerate(ib):
                            if cls_a[gi] == cls_a[gj]:
                                pool[dg].append(float(sm[ri, ci]))
        thr = fixed_thr if fixed_thr is not None else float(np.quantile(pool["clean"] + pool["clear_noon"], 0.92))
        return [float(np.mean([v >= thr for v in pool[dg]])) for dg in degs_reid], thr

    v2_raw_tr, t_v2r = tail_rates_from_npz(Path("results/carla_reid_val.npz"), center=False, fixed_thr=0.70)
    v2_ep_tr, t_v2e = tail_rates_from_npz(Path("results/carla_reid_val.npz"), center=True, fixed_thr=None)
    v3_raw_tr, t_v3r = tail_rates_from_npz(Path("results/carla_reid_v3_val.npz"), center=False, fixed_thr=0.70)

    fig, (axL, axR) = plt.subplots(1, 2, figsize=(9.6, 3.6))
    x = np.arange(len(degs_reid))
    w = 0.26
    axL.bar(x - w, v2_raw_tr, w, label=f"v2 Raw (@{t_v2r:.2f})", color="#d62728")
    axL.bar(x, v2_ep_tr, w, label=f"v2 Ep-Ctr (@{t_v2e:.2f})", color="#1f77b4")
    axL.bar(x + w, v3_raw_tr, w, label=f"v3 Aug Raw (@{t_v3r:.2f})", color="#2ca02c")
    axL.set_xticks(x)
    axL.set_xticklabels([d.replace("_", "\n") for d in degs_reid], fontsize=7)
    axL.set_ylabel("Cross-Cam Pair Rate >= Threshold (Val)")
    axL.set_title("(a) Re-ID Hubness: v2 Diagnosis -> Ep-Ctr -> v3 Aug")
    axL.grid(True, axis="y", alpha=0.3)
    axL.legend(fontsize=7, loc="upper left")

    deg_res = p5["test_degradation_high_tier"]
    degs_all = sorted(deg_res.keys())
    y_pos = np.arange(len(degs_all))
    act_pct = [deg_res[d]["decisions"].get("ACT", 0) / deg_res[d]["n"] for d in degs_all]
    noa_pct = [deg_res[d]["decisions"].get("NO_ACTION", 0) / deg_res[d]["n"] for d in degs_all]
    hr_pct = [deg_res[d]["decisions"].get("HUMAN_REVIEW", 0) / deg_res[d]["n"] for d in degs_all]

    axR.barh(y_pos, act_pct, color="#1f77b4", label="ACT")
    axR.barh(y_pos, noa_pct, left=act_pct, color="#2ca02c", label="NO_ACTION")
    left2 = [a + b for a, b in zip(act_pct, noa_pct)]
    axR.barh(y_pos, hr_pct, left=left2, color="#ff7f0e", label="HUMAN_REVIEW")
    axR.set_yticks(y_pos)
    axR.set_yticklabels([d.replace("_", " ") for d in degs_all], fontsize=7.5)
    axR.invert_yaxis()
    axR.set_xlabel("Fraction of Test Episodes")
    axR.set_xlim(0.0, 1.0)
    axR.set_title("(b) ActionGate Decisions by Degradation (Test, ReID v3)")
    axR.legend(fontsize=7, loc="lower center", bbox_to_anchor=(0.5, -0.26), ncol=3)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig4_reid_centering_degradation.png")
    fig.savefig(FIG_DIR / "fig4_reid_centering_degradation.pdf")
    plt.close(fig)
    print(f"[DONE] Refreshed Fig 1–4 (with B1 + ReID v3) -> {FIG_DIR.resolve()}")


if __name__ == "__main__":
    main()

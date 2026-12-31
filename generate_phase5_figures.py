import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from evidence.schema import load_evidence_jsonl
from eval_phase4_ablation import (
    VEHICLE_CLASSES,
    fuse_evidence,
    load_split_meta,
)

FIG_DIR = Path("results/figures")
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.labelsize": 9,
    "legend.fontsize": 8,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "savefig.dpi": 300,
})


def load_ev_by_ep(path: Path) -> dict[str, list]:
    by_ep = defaultdict(list)
    for r in load_evidence_jsonl(path):
        by_ep[str(r.incident_id)].append(r)
    return by_ep


def load_centered_matches(path: Path) -> dict[str, list[dict]]:
    out = {}
    for ln in path.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        row = json.loads(ln)
        out[str(row["episode_id"])] = [
            {
                "cam_a": p["cam_a"],
                "cam_b": p["cam_b"],
                "cosine_sim": float(p["centered_cos"]),
                "touches_degraded": bool(p["touches_degraded"]),
            }
            for p in row.get("cross_cam_pairs", [])
        ]
    return out


def risk_coverage_curve(y_true, p_vals, u_vals, tau=0.5):
    order = np.argsort(np.array(u_vals))
    yt = np.array(y_true)[order]
    yp = (np.array(p_vals)[order] >= tau).astype(int)
    errs = (yt != yp).astype(float)
    cov = np.arange(1, len(errs) + 1) / len(errs)
    risk = np.cumsum(errs) / np.arange(1, len(errs) + 1)
    fn = getattr(np, "trapezoid", None) or np.trapz
    auc = float(fn(risk, cov))
    return cov, risk, auc


def reliability_bins(y_true, p_vals, n_bins=10):
    yt = np.array(y_true, dtype=float)
    pv = np.array(p_vals, dtype=float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    xs, ys, cnts = [], [], []
    ece = 0.0
    for i in range(n_bins):
        if i < n_bins - 1:
            m = (pv >= edges[i]) & (pv < edges[i + 1])
        else:
            m = (pv >= edges[i]) & (pv <= edges[i + 1])
        if m.sum() == 0:
            continue
        acc = float(yt[m].mean())
        conf = float(pv[m].mean())
        xs.append(conf); ys.append(acc); cnts.append(int(m.sum()))
        ece += (m.sum() / len(yt)) * abs(acc - conf)
    brier = float(np.mean((pv - yt) ** 2))
    return xs, ys, cnts, ece, brier


def norm_rows(x):
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-8)


def main() -> None:
    test_meta = load_split_meta(Path("datasets/splits/test.json"))
    test_eps = sorted(test_meta.keys())
    y_test = [int(test_meta[e]["label"]) for e in test_eps]

    ft_ev = load_ev_by_ep(Path("results/ft4b_v2_test_merged_v2_evidence.jsonl"))
    ctr_matches = load_centered_matches(Path("results/carla_cross_cam_test_ep_centered.jsonl"))
    thr_line = json.loads(
        Path("results/carla_cross_cam_test_ep_centered.jsonl").read_text(encoding="utf-8").splitlines()[0]
    )
    ctr_thr = float(thr_line["sim_thresh_centered"])

    # Flat & Ep-Centered blur-gated fusion on test
    p_flat, u_flat = [], []
    p_reid, u_reid = [], []
    for ep in test_eps:
        f0 = fuse_evidence(ft_ev[ep], [], mode="flat")
        p_flat.append(f0["p"]); u_flat.append(f0["u"])
        clean_prs = [pr for pr in ctr_matches.get(ep, []) if not pr["touches_degraded"]]
        f1 = fuse_evidence(ft_ev[ep], clean_prs, mode="reid_graph", alpha=0.5, conflict_penalty=0.25, sim_thresh=ctr_thr)
        p_reid.append(f1["p"]); u_reid.append(f1["u"])

    has_b3 = Path("results/b3_evidence.jsonl").exists()
    p_b3, u_b3 = [], []
    if has_b3:
        b3_ev = load_ev_by_ep(Path("results/b3_evidence.jsonl"))
        if all(ep in b3_ev for ep in test_eps):
            for ep in test_eps:
                fb = fuse_evidence(b3_ev[ep], [], mode="flat")
                p_b3.append(fb["p"]); u_b3.append(fb["u"])
        else:
            has_b3 = False

    phase4 = json.loads(Path("results/phase5_final_tables.json").read_text(encoding="utf-8"))

    # --- Fig 1: Risk-Coverage Curves + Gate Operating Points ---
    fig, ax = plt.subplots(figsize=(5.4, 3.6))
    if has_b3:
        c, r, a = risk_coverage_curve(y_test, p_b3, u_b3, tau=0.8)
        ax.plot(c, r, linestyle="--", color="#999999", linewidth=1.4, label=f"B3 Zero-Shot (AUC-RC={a:.3f})")
    c0, r0, a0 = risk_coverage_curve(y_test, p_flat, u_flat, tau=0.8)
    ax.plot(c0, r0, color="#1f77b4", linewidth=1.8, label=f"ft4b_v2 Flat (AUC-RC={a0:.3f})")
    c1, r1, a1 = risk_coverage_curve(y_test, p_reid, u_reid, tau=0.8)
    ax.plot(c1, r1, color="#2ca02c", linewidth=1.8, linestyle="-.", label=f"ft4b_v2 + Ep-Centered Re-ID (AUC-RC={a1:.3f})")

    hi_abl = phase4["test_h5_ablation"]["REQUEST_EMERGENCY_RESPONSE"]
    op_styles = [
        ("ft4b_v2 Flat (NoAbstain)", "o", "#d62728", "No Abstention"),
        ("ft4b_v2 Flat (GlobalThresh)", "s", "#ff7f0e", "Global Thresh"),
        ("ft4b_v2 Flat (AdaptiveUnc)", "^", "#9467bd", "Adaptive U"),
        ("ft4b_v2 + EpCtr-ReID (ActionGate)", "*", "#111111", "ActionGate (Patched)"),
    ]
    for key, mk, col, lbl in op_styles:
        if key in hi_abl:
            m = hi_abl[key]
            ax.scatter(
                [m["coverage"]], [m["selective_risk"]],
                marker=mk, s=90 if mk == "*" else 55, color=col, zorder=5,
                label=f"{lbl} ({m['coverage']:.2f}, {m['selective_risk']:.3f})",
            )

    ax.set_xlabel("Coverage (Fraction Accepted)")
    ax.set_ylabel("Selective Risk (Error on Accepted)")
    ax.set_title("Risk-Coverage Curve (CARLA Test, Emergency Tier)")
    ax.set_xlim(0.0, 1.04)
    ax.set_ylim(-0.01, max(0.30, float(np.max(r0)) + 0.05))
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper left", frameon=True)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig1_risk_coverage.png")
    fig.savefig(FIG_DIR / "fig1_risk_coverage.pdf")
    plt.close(fig)

    # --- Fig 2: Reliability Diagram ---
    fig, ax = plt.subplots(figsize=(4.6, 3.8))
    ax.plot([0, 1], [0, 1], "k--", linewidth=1.0, label="Perfect Calibration")
    if has_b3:
        bx, by, _, ece_b, bri_b = reliability_bins(y_test, p_b3)
        ax.plot(bx, by, "s--", color="#999999", markersize=4, label=f"B3 (ECE={ece_b:.3f}, Brier={bri_b:.3f})")
    fx, fy, _, ece_f, bri_f = reliability_bins(y_test, p_flat)
    ax.plot(fx, fy, "o-", color="#1f77b4", markersize=5, label=f"ft4b_v2 Flat (ECE={ece_f:.3f}, Brier={bri_f:.3f})")
    rx, ry, _, ece_r, bri_r = reliability_bins(y_test, p_reid)
    ax.plot(rx, ry, "^-.", color="#2ca02c", markersize=5, label=f"+ Ep-Ctr Re-ID (ECE={ece_r:.3f}, Brier={bri_r:.3f})")

    ax.set_xlabel("Predicted Probability (Bin Mean)")
    ax.set_ylabel("Empirical Positive Frequency")
    ax.set_title("Reliability Diagram (CARLA Test, n=85)")
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.02)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper left", frameon=True)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig2_reliability_diagram.png")
    fig.savefig(FIG_DIR / "fig2_reliability_diagram.pdf")
    plt.close(fig)

    # --- Fig 3: 1/2/3/4-Camera View Scaling ---
    cam_abl = phase4["test_camera_ablation_high_tier"]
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
    ax1.set_title("Multi-Camera Scaling (Avg over C(4,k) Subsets)")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig3_camera_ablation.png")
    fig.savefig(FIG_DIR / "fig3_camera_ablation.pdf")
    plt.close(fig)

    # --- Fig 4: Re-ID Anisotropy Fix (val) + Degradation Breakdown (test) ---
    val_meta = load_split_meta(Path("datasets/splits/val.json"))
    train_meta = load_split_meta(Path("datasets/splits/train.json"))
    degs_reid = ["clean", "clear_noon", "dense_fog", "heavy_rain", "motion_blur", "night"]

    with np.load("results/carla_reid_train.npz", allow_pickle=False) as dt:
        vm_tr = np.isin(dt["classes"], list(VEHICLE_CLASSES))
        mu_tr = dt["embeddings"][vm_tr].astype(np.float32).mean(axis=0)

    with np.load("results/carla_reid_val.npz", allow_pickle=False) as dv:
        vm = np.isin(dv["classes"], list(VEHICLE_CLASSES))
        ep_a, cam_a, cls_a = dv["episode_ids"][vm], dv["cam_ids"][vm], dv["classes"][vm]
        emb_raw = dv["embeddings"][vm].astype(np.float32)

    emb_glob = norm_rows(emb_raw - mu_tr)
    emb_ep = emb_raw.copy()
    for ep in set(str(x) for x in ep_a):
        idx = np.where(ep_a == ep)[0]
        if len(idx) >= 2:
            emb_ep[idx] = norm_rows(emb_raw[idx] - emb_raw[idx].mean(axis=0))

    def tail_rates(emb, fixed_thr=None):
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

    raw_tr, t_raw = tail_rates(emb_raw, fixed_thr=0.70)
    glob_tr, t_glob = tail_rates(emb_glob)
    ep_tr, t_ep = tail_rates(emb_ep)

    fig, (axL, axR) = plt.subplots(1, 2, figsize=(9.4, 3.6))
    x = np.arange(len(degs_reid))
    w = 0.26
    axL.bar(x - w, raw_tr, w, label=f"Raw (thr={t_raw:.2f})", color="#7f7f7f")
    axL.bar(x, glob_tr, w, label=f"Global Train-Ctr (thr={t_glob:.2f})", color="#d62728")
    axL.bar(x + w, ep_tr, w, label=f"Per-Ep Ctr (thr={t_ep:.2f})", color="#2ca02c")
    axL.set_xticks(x)
    axL.set_xticklabels([d.replace("_", "\n") for d in degs_reid], fontsize=7)
    axL.set_ylabel("Pair Rate >= Threshold (Val)")
    axL.set_title("(a) Re-ID Hubness: Centering Comparison")
    axL.grid(True, axis="y", alpha=0.3)
    axL.legend(fontsize=7, loc="upper left")

    deg_res = phase4["test_degradation_high_tier"]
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
    axR.set_title("(b) ActionGate Decisions by Degradation (Test)")
    axR.legend(fontsize=7, loc="lower center", bbox_to_anchor=(0.5, -0.26), ncol=3)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig4_reid_centering_degradation.png")
    fig.savefig(FIG_DIR / "fig4_reid_centering_degradation.pdf")
    plt.close(fig)

    print(f"[DONE] Saved 4 figures (PNG+PDF) -> {FIG_DIR.resolve()} | B3 overlay={has_b3}")
    print(f"       Reliability (test): Flat ECE={ece_f:.4f}, Brier={bri_f:.4f} | +Ep-Ctr Re-ID ECE={ece_r:.4f}, Brier={bri_r:.4f}")
    print(f"       AUC-RC (tau=0.80):  Flat={a0:.4f} | +Ep-Ctr Re-ID={a1:.4f}")


if __name__ == "__main__":
    main()

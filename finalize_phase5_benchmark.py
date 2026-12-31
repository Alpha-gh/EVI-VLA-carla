import json
import math
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np

from action_policy.action_gate import (
    CostSensitiveActionGate,
    GlobalThresholdGate,
    NoAbstentionGate,
    load_action_policy_config,
)
from evidence.schema import load_evidence_jsonl
from eval_phase4_ablation import AdaptiveUncertaintyGate, fuse_evidence, load_split_meta

ALPHA = 0.5
CONFLICT_PENALTY = 0.25


def trapz_compat(y, x) -> float:
    fn = getattr(np, "trapezoid", None) or np.trapz
    return float(fn(y, x))


def load_ev_by_ep(path: Path) -> dict[str, list]:
    by_ep = defaultdict(list)
    for r in load_evidence_jsonl(path):
        by_ep[str(r.incident_id)].append(r)
    return by_ep


def load_ep_centered(path: Path, blur_gated: bool = True) -> tuple[dict[str, list[dict]], float]:
    out = {}
    thr = 0.0
    for ln in path.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        row = json.loads(ln)
        thr = float(row["sim_thresh_centered"])
        out[str(row["episode_id"])] = [
            {
                "cam_a": pr["cam_a"],
                "cam_b": pr["cam_b"],
                "cosine_sim": float(pr["centered_cos"]),
            }
            for pr in row.get("cross_cam_pairs", [])
            if (not blur_gated or not pr["touches_degraded"])
        ]
    return out, thr


def compute_ece(y_true: np.ndarray, p_vals: np.ndarray, n_bins: int = 10) -> float:
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        m = (p_vals >= edges[i]) & (p_vals < edges[i + 1] if i < n_bins - 1 else p_vals <= edges[i + 1])
        if m.sum():
            ece += (m.sum() / len(y_true)) * abs(float(y_true[m].mean()) - float(p_vals[m].mean()))
    return float(ece)


def compute_auc_rc_arr(y_true: np.ndarray, p_vals: np.ndarray, u_vals: np.ndarray, tau: float) -> float:
    order = np.argsort(u_vals)
    errs = ((p_vals[order] >= tau).astype(int) != y_true[order].astype(int)).astype(float)
    cov = np.arange(1, len(errs) + 1) / len(errs)
    risk = np.cumsum(errs) / np.arange(1, len(errs) + 1)
    return trapz_compat(risk, cov)


def apply_temp(p_vals: np.ndarray, temp: float, eps: float = 1e-4) -> np.ndarray:
    pc = np.clip(p_vals, eps, 1.0 - eps)
    logits = np.log(pc / (1.0 - pc))
    return 1.0 / (1.0 + np.exp(-logits / temp))


def fit_temperature_nll(y_val: np.ndarray, p_val: np.ndarray) -> float:
    eps = 1e-4
    pc = np.clip(p_val, eps, 1.0 - eps)
    logits = np.log(pc / (1.0 - pc))
    best_t, best_nll = 1.0, float("inf")
    for t in np.geomspace(0.25, 10.0, 200):
        q = np.clip(1.0 / (1.0 + np.exp(-logits / t)), 1e-7, 1.0 - 1e-7)
        nll = float(-np.mean(y_val * np.log(q) + (1.0 - y_val) * np.log(1.0 - q)))
        if nll < best_nll:
            best_nll, best_t = nll, float(t)
    return best_t


def fused_arrays(ep_ids, meta, ev_map, m_map, thr, mode, subset_cams=None):
    ys, ps, us = [], [], []
    cam_set = set(subset_cams) if subset_cams is not None else None
    for ep in ep_ids:
        recs = ev_map.get(ep, [])
        if cam_set is not None:
            recs = [r for r in recs if r.camera_id in cam_set]
        if not recs:
            continue
        f = fuse_evidence(
            recs,
            m_map.get(ep, []),
            mode=mode,
            alpha=ALPHA,
            conflict_penalty=CONFLICT_PENALTY,
            sim_thresh=thr,
        )
        ys.append(int(meta[ep]["label"]))
        ps.append(f["p"])
        us.append(f["u"])
    return np.array(ys, float), np.array(ps, float), np.array(us, float)


def paired_bootstrap_delta(y, p_a, u_a, p_b, u_b, tau=0.80, n_boot=2000, seed=42) -> dict:
    """Bootstrap (B - A) deltas: negative delta means B improves (lower error)."""
    rng = np.random.default_rng(seed)
    n = len(y)
    d_ece, d_bri, d_auc = [], [], []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yi = y[idx]
        d_ece.append(compute_ece(yi, p_b[idx]) - compute_ece(yi, p_a[idx]))
        d_bri.append(float(np.mean((p_b[idx] - yi) ** 2) - np.mean((p_a[idx] - yi) ** 2)))
        d_auc.append(compute_auc_rc_arr(yi, p_b[idx], u_b[idx], tau) - compute_auc_rc_arr(yi, p_a[idx], u_a[idx], tau))

    def pack(arr):
        a = np.array(arr)
        lo, hi = np.percentile(a, [2.5, 97.5])
        return {
            "mean": round(float(a.mean()), 4),
            "ci95": [round(float(lo), 4), round(float(hi), 4)],
            "p_improved": round(float(np.mean(a < 0.0)), 4),
        }

    return {"delta_ece": pack(d_ece), "delta_brier": pack(d_bri), "delta_auc_rc": pack(d_auc)}


def eval_gate_row(ep_ids, meta, ev_map, m_map, thr, cfg, gate_kind, fmode, tier_name, subset_cams=None):
    no_abs = NoAbstentionGate(threshold=0.5)
    glob = GlobalThresholdGate(tau_global=cfg.global_threshold)
    adap = AdaptiveUncertaintyGate(tau_global=cfg.global_threshold, u_abstain=cfg.u_abstain)
    cost_g = CostSensitiveActionGate(cfg)
    tier_spec = cfg.actions[tier_name]
    cam_set = set(subset_cams) if subset_cams is not None else None

    n_tot = n_acc = n_unsafe = n_fp = n_fn = 0
    total_cost = 0.0
    counts = defaultdict(int)
    ys, ps, us = [], [], []

    for ep_id in ep_ids:
        recs = ev_map.get(ep_id, [])
        if cam_set is not None:
            recs = [r for r in recs if r.camera_id in cam_set]
        if not recs:
            continue
        y = int(meta[ep_id]["label"])
        f = fuse_evidence(
            recs,
            m_map.get(ep_id, []),
            mode=fmode,
            alpha=ALPHA,
            conflict_penalty=CONFLICT_PENALTY,
            sim_thresh=thr,
        )
        if gate_kind == "no_abstain":
            d = no_abs.evaluate(p_incident=f["p"], uncertainty=f["u"], proposed_action=tier_name)
        elif gate_kind == "global_thresh":
            d = glob.evaluate(p_incident=f["p"], uncertainty=f["u"], proposed_action=tier_name)
        elif gate_kind == "adaptive_u":
            d = adap.evaluate(p_incident=f["p"], uncertainty=f["u"], proposed_action=tier_name)
        else:
            d = cost_g.evaluate(
                p_incident=f["p"], uncertainty=f["u"], proposed_action=tier_name,
                k_supports=f["k_sup"], k_contradicts=f["k_con"], k_not_visible=f["k_nv"],
                sensor_quality=f["sensor_quality"], incident_id=ep_id,
                supporting_cameras=f["sup_cams"], contradicting_cameras=f["con_cams"],
                not_visible_cameras=f["nv_cams"], contradict_confidence=f["con_conf"],
            )

        n_tot += 1
        counts[d.decision] += 1
        ys.append(y); ps.append(f["p"]); us.append(f["u"])
        if d.accepted:
            n_acc += 1
            if d.decision == "ACT" and y == 0:
                n_unsafe += 1; n_fp += 1; total_cost += tier_spec.c_fp
            elif d.decision == "NO_ACTION" and y == 1:
                n_unsafe += 1; n_fn += 1; total_cost += tier_spec.c_fn

    ya, pa, ua = np.array(ys, float), np.array(ps, float), np.array(us, float)
    preds = (pa >= tier_spec.bayes_threshold).astype(int)
    yi = ya.astype(int)
    tp = int(np.sum((preds == 1) & (yi == 1)))
    tn = int(np.sum((preds == 0) & (yi == 0)))
    fp_all = int(np.sum((preds == 1) & (yi == 0)))
    fn_all = int(np.sum((preds == 0) & (yi == 1)))
    f1_pos = (2 * tp) / max(1, 2 * tp + fp_all + fn_all)
    f1_neg = (2 * tn) / max(1, 2 * tn + fp_all + fn_all)

    return {
        "n": n_tot,
        "coverage": round(n_acc / max(1, n_tot), 4),
        "selective_risk": round(n_unsafe / max(1, n_acc), 4),
        "uar": round(n_unsafe / max(1, n_tot), 4),
        "auc_rc": round(compute_auc_rc_arr(ya, pa, ua, tier_spec.bayes_threshold), 4),
        "ece": round(compute_ece(ya, pa), 4),
        "brier": round(float(np.mean((pa - ya) ** 2)), 4),
        "macro_f1": round(0.5 * (f1_pos + f1_neg), 4),
        "fp_accepted": n_fp,
        "fn_accepted": n_fn,
        "avg_accepted_cost": round(total_cost / max(1, n_tot), 3),
        "decisions": dict(counts),
    }


def main() -> None:
    cfg = load_action_policy_config("configs/action_policy.yaml")
    hi_tier = "REQUEST_EMERGENCY_RESPONSE"
    tau_hi = cfg.actions[hi_tier].bayes_threshold

    val_meta = load_split_meta(Path("datasets/splits/val.json"))
    test_meta = load_split_meta(Path("datasets/splits/test.json"))
    val_eps, test_eps = sorted(val_meta), sorted(test_meta)

    val_ev = load_ev_by_ep(Path("results/ft4b_v2_val_merged_v2_evidence.jsonl"))
    test_ev = load_ev_by_ep(Path("results/ft4b_v2_test_merged_v2_evidence.jsonl"))
    b3_ev = load_ev_by_ep(Path("results/b3_evidence.jsonl"))

    val_m, thr = load_ep_centered(Path("results/carla_cross_cam_val_ep_centered.jsonl"), blur_gated=True)
    test_m, _ = load_ep_centered(Path("results/carla_cross_cam_test_ep_centered.jsonl"), blur_gated=True)

    # 1. Main Test Table (Emergency Tier)
    rows = [
        ("B3 Zero-Shot (NoAbstain)", b3_ev, {}, "no_abstain", "flat"),
        ("B3 Zero-Shot (ActionGate)", b3_ev, {}, "cost_sensitive", "flat"),
        ("ft4b_v2 Flat (NoAbstain)", test_ev, {}, "no_abstain", "flat"),
        ("ft4b_v2 Flat (GlobalThresh)", test_ev, {}, "global_thresh", "flat"),
        ("ft4b_v2 Flat (AdaptiveUnc)", test_ev, {}, "adaptive_u", "flat"),
        ("ft4b_v2 Flat (ActionGate)", test_ev, {}, "cost_sensitive", "flat"),
        ("ft4b_v2 + EpCtr-ReID (ActionGate)", test_ev, test_m, "cost_sensitive", "reid_graph"),
    ]
    print(f"=== FINAL TEST BENCHMARK | {hi_tier} (tau={tau_hi:.2f}, alpha={ALPHA}, cp={CONFLICT_PENALTY}, thr={thr:.4f}) ===")
    print(f"{'Method':34s} | {'Cov':>5s} | {'SelRk':>5s} | {'UAR':>5s} | {'AUCRC':>5s} | {'ECE':>5s} | {'Brier':>5s} | {'F1':>5s} | {'Cost':>5s}")
    print("-" * 100)
    h5_out = {}
    for lbl, ev, mm, gk, fm in rows:
        m = eval_gate_row(test_eps, test_meta, ev, mm, thr, cfg, gk, fm, hi_tier)
        h5_out[lbl] = m
        print(
            f"{lbl:34s} | {m['coverage']:5.3f} | {m['selective_risk']:5.3f} | {m['uar']:5.3f} "
            f"| {m['auc_rc']:5.3f} | {m['ece']:5.3f} | {m['brier']:5.3f} | {m['macro_f1']:5.3f} | {m['avg_accepted_cost']:5.2f}"
        )

    # 2. Paired Bootstrap CIs (2000 resamples on test, n=85)
    yv, pv_r, uv_r = fused_arrays(val_eps, val_meta, val_ev, val_m, thr, "reid_graph")
    yt, pt_f, ut_f = fused_arrays(test_eps, test_meta, test_ev, {}, thr, "flat")
    _,  pt_r, ut_r = fused_arrays(test_eps, test_meta, test_ev, test_m, thr, "reid_graph")
    _,  pt_b, ut_b = fused_arrays(test_eps, test_meta, b3_ev, {}, thr, "flat")

    boot_reid_vs_flat = paired_bootstrap_delta(yt, pt_f, ut_f, pt_r, ut_r, tau=tau_hi)
    boot_reid_vs_b3 = paired_bootstrap_delta(yt, pt_b, ut_b, pt_r, ut_r, tau=tau_hi)
    print("\n=== PAIRED BOOTSTRAP 95% CI (B - A; negative = B better, n_boot=2000) ===")
    print("EpCtr-ReID vs ft4b_v2 Flat :", boot_reid_vs_flat)
    print("EpCtr-ReID vs B3 Zero-Shot :", boot_reid_vs_b3)

    # 3. Temperature Scaling Check (fit strictly on VAL NLL)
    temp = fit_temperature_nll(yv, pv_r)
    pv_cal = apply_temp(pv_r, temp)
    pt_cal = apply_temp(pt_r, temp)
    temp_check = {
        "temp_fit_on_val": round(temp, 4),
        "val_raw": {"ece": round(compute_ece(yv, pv_r), 4), "brier": round(float(np.mean((pv_r - yv) ** 2)), 4)},
        "val_temp_scaled": {"ece": round(compute_ece(yv, pv_cal), 4), "brier": round(float(np.mean((pv_cal - yv) ** 2)), 4)},
        "test_raw": {"ece": round(compute_ece(yt, pt_r), 4), "brier": round(float(np.mean((pt_r - yt) ** 2)), 4)},
        "test_temp_scaled": {"ece": round(compute_ece(yt, pt_cal), 4), "brier": round(float(np.mean((pt_cal - yt) ** 2)), 4)},
    }
    print("\n=== TEMPERATURE SCALING SANITY CHECK (fit on VAL, eval on TEST) ===")
    print(f"T={temp_check['temp_fit_on_val']:.3f} | VAL ECE {temp_check['val_raw']['ece']:.4f}->{temp_check['val_temp_scaled']['ece']:.4f} "
          f"| TEST ECE {temp_check['test_raw']['ece']:.4f}->{temp_check['test_temp_scaled']['ece']:.4f} "
          f"| TEST Brier {temp_check['test_raw']['brier']:.4f}->{temp_check['test_temp_scaled']['brier']:.4f}")

    # 4. Synced 1/2/3/4-Camera Scaling (EpCtr-ReID blur-gated, alpha=0.5, cp=0.25)
    all_cams = ["CAM01", "CAM02", "CAM03", "CAM04"]
    cam_abl = {}
    print(f"\n=== SYNCED 1/2/3/4-CAMERA SCALING (EpCtr-ReID, alpha={ALPHA}, cp={CONFLICT_PENALTY}) ===")
    for k in [1, 2, 3, 4]:
        sub = [
            eval_gate_row(test_eps, test_meta, test_ev, test_m, thr, cfg, "cost_sensitive", "reid_graph", hi_tier, subset_cams=comb)
            for comb in combinations(all_cams, k)
        ]
        agg = {
            key: round(float(np.mean([s[key] for s in sub])), 4)
            for key in ("coverage", "selective_risk", "uar", "auc_rc", "ece", "brier")
        }
        cam_abl[f"{k}_cam"] = agg
        print(f"  k={k} | cov={agg['coverage']:.3f} | sel_rsk={agg['selective_risk']:.3f} | uar={agg['uar']:.3f} | auc_rc={agg['auc_rc']:.3f} | ece={agg['ece']:.3f} | brier={agg['brier']:.3f}")

    # 5. Synced Degradation Breakdown (EpCtr-ReID blur-gated, alpha=0.5, cp=0.25)
    deg_groups = defaultdict(list)
    for ep_id in test_eps:
        deg_groups[str(test_meta[ep_id].get("degradation", "unknown"))].append(ep_id)
    deg_res = {}
    print(f"\n=== SYNCED DEGRADATION BREAKDOWN (EpCtr-ReID, alpha={ALPHA}, cp={CONFLICT_PENALTY}) ===")
    for deg in sorted(deg_groups):
        m = eval_gate_row(deg_groups[deg], test_meta, test_ev, test_m, thr, cfg, "cost_sensitive", "reid_graph", hi_tier)
        deg_res[deg] = m
        print(f"  {deg:24s} (n={m['n']:2d}) | cov={m['coverage']:.3f} | sel_rsk={m['selective_risk']:.3f} | uar={m['uar']:.3f} | ece={m['ece']:.3f} | brier={m['brier']:.3f} | {m['decisions']}")

    out_path = Path("results/phase5_final_tables.json")
    out_path.write_text(json.dumps({
        "config": {"alpha": ALPHA, "conflict_penalty": CONFLICT_PENALTY, "sim_thresh_centered": round(thr, 4), "tier": hi_tier},
        "test_h5_ablation": {hi_tier: h5_out},
        "bootstrap_ci95_test": {
            "ep_ctr_reid_vs_flat": boot_reid_vs_flat,
            "ep_ctr_reid_vs_b3": boot_reid_vs_b3,
        },
        "temperature_scaling_check": temp_check,
        "test_camera_ablation_high_tier": cam_abl,
        "test_degradation_high_tier": deg_res,
    }, indent=2), encoding="utf-8")
    print(f"\n[DONE] Saved unified Phase 5 benchmark -> {out_path}")


if __name__ == "__main__":
    main()

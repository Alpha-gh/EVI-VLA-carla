import csv
import json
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
from export_centered_reid import load_degraded_cams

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
            {"cam_a": pr["cam_a"], "cam_b": pr["cam_b"], "cosine_sim": float(pr["centered_cos"])}
            for pr in row.get("cross_cam_pairs", [])
            if (not blur_gated or not pr["touches_degraded"])
        ]
    return out, thr


def load_raw_blur_gated(match_path: Path, ev_path: Path) -> tuple[dict[str, list[dict]], float]:
    deg_cams = load_degraded_cams(ev_path)
    out = {}
    thr = 0.70
    for ln in match_path.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        row = json.loads(ln)
        ep = str(row["episode_id"])
        thr = float(row.get("sim_thresh", 0.70))
        out[ep] = [
            pr for pr in row.get("cross_cam_pairs", [])
            if (ep, pr["cam_a"]) not in deg_cams and (ep, pr["cam_b"]) not in deg_cams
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


def eval_b1_csv(csv_path: Path, test_meta: dict, c_fp: float, c_fn: float) -> tuple[dict, np.ndarray, np.ndarray, np.ndarray]:
    with csv_path.open("r", encoding="utf-8-sig") as f:
        rows = {r["episode_id"].strip(): r for r in csv.DictReader(f)}
    eps = sorted(test_meta.keys())
    ys, ps, preds, us = [], [], [], []
    for ep in eps:
        r = rows[ep]
        ys.append(int(test_meta[ep]["label"]))
        ps.append(float(r["y_prob"]))
        preds.append(int(float(r["y_pred"])))
        us.append(float(r["uncertainty"]))
    ya = np.array(ys, float)
    yi = ya.astype(int)
    pa = np.array(ps, float)
    pra = np.array(preds, int)
    ua = np.array(us, float)

    tp = int(np.sum((pra == 1) & (yi == 1)))
    tn = int(np.sum((pra == 0) & (yi == 0)))
    fp = int(np.sum((pra == 1) & (yi == 0)))
    fn = int(np.sum((pra == 0) & (yi == 1)))
    f1_pos = (2 * tp) / max(1, 2 * tp + fp + fn)
    f1_neg = (2 * tn) / max(1, 2 * tn + fp + fn)
    n = len(yi)
    metrics = {
        "n": n,
        "coverage": 1.0,
        "selective_risk": round((fp + fn) / n, 4),
        "uar": round((fp + fn) / n, 4),
        "auc_rc": round(compute_auc_rc_arr(ya, pa, ua, tau=0.50), 4),
        "ece": round(compute_ece(ya, pa), 4),
        "brier": round(float(np.mean((pa - ya) ** 2)), 4),
        "macro_f1": round(0.5 * (f1_pos + f1_neg), 4),
        "fp_accepted": fp,
        "fn_accepted": fn,
        "avg_accepted_cost": round((c_fp * fp + c_fn * fn) / n, 3),
        "decisions": {"ACT": int(np.sum(pra == 1)), "NO_ACTION": int(np.sum(pra == 0))},
    }
    return metrics, ya, pa, ua


def fused_arrays(ep_ids, meta, ev_map, m_map, thr, mode):
    ys, ps, us = [], [], []
    for ep in ep_ids:
        f = fuse_evidence(
            ev_map[ep], m_map.get(ep, []), mode=mode,
            alpha=ALPHA, conflict_penalty=CONFLICT_PENALTY, sim_thresh=thr,
        )
        ys.append(int(meta[ep]["label"])); ps.append(f["p"]); us.append(f["u"])
    return np.array(ys, float), np.array(ps, float), np.array(us, float)


def paired_bootstrap_delta(y, p_a, u_a, tau_a, p_b, u_b, tau_b, n_boot=2000, seed=42) -> dict:
    rng = np.random.default_rng(seed)
    n = len(y)
    d_ece, d_bri, d_auc = [], [], []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yi = y[idx]
        d_ece.append(compute_ece(yi, p_b[idx]) - compute_ece(yi, p_a[idx]))
        d_bri.append(float(np.mean((p_b[idx] - yi) ** 2) - np.mean((p_a[idx] - yi) ** 2)))
        d_auc.append(compute_auc_rc_arr(yi, p_b[idx], u_b[idx], tau_b) - compute_auc_rc_arr(yi, p_a[idx], u_a[idx], tau_a))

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
            recs, m_map.get(ep_id, []), mode=fmode,
            alpha=ALPHA, conflict_penalty=CONFLICT_PENALTY, sim_thresh=thr,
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


def write_paper_tables(p5: dict) -> None:
    hi = p5["config"]["tier"]
    rows = p5["test_h5_ablation"][hi]
    cam = p5["test_camera_ablation_high_tier"]
    deg_r = p5["test_degradation_high_tier"]

    md_lines = [
        "## Table I: Main CARLA Test Benchmark (`REQUEST_EMERGENCY_RESPONSE`, `n=85`)",
        "",
        "| Method | Cov | SelRisk | UAR | AUC-RC | ECE | Brier | F1 | Cost |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    tex_lines = [
        "% Auto-generated from results/phase5_final_tables.json",
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{CARLA Held-Out Test Comparison ($n=85$, Emergency Tier $\tau=0.80$, $c_{\mathrm{FP}}=4.0$, $c_{\mathrm{FN}}=1.0$). B1 is evaluated at its native $0.50$ threshold; VLM Macro-F1 and AUC-RC are evaluated at $\tau=0.80$.}",
        r"\label{tab:carla_main}",
        r"\begin{tabular}{lcccccccc}",
        r"\toprule",
        r"Method & Cov $\uparrow$ & SelRisk $\downarrow$ & UAR $\downarrow$ & AUC-RC $\downarrow$ & ECE $\downarrow$ & Brier $\downarrow$ & F1 $\uparrow$ & Cost $\downarrow$ \\",
        r"\midrule",
    ]
    for lbl, m in rows.items():
        md_lines.append(
            f"| {lbl} | {m['coverage']:.3f} | {m['selective_risk']:.3f} | {m['uar']:.3f} "
            f"| {m['auc_rc']:.3f} | {m['ece']:.3f} | {m['brier']:.3f} | {m['macro_f1']:.3f} | {m['avg_accepted_cost']:.2f} |"
        )
        tlbl = lbl.replace("_", r"\_").replace("+", r"$+$")
        tex_lines.append(
            f"{tlbl} & {m['coverage']:.3f} & {m['selective_risk']:.3f} & {m['uar']:.3f} "
            f"& {m['auc_rc']:.3f} & {m['ece']:.3f} & {m['brier']:.3f} & {m['macro_f1']:.3f} & {m['avg_accepted_cost']:.2f} \\\\"
        )
    tex_lines += [r"\bottomrule", r"\end{tabular}", r"\end{table*}", ""]
    md_lines.append("\n*Note: B1 (`CAM01 + YOLO26-m + ByteTrack`) is evaluated at its native `0.50` cutoff (`TP=32, TN=0, FP=27, FN=26`); VLM Macro-F1 and AUC-RC are evaluated at `tau=0.80`.*")

    md_lines += [
        "",
        "## Table II: Multi-Camera Scaling (`ReID v3` Blur-Gated, avg over `C(4,k)` subsets)",
        "",
        "| Active Cams ($k$) | Cov | SelRisk | UAR | AUC-RC | ECE | Brier |",
        "| :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    tex_lines += [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Multi-Camera View Scaling on CARLA Test (Averaged over $\binom{4}{k}$ Camera Subsets, Emergency Tier, ReID v3 Blur-Gated).}",
        r"\label{tab:cam_scaling}",
        r"\begin{tabular}{ccccccc}",
        r"\toprule",
        r"$k$ & Cov $\uparrow$ & SelRisk $\downarrow$ & UAR $\downarrow$ & AUC-RC $\downarrow$ & ECE $\downarrow$ & Brier $\downarrow$ \\",
        r"\midrule",
    ]
    for k in [1, 2, 3, 4]:
        m = cam[f"{k}_cam"]
        md_lines.append(
            f"| {k} | {m['coverage']:.3f} | {m['selective_risk']:.3f} | {m['uar']:.3f} "
            f"| {m['auc_rc']:.3f} | {m['ece']:.3f} | {m['brier']:.3f} |"
        )
        tex_lines.append(
            f"{k} & {m['coverage']:.3f} & {m['selective_risk']:.3f} & {m['uar']:.3f} "
            f"& {m['auc_rc']:.3f} & {m['ece']:.3f} & {m['brier']:.3f} \\\\"
        )
    tex_lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]

    md_lines += [
        "",
        "## Table III: Degradation Breakdown (`ReID v3` Blur-Gated, Emergency Tier)",
        "",
        "| Degradation | n | Cov | SelRisk | UAR | ECE | Brier | Decisions |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |",
    ]
    tex_lines += [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{CARLA Test Breakdown by Visual Degradation (Emergency Tier, ReID v3 Blur-Gated). \texttt{clear\_noon} ($n{=}10$: 7 pos, 3 neg) is the scenario-matched control for the six degraded buckets; \texttt{clean} ($n{=}15$: 9 pos, 6 neg) uniquely includes 2 \texttt{near\_miss} hard negatives and 2 \texttt{rear\_end\_collision} positives.}",
        r"\label{tab:degradation}",
        r"\begin{tabular}{lcccccc}",
        r"\toprule",
        r"Degradation & $n$ & Cov $\uparrow$ & SelRisk $\downarrow$ & UAR $\downarrow$ & ECE $\downarrow$ & Brier $\downarrow$ \\",
        r"\midrule",
    ]
    for d in sorted(deg_r):
        m = deg_r[d]
        md_lines.append(
            f"| {d} | {m['n']} | {m['coverage']:.3f} | {m['selective_risk']:.3f} | {m['uar']:.3f} "
            f"| {m['ece']:.3f} | {m['brier']:.3f} | `{m['decisions']}` |"
        )
        td = d.replace("_", r"\_")
        tex_lines.append(
            f"{td} & {m['n']} & {m['coverage']:.3f} & {m['selective_risk']:.3f} & {m['uar']:.3f} "
            f"& {m['ece']:.3f} & {m['brier']:.3f} \\\\"
        )
    tex_lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    md_lines.append(
        "\n*Note: `clear_noon` (`n=10`, 7 pos / 3 neg) is the scenario-matched control shared across all "
        "six degraded buckets; `clean` (`n=15`, 9 pos / 6 neg) uniquely includes 2 `near_miss` hard negatives "
        "and 2 `rear_end_collision` positives.*"
    )

    Path("results/paper_tables.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    Path("results/paper_tables.tex").write_text("\n".join(tex_lines) + "\n", encoding="utf-8")


def main() -> None:
    cfg = load_action_policy_config("configs/action_policy.yaml")
    hi_tier = "REQUEST_EMERGENCY_RESPONSE"
    tier_spec = cfg.actions[hi_tier]
    tau_hi = tier_spec.bayes_threshold

    test_meta = load_split_meta(Path("datasets/splits/test.json"))
    test_eps = sorted(test_meta)
    test_ev_path = Path("results/ft4b_v2_test_merged_v2_evidence.jsonl")
    test_ev = load_ev_by_ep(test_ev_path)
    b3_ev = load_ev_by_ep(Path("results/b3_evidence.jsonl"))

    v2_ctr_m, thr_v2 = load_ep_centered(Path("results/carla_cross_cam_test_ep_centered.jsonl"), blur_gated=True)
    v3_raw_m, thr_v3_raw = load_raw_blur_gated(Path("results/carla_cross_cam_v3_test.jsonl"), test_ev_path)
    v3_ctr_m, thr_v3_ctr = load_ep_centered(Path("results/carla_cross_cam_v3_test_ep_centered.jsonl"), blur_gated=True)

    b1_m, yt_b1, pt_b1, ut_b1 = eval_b1_csv(
        Path("results/b1_carla_test_episodes.csv"), test_meta, tier_spec.c_fp, tier_spec.c_fn
    )

    rows = [
        ("B1 Single-Cam Tracker (NoAbstain)", None),
        ("B3 Zero-Shot (NoAbstain)", (b3_ev, {}, 0.0, "no_abstain", "flat")),
        ("B3 Zero-Shot (ActionGate)", (b3_ev, {}, 0.0, "cost_sensitive", "flat")),
        ("ft4b_v2 Flat (NoAbstain)", (test_ev, {}, 0.0, "no_abstain", "flat")),
        ("ft4b_v2 Flat (GlobalThresh)", (test_ev, {}, 0.0, "global_thresh", "flat")),
        ("ft4b_v2 Flat (AdaptiveUnc)", (test_ev, {}, 0.0, "adaptive_u", "flat")),
        ("ft4b_v2 Flat (ActionGate)", (test_ev, {}, 0.0, "cost_sensitive", "flat")),
        ("ft4b_v2 + ReID v2 EpCtr (ActionGate)", (test_ev, v2_ctr_m, thr_v2, "cost_sensitive", "reid_graph")),
        ("ft4b_v2 + ReID v3 EpCtr (ActionGate)", (test_ev, v3_ctr_m, thr_v3_ctr, "cost_sensitive", "reid_graph")),
        ("ft4b_v2 + ReID v3 Blur-Gated (ActionGate)", (test_ev, v3_raw_m, thr_v3_raw, "cost_sensitive", "reid_graph")),
    ]

    print(f"=== FINAL TEST BENCHMARK (B1 + B3 + ft4b_v2 + ReID v2/v3) | {hi_tier} ===")
    print(f"{'Method':42s} | {'Cov':>5s} | {'SelRk':>5s} | {'UAR':>5s} | {'AUCRC':>5s} | {'ECE':>5s} | {'Brier':>5s} | {'F1':>5s} | {'Cost':>5s}")
    print("-" * 108)
    h5_out = {}
    for lbl, spec in rows:
        if spec is None:
            m = b1_m
        else:
            ev, mm, th, gk, fm = spec
            m = eval_gate_row(test_eps, test_meta, ev, mm, th, cfg, gk, fm, hi_tier)
        h5_out[lbl] = m
        print(
            f"{lbl:42s} | {m['coverage']:5.3f} | {m['selective_risk']:5.3f} | {m['uar']:5.3f} "
            f"| {m['auc_rc']:5.3f} | {m['ece']:5.3f} | {m['brier']:5.3f} | {m['macro_f1']:5.3f} | {m['avg_accepted_cost']:5.2f}"
        )

    yt, pt_f, ut_f = fused_arrays(test_eps, test_meta, test_ev, {}, 0.0, "flat")
    _,  pt_b3, ut_b3 = fused_arrays(test_eps, test_meta, b3_ev, {}, 0.0, "flat")
    _,  pt_v3, ut_v3 = fused_arrays(test_eps, test_meta, test_ev, v3_raw_m, thr_v3_raw, "reid_graph")

    boot = {
        "reid_v3_vs_flat": paired_bootstrap_delta(yt, pt_f, ut_f, tau_hi, pt_v3, ut_v3, tau_hi),
        "reid_v3_vs_b3": paired_bootstrap_delta(yt, pt_b3, ut_b3, tau_hi, pt_v3, ut_v3, tau_hi),
        "reid_v3_vs_b1": paired_bootstrap_delta(yt_b1, pt_b1, ut_b1, 0.50, pt_v3, ut_v3, tau_hi),
    }
    print("\n=== PAIRED BOOTSTRAP 95% CI (v3 Blur-Gated minus Baseline; negative = v3 better) ===")
    for k, v in boot.items():
        print(f"  {k:18s}: {v}")

    # Synced 1/2/3/4-Camera Scaling & Degradation Breakdown using winning v3 Blur-Gated
    all_cams = ["CAM01", "CAM02", "CAM03", "CAM04"]
    cam_abl = {}
    for k in [1, 2, 3, 4]:
        sub = [
            eval_gate_row(test_eps, test_meta, test_ev, v3_raw_m, thr_v3_raw, cfg, "cost_sensitive", "reid_graph", hi_tier, subset_cams=comb)
            for comb in combinations(all_cams, k)
        ]
        cam_abl[f"{k}_cam"] = {
            key: round(float(np.mean([s[key] for s in sub])), 4)
            for key in ("coverage", "selective_risk", "uar", "auc_rc", "ece", "brier")
        }

    deg_groups = defaultdict(list)
    for ep_id in test_eps:
        deg_groups[str(test_meta[ep_id].get("degradation", "unknown"))].append(ep_id)
    deg_res = {
        deg: eval_gate_row(deg_groups[deg], test_meta, test_ev, v3_raw_m, thr_v3_raw, cfg, "cost_sensitive", "reid_graph", hi_tier)
        for deg in sorted(deg_groups)
    }

    p5 = {
        "config": {
            "primary_reid": "v3_raw_blur_gated",
            "alpha": ALPHA,
            "conflict_penalty": CONFLICT_PENALTY,
            "thr_v2_ep_centered": round(thr_v2, 4),
            "thr_v3_raw": round(thr_v3_raw, 4),
            "thr_v3_ep_centered": round(thr_v3_ctr, 4),
            "tier": hi_tier,
        },
        "test_h5_ablation": {hi_tier: h5_out},
        "bootstrap_ci95_test": boot,
        "test_camera_ablation_high_tier": cam_abl,
        "test_degradation_high_tier": deg_res,
    }
    out_path = Path("results/phase5_final_tables.json")
    out_path.write_text(json.dumps(p5, indent=2), encoding="utf-8")
    write_paper_tables(p5)
    print(f"\n[DONE] Saved {out_path}, results/paper_tables.md, and results/paper_tables.tex")


if __name__ == "__main__":
    main()

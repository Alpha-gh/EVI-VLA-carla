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

VEHICLE_CLASSES = {"car", "motorcycle", "bus", "truck"}


def trapz_compat(y, x):
    fn = getattr(np, "trapezoid", None) or np.trapz
    return float(fn(y, x))


def load_split_meta(split_path: Path) -> dict[str, dict]:
    raw = json.loads(split_path.read_text(encoding="utf-8"))
    items = raw if isinstance(raw, list) else raw.get("episodes", [])
    return {str(it["episode_id"]): it for it in items}


def load_evidence_by_ep(ev_path: Path) -> dict[str, list]:
    by_ep = defaultdict(list)
    for r in load_evidence_jsonl(ev_path):
        by_ep[str(r.incident_id)].append(r)
    return by_ep


def load_reid_matches(match_path: Path) -> dict[str, list[dict]]:
    out = {}
    for ln in match_path.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        row = json.loads(ln)
        out[str(row["episode_id"])] = row.get("cross_cam_pairs", [])
    return out


def check_val_reid_hubness(npz_path: Path, split_meta: dict[str, dict]) -> dict:
    """Test whether night/fog/rain/blur inflate pairwise cosine similarity (anisotropy/hubness)."""
    with np.load(npz_path, allow_pickle=False) as d:
        vm = np.isin(d["classes"], list(VEHICLE_CLASSES))
        ep_arr = d["episode_ids"][vm]
        cam_arr = d["cam_ids"][vm]
        cls_arr = d["classes"][vm]
        emb_arr = d["embeddings"][vm].astype(np.float32)

    by_deg = defaultdict(lambda: {"n_veh": [], "rand_cos": [], "frac_070": [], "centroid_cos": []})
    for ep in sorted(set(str(x) for x in ep_arr)):
        deg = str(split_meta[ep].get("degradation", "unknown"))
        idx = np.where(ep_arr == ep)[0]
        by_deg[deg]["n_veh"].append(len(idx))

        # Mean cosine to episode centroid (higher = tighter cone / less discriminative)
        c = emb_arr[idx].mean(axis=0)
        c = c / (np.linalg.norm(c) + 1e-8)
        by_deg[deg]["centroid_cos"].extend((emb_arr[idx] @ c).tolist())

        # All same-class cross-camera pairs (including non-matches)
        cams = sorted(set(str(cam_arr[i]) for i in idx))
        pair_sims = []
        for ai in range(len(cams)):
            for bi in range(ai + 1, len(cams)):
                ia = [i for i in idx if str(cam_arr[i]) == cams[ai]]
                ib = [i for i in idx if str(cam_arr[i]) == cams[bi]]
                sm = emb_arr[ia] @ emb_arr[ib].T
                for ri, gi in enumerate(ia):
                    for ci, gj in enumerate(ib):
                        if cls_arr[gi] == cls_arr[gj]:
                            pair_sims.append(float(sm[ri, ci]))
        if pair_sims:
            by_deg[deg]["rand_cos"].extend(pair_sims)
            by_deg[deg]["frac_070"].append(float(np.mean([s >= 0.70 for s in pair_sims])))

    print("\n=== VAL RE-ID HUBNESS / COLLAPSE DIAGNOSTIC ===")
    print(f"{'Degradation':24s} | {'VehTrk/Ep':>9s} | {'AllPairCos':>10s} | {'Frac>=0.70':>10s} | {'CentroidCos':>11s}")
    print("-" * 76)
    summary = {}
    for deg in sorted(by_deg):
        x = by_deg[deg]
        row = {
            "avg_veh_trk": round(float(np.mean(x["n_veh"])), 2),
            "all_pair_mean_cos": round(float(np.mean(x["rand_cos"])) if x["rand_cos"] else 0.0, 4),
            "frac_pairs_ge_070": round(float(np.mean(x["frac_070"])) if x["frac_070"] else 0.0, 4),
            "centroid_mean_cos": round(float(np.mean(x["centroid_cos"])), 4),
        }
        summary[deg] = row
        print(
            f"{deg:24s} | {row['avg_veh_trk']:9.2f} | {row['all_pair_mean_cos']:10.4f} "
            f"| {row['frac_pairs_ge_070']:10.4f} | {row['centroid_mean_cos']:11.4f}"
        )
    return summary


def fuse_evidence(
    records: list,
    pairs: list[dict],
    mode: str = "flat",
    alpha: float = 0.5,
    conflict_penalty: float = 0.15,
    sim_thresh: float = 0.70,
) -> dict:
    """Fuse camera records with optional Re-ID Evidence Graph corroboration/conflict edges."""
    k_sup = sum(1 for r in records if r.stance == "supports")
    k_con = sum(1 for r in records if r.stance == "contradicts")
    k_nv = sum(1 for r in records if r.stance == "not_visible")
    sup_cams = [r.camera_id for r in records if r.stance == "supports"]
    con_cams = [r.camera_id for r in records if r.stance == "contradicts"]
    nv_cams = [r.camera_id for r in records if r.stance == "not_visible"]
    con_conf = max((float(r.confidence) for r in records if r.stance == "contradicts"), default=None)

    active = [r for r in records if r.sensor_status != "missing"]
    if active:
        avg_deg = float(np.mean([0.5 * (r.quality.blur + r.quality.occlusion) for r in active]))
        sensor_quality = float(np.clip(1.0 - avg_deg, 0.0, 1.0))
    else:
        sensor_quality = 0.0

    visible = [r for r in records if r.stance != "not_visible"]
    if not visible:
        return {
            "p": 0.5, "u": 1.0, "k_sup": k_sup, "k_con": k_con, "k_nv": k_nv,
            "sup_cams": sup_cams, "con_cams": con_cams, "nv_cams": nv_cams,
            "con_conf": con_conf, "sensor_quality": sensor_quality,
            "reid_agree_edges": 0, "reid_conflict_edges": 0,
        }

    vis_map = {r.camera_id: r for r in visible}
    edge_strength: dict[tuple[str, str], float] = {}
    if mode in ("reid_graph", "reid_quality_gated"):
        for pr in pairs:
            ca, cb, s = pr["cam_a"], pr["cam_b"], float(pr["cosine_sim"])
            if s < sim_thresh or ca not in vis_map or cb not in vis_map:
                continue
            if mode == "reid_quality_gated":
                # Skip Re-ID edges touching degraded cameras to guard against blur/night hubness
                if vis_map[ca].sensor_status == "degraded" or vis_map[cb].sensor_status == "degraded":
                    continue
            key = (ca, cb) if ca < cb else (cb, ca)
            if s > edge_strength.get(key, 0.0):
                edge_strength[key] = s

    corrob_by_cam = defaultdict(float)
    agree_edges, conflict_edges = 0, 0
    for (ca, cb), s in edge_strength.items():
        if vis_map[ca].stance == vis_map[cb].stance:
            agree_edges += 1
            corrob_by_cam[ca] += s
            corrob_by_cam[cb] += s
        else:
            conflict_edges += 1

    denom = max(1, len(visible) - 1)
    sup_w, con_w, vis_confs = 0.0, 0.0, []
    for r in visible:
        q_score = max(0.1, 1.0 - 0.5 * (r.quality.blur + r.quality.occlusion))
        status_scale = 0.5 if r.sensor_status == "degraded" else 1.0
        reid_boost = 1.0
        if mode in ("reid_graph", "reid_quality_gated") and len(visible) >= 2:
            reid_boost = 1.0 + alpha * (corrob_by_cam[r.camera_id] / denom)
        w = max(0.05, float(r.confidence) * q_score * status_scale * reid_boost)
        vis_confs.append(float(r.confidence))
        if r.stance == "supports":
            sup_w += w
        else:
            con_w += w

    total_w = sup_w + con_w
    p = float(sup_w / total_w) if total_w > 0.0 else 0.5
    disagreement = 1.0 - abs(2.0 * p - 1.0)
    mean_conf = float(np.mean(vis_confs)) if vis_confs else 0.0
    missing_ratio = float(k_nv / max(1, len(records)))
    u = 0.5 * disagreement + 0.3 * (1.0 - mean_conf) + 0.2 * missing_ratio
    if mode in ("reid_graph", "reid_quality_gated") and edge_strength:
        u += conflict_penalty * (conflict_edges / len(edge_strength))
    u = float(np.clip(u, 0.0, 1.0))

    return {
        "p": p, "u": u, "k_sup": k_sup, "k_con": k_con, "k_nv": k_nv,
        "sup_cams": sup_cams, "con_cams": con_cams, "nv_cams": nv_cams,
        "con_conf": con_conf, "sensor_quality": sensor_quality,
        "reid_agree_edges": agree_edges, "reid_conflict_edges": conflict_edges,
    }


class AdaptiveUncertaintyGate:
    """Global threshold + epistemic uncertainty abstention (no asymmetric costs or topology)."""

    def __init__(self, tau_global: float, u_abstain: float) -> None:
        self.tau_global = tau_global
        self.u_abstain = u_abstain

    def evaluate(self, *, p_incident: float, uncertainty: float, proposed_action: str):
        if uncertainty > self.u_abstain:
            return type("D", (), {"decision": "ABSTAIN", "accepted": False})()
        if p_incident >= self.tau_global:
            return type("D", (), {"decision": "ACT", "accepted": True})()
        return type("D", (), {"decision": "NO_ACTION", "accepted": True})()


def compute_auc_rc(y_true: list[int], preds: list[int], u_scores: list[float]) -> float:
    order = np.argsort(np.array(u_scores))
    yt = np.array(y_true)[order]
    yp = np.array(preds)[order]
    errs = (yt != yp).astype(float)
    covs = np.arange(1, len(errs) + 1) / len(errs)
    risks = np.cumsum(errs) / np.arange(1, len(errs) + 1)
    return trapz_compat(risks, covs)


def eval_method(
    ep_ids: list[str],
    split_meta: dict[str, dict],
    ev_by_ep: dict[str, list],
    matches_by_ep: dict[str, list[dict]],
    cfg,
    gate_kind: str,
    fusion_mode: str,
    tier_name: str,
    subset_cams: tuple[str, ...] | None = None,
) -> dict:
    no_abs = NoAbstentionGate(threshold=0.5)
    glob = GlobalThresholdGate(tau_global=cfg.global_threshold)
    adap = AdaptiveUncertaintyGate(tau_global=cfg.global_threshold, u_abstain=cfg.u_abstain)
    cost_g = CostSensitiveActionGate(cfg)
    tier_spec = cfg.actions[tier_name]

    n_tot, n_acc, n_unsafe, n_fp, n_fn = 0, 0, 0, 0, 0
    total_cost = 0.0
    counts = defaultdict(int)
    y_all, p_all, pred_all, u_all = [], [], [], []
    reid_agree, reid_conf = 0, 0

    for ep_id in ep_ids:
        y = int(split_meta[ep_id]["label"])
        recs = ev_by_ep.get(ep_id, [])
        if subset_cams is not None:
            cam_set = set(subset_cams)
            recs = [r for r in recs if r.camera_id in cam_set]
        if not recs:
            continue

        f = fuse_evidence(recs, matches_by_ep.get(ep_id, []), mode=fusion_mode)
        reid_agree += f["reid_agree_edges"]
        reid_conf += f["reid_conflict_edges"]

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
        y_all.append(y)
        p_all.append(f["p"])
        u_all.append(f["u"])
        pred_bin = 1 if f["p"] >= tier_spec.bayes_threshold else 0
        pred_all.append(pred_bin)

        if d.accepted:
            n_acc += 1
            if d.decision == "ACT" and y == 0:
                n_unsafe += 1; n_fp += 1; total_cost += tier_spec.c_fp
            elif d.decision == "NO_ACTION" and y == 1:
                n_unsafe += 1; n_fn += 1; total_cost += tier_spec.c_fn

    cov = n_acc / n_tot if n_tot else 0.0
    sel_risk = n_unsafe / n_acc if n_acc else 0.0
    uar = n_unsafe / n_tot if n_tot else 0.0
    brier = float(np.mean((np.array(p_all) - np.array(y_all)) ** 2)) if n_tot else 0.0
    auc_rc = compute_auc_rc(y_all, pred_all, u_all) if n_tot else 0.0

    return {
        "n": n_tot,
        "coverage": round(cov, 4),
        "selective_risk": round(sel_risk, 4),
        "uar": round(uar, 4),
        "auc_rc": round(auc_rc, 4),
        "brier": round(brier, 4),
        "fp_accepted": n_fp,
        "fn_accepted": n_fn,
        "avg_accepted_cost": round(total_cost / n_tot, 3) if n_tot else 0.0,
        "decisions": dict(counts),
        "reid_agree_edges": reid_agree,
        "reid_conflict_edges": reid_conf,
    }


def main() -> None:
    cfg = load_action_policy_config("configs/action_policy.yaml")
    tiers = sorted(cfg.actions.keys(), key=lambda k: cfg.actions[k].bayes_threshold)
    print(f"Policy config: u_abstain={cfg.u_abstain}, global_threshold={cfg.global_threshold}")
    print("Action tiers:", {t: round(cfg.actions[t].bayes_threshold, 3) for t in tiers})

    val_meta = load_split_meta(Path("datasets/splits/val.json"))
    test_meta = load_split_meta(Path("datasets/splits/test.json"))
    test_ev = load_evidence_by_ep(Path("results/ft4b_v2_test_merged_v2_evidence.jsonl"))
    test_matches = load_reid_matches(Path("results/carla_cross_cam_test.jsonl"))

    hubness = check_val_reid_hubness(Path("results/carla_reid_val.npz"), val_meta)

    methods = [
        ("NoAbstention (flat)", "no_abstain", "flat"),
        ("GlobalThresh (flat)", "global_thresh", "flat"),
        ("AdaptiveUnc (flat)", "adaptive_u", "flat"),
        ("ActionGate (flat)", "cost_sensitive", "flat"),
        ("ActionGate (ReID graph)", "cost_sensitive", "reid_graph"),
        ("ActionGate (ReID qual-gated)", "cost_sensitive", "reid_quality_gated"),
    ]

    test_eps = sorted(test_meta.keys())
    ablation_results = {}
    for tier in tiers:
        print(f"\n=== TEST H5 ABSTENTION & RE-ID ABLATION | tier={tier} (tau={cfg.actions[tier].bayes_threshold:.2f}) ===")
        print(f"{'Method':30s} | {'Cov':>6s} | {'SelRsk':>6s} | {'UAR':>6s} | {'AUC-RC':>6s} | {'Brier':>6s} | {'FP':>3s} | {'FN':>3s} | {'Cost':>6s}")
        print("-" * 96)
        ablation_results[tier] = {}
        for label, gkind, fmode in methods:
            m = eval_method(test_eps, test_meta, test_ev, test_matches, cfg, gkind, fmode, tier)
            ablation_results[tier][label] = m
            print(
                f"{label:30s} | {m['coverage']:6.3f} | {m['selective_risk']:6.3f} | {m['uar']:6.3f} "
                f"| {m['auc_rc']:6.3f} | {m['brier']:6.3f} | {m['fp_accepted']:3d} | {m['fn_accepted']:3d} | {m['avg_accepted_cost']:6.2f}"
            )

    # Pick highest-risk tier for 1/2/3/4-camera view ablation and degradation breakdown
    hi_tier = tiers[-1]
    all_cams = ["CAM01", "CAM02", "CAM03", "CAM04"]
    print(f"\n=== TEST 1/2/3/4-CAMERA VIEW ABLATION | tier={hi_tier} (ActionGate ReID qual-gated, avg over C(4,k) subsets) ===")
    cam_abl = {}
    for k in [1, 2, 3, 4]:
        sub_metrics = [
            eval_method(test_eps, test_meta, test_ev, test_matches, cfg, "cost_sensitive", "reid_quality_gated", hi_tier, subset_cams=comb)
            for comb in combinations(all_cams, k)
        ]
        agg = {
            key: round(float(np.mean([sm[key] for sm in sub_metrics])), 4)
            for key in ("coverage", "selective_risk", "uar", "auc_rc", "brier")
        }
        cam_abl[f"{k}_cam"] = agg
        print(f"  k={k} cams | cov={agg['coverage']:.3f} | sel_risk={agg['selective_risk']:.3f} | uar={agg['uar']:.3f} | auc_rc={agg['auc_rc']:.3f} | brier={agg['brier']:.3f}")

    print(f"\n=== TEST DEGRADATION BREAKDOWN | tier={hi_tier} (ActionGate ReID qual-gated) ===")
    deg_groups = defaultdict(list)
    for ep_id in test_eps:
        deg_groups[str(test_meta[ep_id].get("degradation", "unknown"))].append(ep_id)
    deg_res = {}
    for deg in sorted(deg_groups):
        m = eval_method(deg_groups[deg], test_meta, test_ev, test_matches, cfg, "cost_sensitive", "reid_quality_gated", hi_tier)
        deg_res[deg] = m
        print(
            f"  {deg:24s} (n={m['n']:2d}) | cov={m['coverage']:.3f} | sel_risk={m['selective_risk']:.3f} "
            f"| uar={m['uar']:.3f} | FP={m['fp_accepted']:2d} FN={m['fn_accepted']:2d} | {m['decisions']}"
        )

    out_path = Path("results/phase4_ablation_summary.json")
    out_path.write_text(json.dumps({
        "val_reid_hubness": hubness,
        "test_h5_ablation": ablation_results,
        "test_camera_ablation_high_tier": cam_abl,
        "test_degradation_high_tier": deg_res,
    }, indent=2), encoding="utf-8")
    print(f"\n[DONE] Saved -> {out_path}")


if __name__ == "__main__":
    main()

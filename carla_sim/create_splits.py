"""Zero-leakage 70/15/15 scenario-level dataset splitter for EVI-VLA.

Guarantees that a clean scenario episode and all of its counterfactual
degraded twins share the exact same `base_scenario_id` and land in the exact
same split (`train`, `val`, or `test`), stratified by `scenario_type`.
"""

from __future__ import annotations

import argparse
import json
import math
import random
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any


def _infer_base_scenario_id(episode_dir: Path, manifest: dict[str, Any]) -> str:
    """Resolve `base_scenario_id` cleanly from manifest or folder naming."""
    if "scenario_id" in manifest and manifest["scenario_id"]:
        return str(manifest["scenario_id"])
    name = episode_dir.name
    return name.split("__", 1)[0] if "__" in name else name


def discover_episodes(
    raw_root: str | Path = "datasets/carla_raw",
    degraded_root: str | Path = "datasets/carla_degraded",
) -> list[dict[str, Any]]:
    """Discover clean and degraded episodes and attach `base_scenario_id`."""
    episodes: list[dict[str, Any]] = []
    raw_path = Path(raw_root)
    deg_path = Path(degraded_root)

    if raw_path.exists():
        for ep_dir in sorted(p for p in raw_path.iterdir() if p.is_dir()):
            manifest_path = ep_dir / "scenario_manifest.json"
            if not manifest_path.is_file():
                continue
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            meta_path = ep_dir / "metadata.json"
            meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {}
            base_id = _infer_base_scenario_id(ep_dir, manifest)
            episodes.append(
                {
                    "episode_id": ep_dir.name,
                    "base_scenario_id": base_id,
                    "episode_dir": str(ep_dir),
                    "scenario_type": str(manifest["scenario_type"]),
                    "label": int(manifest["label"]),
                    "is_degraded": False,
                    "degradation": "clean",
                    "camera_ids": meta.get("camera_ids", ["CAM01", "CAM02", "CAM03", "CAM04"]),
                }
            )

    if deg_path.exists():
        for ep_dir in sorted(p for p in deg_path.iterdir() if p.is_dir()):
            deg_manifest_path = ep_dir / "degradation_manifest.json"
            scen_manifest_path = ep_dir / "scenario_manifest.json"
            if not deg_manifest_path.is_file():
                continue
            deg_manifest = json.loads(deg_manifest_path.read_text(encoding="utf-8"))
            scen_manifest = (
                json.loads(scen_manifest_path.read_text(encoding="utf-8"))
                if scen_manifest_path.is_file()
                else {}
            )
            meta_path = ep_dir / "metadata.json"
            meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {}

            base_id = _infer_base_scenario_id(ep_dir, deg_manifest)
            # Recover scenario_type/label from twin's manifest or clean source
            if "scenario_type" in scen_manifest:
                scen_type = str(scen_manifest["scenario_type"])
                label = int(scen_manifest["label"])
            else:
                clean_src = Path(deg_manifest.get("source_episode", raw_path / base_id))
                clean_manifest = json.loads(
                    (clean_src / "scenario_manifest.json").read_text(encoding="utf-8")
                )
                scen_type = str(clean_manifest["scenario_type"])
                label = int(clean_manifest["label"])

            deg_name = str(
                deg_manifest.get("weather_preset")
                or deg_manifest.get("corruption")
                or "degraded"
            )
            episodes.append(
                {
                    "episode_id": ep_dir.name,
                    "base_scenario_id": base_id,
                    "episode_dir": str(ep_dir),
                    "scenario_type": scen_type,
                    "label": label,
                    "is_degraded": True,
                    "degradation": deg_name,
                    "camera_ids": meta.get("camera_ids", ["CAM01", "CAM02", "CAM03", "CAM04"]),
                }
            )
    return episodes


def _allocate_counts(n_total: int, train_ratio: float, val_ratio: float) -> tuple[int, int, int]:
    """Allocate integer counts for (train, val, test) within one stratum."""
    if n_total <= 0:
        return 0, 0, 0
    if n_total == 1:
        return 1, 0, 0
    if n_total == 2:
        return 1, 0, 1
    n_val = max(1, int(round(n_total * val_ratio)))
    n_test = max(1, int(round(n_total * (1.0 - train_ratio - val_ratio))))
    n_train = n_total - n_val - n_test
    if n_train < 1:
        n_train = 1
        n_val = max(0, (n_total - 1) // 2)
        n_test = n_total - n_train - n_val
    return n_train, n_val, n_test


def create_zero_leakage_splits(
    episodes: Sequence[dict[str, Any]],
    *,
    output_dir: str | Path = "datasets/splits",
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> dict[str, Any]:
    """Split episodes strictly by `base_scenario_id`, stratified by `scenario_type`."""
    if not math.isclose(train_ratio + val_ratio + test_ratio, 1.0, abs_tol=1e-6):
        raise ValueError("Split ratios must sum to 1.0.")
    if not episodes:
        raise ValueError("No episodes found to split.")

    # Group all clean + degraded twins by base_scenario_id
    by_base: dict[str, list[dict[str, Any]]] = defaultdict(list)
    base_type: dict[str, str] = {}
    for ep in episodes:
        base_id = str(ep["base_scenario_id"])
        by_base[base_id].append(dict(ep))
        if base_id in base_type and base_type[base_id] != ep["scenario_type"]:
            raise ValueError(
                f"Inconsistent scenario_type for base_scenario_id={base_id!r}."
            )
        base_type[base_id] = str(ep["scenario_type"])

    # Group base_scenario_ids by scenario_type for stratification
    strata: dict[str, list[str]] = defaultdict(list)
    for base_id, scen_type in sorted(base_type.items()):
        strata[scen_type].append(base_id)

    rng = random.Random(seed)
    split_base_ids: dict[str, set[str]] = {"train": set(), "val": set(), "test": set()}

    for scen_type in sorted(strata):
        ids = list(strata[scen_type])
        rng.shuffle(ids)
        n_train, n_val, n_test = _allocate_counts(len(ids), train_ratio, val_ratio)
        split_base_ids["train"].update(ids[:n_train])
        split_base_ids["val"].update(ids[n_train : n_train + n_val])
        split_base_ids["test"].update(ids[n_train + n_val : n_train + n_val + n_test])

    # Enforce strict zero-leakage invariant across base_scenario_ids
    assert split_base_ids["train"].isdisjoint(split_base_ids["val"])
    assert split_base_ids["train"].isdisjoint(split_base_ids["test"])
    assert split_base_ids["val"].isdisjoint(split_base_ids["test"])

    split_records: dict[str, list[dict[str, Any]]] = {"train": [], "val": [], "test": []}
    for split_name, base_ids in split_base_ids.items():
        for base_id in sorted(base_ids):
            for ep in sorted(by_base[base_id], key=lambda x: x["episode_id"]):
                split_records[split_name].append(ep)

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    for split_name, records in split_records.items():
        (out_path / f"{split_name}.json").write_text(
            json.dumps(records, indent=2), encoding="utf-8"
        )

    # Build summary table of counts
    summary_counts: dict[str, dict[str, Any]] = {}
    for split_name, records in split_records.items():
        by_class: dict[str, int] = defaultdict(int)
        for rec in records:
            by_class[rec["scenario_type"]] += 1
        summary_counts[split_name] = {
            "num_episodes": len(records),
            "num_base_scenarios": len(split_base_ids[split_name]),
            "num_positives": sum(1 for r in records if r["label"] == 1),
            "num_negatives": sum(1 for r in records if r["label"] == 0),
            "num_degraded": sum(1 for r in records if r["is_degraded"]),
            "by_scenario_type": dict(sorted(by_class.items())),
        }

    summary = {
        "seed": seed,
        "ratios": {"train": train_ratio, "val": val_ratio, "test": test_ratio},
        "zero_leakage_verified": True,
        "splits": summary_counts,
    }
    (out_path / "split_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return summary


def format_split_summary_table(summary: dict[str, Any]) -> str:
    """Format a human-readable summary table of class/split counts."""
    lines = [
        "Split  | BaseScenarios | TotalEpisodes | Pos | Neg | Degraded",
        "-------+---------------+---------------+-----+-----+---------",
    ]
    for split_name in ("train", "val", "test"):
        s = summary["splits"][split_name]
        lines.append(
            f"{split_name:<6} | {s['num_base_scenarios']:<13} | {s['num_episodes']:<13} | "
            f"{s['num_positives']:<3} | {s['num_negatives']:<3} | {s['num_degraded']}"
        )
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> None:
    """CLI entrypoint for building zero-leakage 70/15/15 dataset splits."""
    parser = argparse.ArgumentParser(
        description="Create zero-leakage scenario-level 70/15/15 splits."
    )
    parser.add_argument("--raw-root", default="datasets/carla_raw", help="Clean episodes root.")
    parser.add_argument("--degraded-root", default="datasets/carla_degraded", help="Degraded root.")
    parser.add_argument("--output-dir", default="datasets/splits", help="Output splits folder.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    args = parser.parse_args(argv)

    episodes = discover_episodes(args.raw_root, args.degraded_root)
    summary = create_zero_leakage_splits(
        episodes,
        output_dir=args.output_dir,
        seed=args.seed,
    )
    print(format_split_summary_table(summary))


if __name__ == "__main__":  # pragma: no cover
    main()

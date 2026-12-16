"""Batch dataset generator producing clean + paired degraded CARLA episodes."""

from __future__ import annotations

import argparse
import dataclasses
import gc
import json
import logging
import random
import subprocess
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from carla_sim.cctv_rig import RigConfig, load_rig_config
from carla_sim.degradations import (
    SENSOR_CORRUPTIONS,
    WEATHER_PRESETS,
    CounterfactualDegradationEngine,
    DegradationConfig,
    load_degradation_config,
)
from carla_sim.scenario_generator import (
    ALL_SCENARIOS,
    ScenarioGenerator,
    ScenarioSpec,
    ScenarioType,
    launch_carla_server,
    resolve_carla_executable,
    stop_carla_server,
)

LOGGER = logging.getLogger("evi_vla.generate_dataset")


@dataclass(frozen=True)
class DatasetGenConfig:
    """Configuration parsed from `configs/dataset_gen.yaml`."""

    raw_root: str = "datasets/carla_raw"
    degraded_root: str = "datasets/carla_degraded"
    splits_dir: str = "datasets/splits"
    seed: int = 42
    duration_seconds: float = 8.0
    degraded_fraction: float = 0.5
    weather_degradations: list[str] = field(
        default_factory=lambda: ["clear_noon", "night", "heavy_rain", "dense_fog"]
    )
    sensor_degradations: list[str] = field(
        default_factory=lambda: ["motion_blur", "frame_drop_30pct", "single_camera_dropout"]
    )
    scenario_counts: dict[str, int] = field(default_factory=dict)
    speed_scale_range: tuple[float, float] = (0.85, 1.15)
    vehicle_colors: list[str] = field(default_factory=lambda: ["220,220,220", "30,70,160"])


def load_dataset_gen_config(
    config_path: str | Path = "configs/dataset_gen.yaml",
) -> DatasetGenConfig:
    """Load batch dataset generation settings from YAML."""
    raw = yaml.safe_load(Path(config_path).read_text(encoding="utf-8")) or {}
    rand_cfg = raw.get("randomization", {})
    speed_range = rand_cfg.get("speed_scale_range", [0.85, 1.15])
    return DatasetGenConfig(
        raw_root=str(raw.get("raw_root", "datasets/carla_raw")),
        degraded_root=str(raw.get("degraded_root", "datasets/carla_degraded")),
        splits_dir=str(raw.get("splits_dir", "datasets/splits")),
        seed=int(raw.get("seed", 42)),
        duration_seconds=float(raw.get("duration_seconds", 8.0)),
        degraded_fraction=float(raw.get("degraded_fraction", 0.5)),
        weather_degradations=[str(x) for x in raw.get("weather_degradations", [])],
        sensor_degradations=[str(x) for x in raw.get("sensor_degradations", [])],
        scenario_counts={
            str(k): int(v) for k, v in raw.get("scenario_counts", {}).items()
        },
        speed_scale_range=(float(speed_range[0]), float(speed_range[1])),
        vehicle_colors=[str(c) for c in rand_cfg.get("vehicle_colors", ["220,220,220"])],
    )


def build_scenario_plan(
    cfg: DatasetGenConfig,
    *,
    max_per_scenario: int | None = None,
) -> list[ScenarioSpec]:
    """Create deterministic randomized `ScenarioSpec` list across all 8 scenario types."""
    rng = random.Random(cfg.seed)
    specs: list[ScenarioSpec] = []

    for scenario_type in sorted(ALL_SCENARIOS):
        count = cfg.scenario_counts.get(scenario_type, 0)
        if max_per_scenario is not None:
            count = min(count, max_per_scenario)
        for idx in range(count):
            ep_seed = rng.randint(1, 1_000_000)
            speed_scale = round(rng.uniform(*cfg.speed_scale_range), 3)
            color = rng.choice(cfg.vehicle_colors) if cfg.vehicle_colors else "220,220,220"
            scenario_id = f"{scenario_type}_{idx:04d}"
            specs.append(
                ScenarioSpec(
                    scenario_id=scenario_id,
                    scenario_type=scenario_type,  # type: ignore[arg-type]
                    duration_seconds=cfg.duration_seconds,
                    seed=ep_seed,
                    extra_params={
                        "speed_scale": speed_scale,
                        "vehicle_color": color,
                    },
                )
            )
    return specs


def _is_clean_episode_complete(episode_dir: Path) -> bool:
    """Return True when a clean episode has all expected manifest and metadata files."""
    return (
        (episode_dir / "scenario_manifest.json").is_file()
        and (episode_dir / "metadata.json").is_file()
        and (episode_dir / "gt_boxes.json").is_file()
    )


def _is_degraded_episode_complete(episode_dir: Path) -> bool:
    """Return True when a degraded twin has its degradation manifest."""
    return (episode_dir / "degradation_manifest.json").is_file()


def run_batch_generation(
    dataset_cfg: DatasetGenConfig,
    rig_cfg: RigConfig,
    deg_cfg: DegradationConfig,
    *,
    resume: bool = True,
    max_per_scenario: int | None = None,
    include_weather_replays: bool = True,
    client_factory: Callable[[str, int], Any] | None = None,
    load_configured_map: bool = True,
) -> dict[str, Any]:
    """Generate clean CARLA episodes and paired counterfactual degraded twins."""
    raw_root = Path(dataset_cfg.raw_root)
    degraded_root = Path(dataset_cfg.degraded_root)
    raw_root.mkdir(parents=True, exist_ok=True)
    degraded_root.mkdir(parents=True, exist_ok=True)

    specs = build_scenario_plan(dataset_cfg, max_per_scenario=max_per_scenario)
    generator = ScenarioGenerator(rig_cfg, client_factory=client_factory)
    deg_engine = CounterfactualDegradationEngine(
        deg_cfg, rig_cfg, client_factory=client_factory
    )

    rng = random.Random(dataset_cfg.seed + 101)
    n_degraded_targets = int(round(len(specs) * max(0.0, min(1.0, dataset_cfg.degraded_fraction))))
    degraded_indices = set(rng.sample(range(len(specs)), k=min(len(specs), n_degraded_targets)))

    clean_generated = 0
    clean_skipped = 0
    degraded_generated = 0
    degraded_skipped = 0
    started_at = time.monotonic()
    map_loaded = False

    for idx, spec in enumerate(specs, start=1):
        clean_dir = raw_root / spec.scenario_id
        if resume and _is_clean_episode_complete(clean_dir):
            clean_skipped += 1
            LOGGER.info("[%d/%d] Skipping existing clean episode %s", idx, len(specs), spec.scenario_id)
        else:
            LOGGER.info("[%d/%d] Recording clean episode %s (%s)", idx, len(specs), spec.scenario_id, spec.scenario_type)
            last_exc: Exception | None = None
            for attempt in range(3):
                attempt_spec = (
                    spec
                    if attempt == 0
                    else dataclasses.replace(spec, seed=spec.seed + attempt)
                )
                try:
                    generator.run_scenario(
                        attempt_spec,
                        output_root=raw_root,
                        load_configured_map=(load_configured_map and not map_loaded),
                    )
                    map_loaded = True
                    last_exc = None
                    break
                except RuntimeError as exc:
                    last_exc = exc
                    LOGGER.warning(
                        "[%d/%d] Attempt %d/3 failed for %s: %s",
                        idx,
                        len(specs),
                        attempt + 1,
                        spec.scenario_id,
                        exc,
                    )
            if last_exc is not None:
                raise last_exc
            clean_generated += 1

        if (idx - 1) in degraded_indices:
            if include_weather_replays:
                for weather in dataset_cfg.weather_degradations:
                    if weather not in WEATHER_PRESETS:
                        continue
                    twin_dir = degraded_root / f"{spec.scenario_id}__{weather}"
                    if resume and _is_degraded_episode_complete(twin_dir):
                        degraded_skipped += 1
                        continue
                    deg_engine.replay_with_weather(
                        clean_dir,
                        weather,  # type: ignore[arg-type]
                        output_root=degraded_root,
                        load_configured_map=(load_configured_map and not map_loaded),
                    )
                    map_loaded = True
                    degraded_generated += 1

            for corruption in dataset_cfg.sensor_degradations:
                if corruption not in SENSOR_CORRUPTIONS:
                    continue
                twin_dir = degraded_root / f"{spec.scenario_id}__{corruption}"
                if resume and _is_degraded_episode_complete(twin_dir):
                    degraded_skipped += 1
                    continue
                deg_engine.apply_sensor_corruption(
                    clean_dir,
                    corruption,  # type: ignore[arg-type]
                    output_root=degraded_root,
                    seed=spec.seed,
                )
                degraded_generated += 1

        gc.collect()

    summary = {
        "total_clean_planned": len(specs),
        "clean_generated": clean_generated,
        "clean_skipped": clean_skipped,
        "degraded_generated": degraded_generated,
        "degraded_skipped": degraded_skipped,
        "elapsed_seconds": round(time.monotonic() - started_at, 2),
        "raw_root": str(raw_root),
        "degraded_root": str(degraded_root),
    }
    summary_path = raw_root.parent / "dataset_generation_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main(argv: Sequence[str] | None = None) -> None:
    """CLI entrypoint for batch CARLA 1.0 dataset + counterfactual generation."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    parser = argparse.ArgumentParser(
        description="Generate multi-camera CARLA 1.0 episodes and counterfactual twins."
    )
    parser.add_argument("--config", default="configs/dataset_gen.yaml", help="Dataset gen YAML.")
    parser.add_argument("--rig-config", default="configs/carla_rig.yaml", help="CARLA rig YAML.")
    parser.add_argument("--deg-config", default="configs/degradation.yaml", help="Degradation YAML.")
    parser.add_argument("--resume", action="store_true", help="Skip already-generated episodes.")
    parser.add_argument("--max-per-scenario", type=int, default=None, help="Cap episodes per type.")
    parser.add_argument(
        "--skip-weather",
        action="store_true",
        help="Only run image-space sensor corruptions (skip CARLA weather replays).",
    )
    parser.add_argument("--carla-exe", default=None, help="Optional path to CarlaUnreal.exe.")
    parser.add_argument("--auto-launch", action="store_true", help="Auto-launch CarlaUnreal.exe.")
    parser.add_argument("--launch-timeout", type=float, default=90.0, help="Launch wait timeout.")
    args = parser.parse_args(argv)

    dataset_cfg = load_dataset_gen_config(args.config)
    rig_cfg = load_rig_config(args.rig_config)
    deg_cfg = load_degradation_config(args.deg_config)

    exe_to_launch: str | None = args.carla_exe
    if exe_to_launch is None and args.auto_launch and rig_cfg.carla_root:
        exe_to_launch = str(resolve_carla_executable(rig_cfg.carla_root))

    server_proc: subprocess.Popen[bytes] | None = None
    try:
        if exe_to_launch is not None:
            server_proc = launch_carla_server(
                exe_to_launch,
                host=rig_cfg.host,
                port=rig_cfg.port,
                timeout_seconds=args.launch_timeout,
            )
        summary = run_batch_generation(
            dataset_cfg,
            rig_cfg,
            deg_cfg,
            resume=args.resume,
            max_per_scenario=args.max_per_scenario,
            include_weather_replays=not args.skip_weather,
        )
        print(json.dumps(summary, indent=2))
    finally:
        stop_carla_server(server_proc)


if __name__ == "__main__":  # pragma: no cover
    main()

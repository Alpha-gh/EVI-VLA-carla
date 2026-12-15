"""Counterfactual weather replay and sensor corruption engine for EVI-VLA."""

from __future__ import annotations

import argparse
import json
import math
import shutil
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np
import yaml
from PIL import Image

from carla_sim.cctv_rig import CarlaCCTVRig, RigConfig, load_rig_config

try:
    import carla  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover - allows offline unit tests without CARLA
    carla = None  # type: ignore[assignment]

WeatherPresetType = Literal["clear_noon", "night", "heavy_rain", "dense_fog"]
SensorCorruptionType = Literal[
    "gaussian_noise",
    "motion_blur",
    "frame_drop_10pct",
    "frame_drop_30pct",
    "single_camera_dropout",
]

WEATHER_PRESETS: frozenset[str] = frozenset(
    {"clear_noon", "night", "heavy_rain", "dense_fog"}
)
SENSOR_CORRUPTIONS: frozenset[str] = frozenset(
    {
        "gaussian_noise",
        "motion_blur",
        "frame_drop_10pct",
        "frame_drop_30pct",
        "single_camera_dropout",
    }
)


@dataclass(frozen=True)
class DegradationConfig:
    """Configuration parsed from `configs/degradation.yaml`."""

    output_root: str = "datasets/carla_degraded"
    default_seed: int = 42
    weather_presets: dict[str, dict[str, float]] = field(default_factory=dict)
    sensor_corruptions: dict[str, dict[str, Any]] = field(default_factory=dict)


def load_degradation_config(
    config_path: str | Path = "configs/degradation.yaml",
) -> DegradationConfig:
    """Load weather and sensor corruption parameters from YAML."""
    raw = yaml.safe_load(Path(config_path).read_text(encoding="utf-8")) or {}
    return DegradationConfig(
        output_root=str(raw.get("output_root", "datasets/carla_degraded")),
        default_seed=int(raw.get("default_seed", 42)),
        weather_presets={
            str(k): {str(pk): float(pv) for pk, pv in v.items()}
            for k, v in raw.get("weather_presets", {}).items()
        },
        sensor_corruptions={
            str(k): dict(v) for k, v in raw.get("sensor_corruptions", {}).items()
        },
    )


def _apply_gaussian_noise(
    rgb: np.ndarray,
    sigma: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Add zero-mean Gaussian pixel noise clipped to [0, 255]."""
    noise = rng.normal(loc=0.0, scale=sigma, size=rgb.shape)
    noisy = np.clip(rgb.astype(np.float32) + noise, 0.0, 255.0)
    return noisy.astype(np.uint8)


def _apply_motion_blur(
    rgb: np.ndarray,
    kernel_size: int = 15,
    angle_deg: float = 0.0,
) -> np.ndarray:
    """Apply directional 1D linear motion blur using pure NumPy."""
    k = max(3, int(kernel_size) | 1)  # force odd kernel >= 3
    rad = math.radians(angle_deg)
    cos_a, sin_a = math.cos(rad), math.sin(rad)
    half = k // 2

    # Build normalized line-kernel offsets
    offsets = np.linspace(-half, half, k)
    xs = np.round(offsets * cos_a).astype(int)
    ys = np.round(offsets * sin_a).astype(int)

    acc = np.zeros_like(rgb, dtype=np.float32)
    h, w = rgb.shape[:2]
    padded = np.pad(rgb.astype(np.float32), ((half, half), (half, half), (0, 0)), mode="edge")
    for dx, dy in zip(xs, ys):
        y0 = half + dy
        x0 = half + dx
        acc += padded[y0 : y0 + h, x0 : x0 + w]
    acc /= float(len(offsets))
    return np.clip(acc, 0.0, 255.0).astype(np.uint8)


class CounterfactualDegradationEngine:
    """Produces paired degraded twins via CARLA weather replay or image corruptions."""

    def __init__(
        self,
        degradation_config: DegradationConfig,
        rig_config: RigConfig | None = None,
        *,
        carla_module: Any = None,
        client_factory: Callable[[str, int], Any] | None = None,
    ) -> None:
        self.config = degradation_config
        self.rig_config = rig_config
        self._carla = carla_module if carla_module is not None else carla
        self._client_factory = client_factory

    def replay_with_weather(
        self,
        clean_episode_dir: str | Path,
        weather_preset: WeatherPresetType,
        *,
        output_root: str | Path | None = None,
        load_configured_map: bool = True,
    ) -> Path:
        """Deterministically replay a recorded CARLA log under new weather/lighting."""
        if weather_preset not in WEATHER_PRESETS:
            raise ValueError(
                f"Unknown weather preset {weather_preset!r}. "
                f"Expected one of {sorted(WEATHER_PRESETS)}."
            )
        if self.rig_config is None:
            raise RuntimeError("rig_config is required for CARLA weather replay.")

        src_dir = Path(clean_episode_dir)
        manifest = json.loads((src_dir / "scenario_manifest.json").read_text(encoding="utf-8"))
        metadata = json.loads((src_dir / "metadata.json").read_text(encoding="utf-8"))
        recorder_path = Path(manifest["recorder_log_path"])
        num_frames = int(metadata["num_frames_recorded"])
        duration = float(manifest.get("duration_seconds", num_frames / max(1, self.rig_config.fps)))

        out_root = Path(output_root or self.config.output_root)
        target_id = f"{manifest['scenario_id']}__{weather_preset}"

        rig = CarlaCCTVRig(
            self.rig_config,
            carla_module=self._carla,
            client_factory=self._client_factory,
        )
        preset_params = self.config.weather_presets.get(weather_preset, {})

        try:
            world = rig.connect(load_configured_map=load_configured_map)
            if self._carla is not None and hasattr(self._carla, "WeatherParameters"):
                weather = self._carla.WeatherParameters(**preset_params)
            else:
                weather = dict(preset_params)
            world.set_weather(weather)

            if hasattr(rig.client, "replay_file"):
                rig.client.replay_file(str(recorder_path), 0.0, duration, 0)

            episode_dir = rig.record_episode(
                target_id,
                num_frames=num_frames,
                output_root=out_root,
                load_configured_map=load_configured_map,
            )
        finally:
            rig.cleanup()

        degraded_manifest = {
            "source_episode": str(src_dir),
            "scenario_id": manifest["scenario_id"],
            "degraded_id": target_id,
            "degradation_type": "weather_replay",
            "weather_preset": weather_preset,
            "weather_params": preset_params,
            "camera_status": {cam.camera_id: "ok" for cam in self.rig_config.cameras},
        }
        (episode_dir / "degradation_manifest.json").write_text(
            json.dumps(degraded_manifest, indent=2), encoding="utf-8"
        )
        return episode_dir

    def apply_sensor_corruption(
        self,
        clean_episode_dir: str | Path,
        corruption: SensorCorruptionType,
        *,
        output_root: str | Path | None = None,
        seed: int | None = None,
        target_camera: str | None = None,
    ) -> Path:
        """Post-process a clean recorded episode to produce a paired corrupted twin."""
        if corruption not in SENSOR_CORRUPTIONS:
            raise ValueError(
                f"Unknown corruption {corruption!r}. "
                f"Expected one of {sorted(SENSOR_CORRUPTIONS)}."
            )

        src_dir = Path(clean_episode_dir)
        metadata = json.loads((src_dir / "metadata.json").read_text(encoding="utf-8"))
        scenario_id = str(metadata["scenario_id"])
        camera_ids: list[str] = list(metadata["camera_ids"])

        out_root = Path(output_root or self.config.output_root)
        degraded_id = f"{scenario_id}__{corruption}"
        dst_dir = out_root / degraded_id
        dst_dir.mkdir(parents=True, exist_ok=True)

        # Copy shared GT artifacts into the paired twin directory
        for fname in ("cameras.json", "gt_boxes.json", "gt_events.json", "metadata.json", "scenario_manifest.json"):
            src_file = src_dir / fname
            if src_file.exists():
                shutil.copy2(src_file, dst_dir / fname)

        params = dict(self.config.sensor_corruptions.get(corruption, {}))
        rng = np.random.default_rng(self.config.default_seed if seed is None else seed)
        dropout_cam = target_camera or str(params.get("target_camera", "CAM02"))

        camera_status: dict[str, str] = {}
        dropped_frames: dict[str, list[str]] = {}

        for cam_id in camera_ids:
            src_cam_dir = src_dir / cam_id
            dst_cam_dir = dst_dir / cam_id
            dst_cam_dir.mkdir(parents=True, exist_ok=True)
            png_files = sorted(src_cam_dir.glob("*.png"))

            if corruption == "single_camera_dropout" and cam_id == dropout_cam:
                camera_status[cam_id] = "missing"
                dropped_frames[cam_id] = [p.name for p in png_files]
                for png_path in png_files:
                    with Image.open(png_path) as im:
                        black = np.zeros((im.height, im.width, 3), dtype=np.uint8)
                    Image.fromarray(black).save(dst_cam_dir / png_path.name)
                continue

            if corruption == "single_camera_dropout":
                camera_status[cam_id] = "ok"
                for png_path in png_files:
                    shutil.copy2(png_path, dst_cam_dir / png_path.name)
                continue

            camera_status[cam_id] = "degraded"
            dropped_frames[cam_id] = []
            prev_rgb: np.ndarray | None = None

            for png_path in png_files:
                with Image.open(png_path) as im:
                    rgb = np.asarray(im.convert("RGB"), dtype=np.uint8)

                if corruption == "gaussian_noise":
                    out_rgb = _apply_gaussian_noise(
                        rgb, sigma=float(params.get("sigma", 25.0)), rng=rng
                    )
                elif corruption == "motion_blur":
                    out_rgb = _apply_motion_blur(
                        rgb,
                        kernel_size=int(params.get("kernel_size", 15)),
                        angle_deg=float(params.get("angle_deg", 0.0)),
                    )
                elif corruption in ("frame_drop_10pct", "frame_drop_30pct"):
                    default_p = 0.10 if corruption == "frame_drop_10pct" else 0.30
                    drop_prob = float(params.get("drop_prob", default_p))
                    mode = str(params.get("mode", "black"))
                    if rng.random() < drop_prob:
                        dropped_frames[cam_id].append(png_path.name)
                        if mode == "repeat" and prev_rgb is not None:
                            out_rgb = prev_rgb.copy()
                        else:
                            out_rgb = np.zeros_like(rgb)
                    else:
                        out_rgb = rgb
                else:  # pragma: no cover
                    out_rgb = rgb

                prev_rgb = out_rgb
                Image.fromarray(out_rgb).save(dst_cam_dir / png_path.name)

        degraded_manifest = {
            "source_episode": str(src_dir),
            "scenario_id": scenario_id,
            "degraded_id": degraded_id,
            "degradation_type": "sensor_corruption",
            "corruption": corruption,
            "params": params,
            "camera_status": camera_status,
            "dropped_frames": dropped_frames,
            "blur_estimate": float(params.get("blur_estimate", 0.0)),
        }
        (dst_dir / "degradation_manifest.json").write_text(
            json.dumps(degraded_manifest, indent=2), encoding="utf-8"
        )
        return dst_dir


def main(argv: Sequence[str] | None = None) -> None:
    """CLI entrypoint for counterfactual weather replay or sensor corruption."""
    parser = argparse.ArgumentParser(
        description="Apply counterfactual weather replay or sensor corruption to an episode."
    )
    parser.add_argument(
        "--episode",
        required=True,
        help="Path to clean recorded episode directory (e.g. datasets/carla_raw/dryrun_001).",
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--weather",
        choices=sorted(WEATHER_PRESETS),
        help="CARLA weather preset for deterministic simulation replay.",
    )
    mode.add_argument(
        "--corruption",
        choices=sorted(SENSOR_CORRUPTIONS),
        help="Image-space sensor corruption to apply offline.",
    )
    parser.add_argument(
        "--config",
        default="configs/degradation.yaml",
        help="Path to degradation YAML configuration.",
    )
    parser.add_argument(
        "--rig-config",
        default="configs/carla_rig.yaml",
        help="Path to CARLA rig YAML (required for --weather replay).",
    )
    parser.add_argument(
        "--target-camera",
        default=None,
        help="Camera ID to drop for single_camera_dropout (default from config).",
    )
    parser.add_argument(
        "--output-root",
        default=None,
        help="Optional override for degraded output root directory.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Random seed for stochastic corruptions.",
    )
    args = parser.parse_args(argv)

    deg_cfg = load_degradation_config(args.config)
    if args.weather is not None:
        rig_cfg = load_rig_config(args.rig_config)
        engine = CounterfactualDegradationEngine(deg_cfg, rig_cfg)
        out_dir = engine.replay_with_weather(
            args.episode, args.weather, output_root=args.output_root
        )
    else:
        engine = CounterfactualDegradationEngine(deg_cfg)
        out_dir = engine.apply_sensor_corruption(
            args.episode,
            args.corruption,
            output_root=args.output_root,
            seed=args.seed,
            target_camera=args.target_camera,
        )
    print(f"Degraded twin saved to: {out_dir}")


if __name__ == "__main__":  # pragma: no cover
    main()

"""Modular urban incident & hard-negative scenario generator for CARLA 1.0.

Records synchronized 4-camera episodes together with CARLA's native binary
simulation recorder (`client.start_recorder`) for deterministic weather replays.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from carla_sim.cctv_rig import CarlaCCTVRig, RigConfig, load_rig_config

try:
    import carla  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover - allows offline unit tests without CARLA
    carla = None  # type: ignore[assignment]

PositiveScenarioType = Literal[
    "rear_end_collision",
    "side_impact_collision",
    "pedestrian_hit",
    "stalled_vehicle",
    "occluded_crash",
]
HardNegativeScenarioType = Literal[
    "near_miss",
    "sudden_braking_no_crash",
    "normal_traffic",
]
ScenarioType = Literal[
    "rear_end_collision",
    "side_impact_collision",
    "pedestrian_hit",
    "stalled_vehicle",
    "occluded_crash",
    "near_miss",
    "sudden_braking_no_crash",
    "normal_traffic",
]

POSITIVE_SCENARIOS: frozenset[str] = frozenset(
    {
        "rear_end_collision",
        "side_impact_collision",
        "pedestrian_hit",
        "stalled_vehicle",
        "occluded_crash",
    }
)
HARD_NEGATIVE_SCENARIOS: frozenset[str] = frozenset(
    {
        "near_miss",
        "sudden_braking_no_crash",
        "normal_traffic",
    }
)
ALL_SCENARIOS: frozenset[str] = POSITIVE_SCENARIOS | HARD_NEGATIVE_SCENARIOS


@dataclass(frozen=True)
class ScenarioSpec:
    """Definition for a single scripted CARLA intersection episode."""

    scenario_id: str
    scenario_type: ScenarioType
    duration_seconds: float = 8.0
    seed: int = 42
    intersection_center: tuple[float, float, float] = (-45.0, 20.0, 0.2)
    extra_params: dict[str, Any] = field(default_factory=dict)

    @property
    def is_positive(self) -> bool:
        """Return True for positive incident scenarios, False for hard negatives."""
        return self.scenario_type in POSITIVE_SCENARIOS

    @property
    def label(self) -> int:
        """Return binary ground-truth incident label (1=incident, 0=hard negative)."""
        return 1 if self.is_positive else 0


def _make_transform(
    x: float,
    y: float,
    z: float,
    yaw: float = 0.0,
    carla_mod: Any = None,
) -> Any:
    """Create a CARLA Transform or lightweight dict when running offline."""
    if carla_mod is None:
        return {
            "location": {"x": x, "y": y, "z": z},
            "rotation": {"pitch": 0.0, "yaw": yaw, "roll": 0.0},
        }
    return carla_mod.Transform(
        carla_mod.Location(x=x, y=y, z=z),
        carla_mod.Rotation(pitch=0.0, yaw=yaw, roll=0.0),
    )


def _make_vehicle_control(
    *,
    throttle: float = 0.0,
    brake: float = 0.0,
    steer: float = 0.0,
    hand_brake: bool = False,
    carla_mod: Any = None,
) -> Any:
    """Create a CARLA VehicleControl or dict fallback."""
    if carla_mod is None:
        return {
            "throttle": throttle,
            "brake": brake,
            "steer": steer,
            "hand_brake": hand_brake,
        }
    return carla_mod.VehicleControl(
        throttle=throttle,
        brake=brake,
        steer=steer,
        hand_brake=hand_brake,
    )


def _make_walker_control(
    dx: float,
    dy: float,
    speed: float,
    carla_mod: Any = None,
) -> Any:
    """Create a CARLA WalkerControl or dict fallback."""
    if carla_mod is None:
        return {"direction": [dx, dy, 0.0], "speed": speed}
    return carla_mod.WalkerControl(
        direction=carla_mod.Vector3D(x=dx, y=dy, z=0.0),
        speed=speed,
    )


def _find_blueprint(bp_lib: Any, candidates: Sequence[str]) -> Any:
    """Pick the first available blueprint from `candidates`, falling back to filter."""
    for bp_id in candidates:
        try:
            return bp_lib.find(bp_id)
        except Exception:
            continue
    return bp_lib.find(candidates[0])


class ScenarioGenerator:
    """Generates positive incidents and hard negatives inside the 4-camera junction."""

    def __init__(
        self,
        rig_config: RigConfig,
        *,
        carla_module: Any = None,
        client_factory: Callable[[str, int], Any] | None = None,
    ) -> None:
        self.rig_config = rig_config
        self._carla = carla_module if carla_module is not None else carla
        self._client_factory = client_factory

    def _spawn_scenario_actors(
        self,
        world: Any,
        spec: ScenarioSpec,
    ) -> tuple[list[Any], list[Any], Callable[[int, Any], None]]:
        """Spawn scenario-specific actors and return (all_actors, vehicles, step_cb)."""
        if spec.scenario_type not in ALL_SCENARIOS:
            raise ValueError(
                f"Unknown scenario_type {spec.scenario_type!r}. "
                f"Expected one of {sorted(ALL_SCENARIOS)}."
            )

        cx, cy, cz = spec.intersection_center
        bp_lib = world.get_blueprint_library()
        sedan_bp = _find_blueprint(
            bp_lib, ["vehicle.tesla.model3", "vehicle.audi.a2", "vehicle.lincoln.mkz_2020"]
        )
        van_bp = _find_blueprint(
            bp_lib, ["vehicle.ford.ambulance", "vehicle.volkswagen.t2"]
        )
        truck_bp = _find_blueprint(
            bp_lib, ["vehicle.carlamotors.carlacola", "vehicle.mitsubishi.fusorosa"]
        )
        walker_bp = _find_blueprint(
            bp_lib, ["walker.pedestrian.0001", "walker.pedestrian.0002"]
        )

        actors: list[Any] = []
        vehicles: list[Any] = []
        fps = max(1, self.rig_config.fps)

        if spec.scenario_type == "rear_end_collision":
            lead = world.spawn_actor(sedan_bp, _make_transform(cx - 4.0, cy - 2.0, cz, 0.0, self._carla))
            follower = world.spawn_actor(van_bp, _make_transform(cx - 16.0, cy - 2.0, cz, 0.0, self._carla))
            actors.extend([lead, follower])
            vehicles.extend([lead, follower])

            def step_cb(step_idx: int, _w: Any) -> None:
                if step_idx < int(2.0 * fps):
                    lead.apply_control(_make_vehicle_control(throttle=0.55, carla_mod=self._carla))
                else:
                    lead.apply_control(_make_vehicle_control(brake=1.0, hand_brake=True, carla_mod=self._carla))
                follower.apply_control(_make_vehicle_control(throttle=0.85, carla_mod=self._carla))

        elif spec.scenario_type == "side_impact_collision":
            # Cross-traffic vehicle runs red light into perpendicular vehicle
            red_runner = world.spawn_actor(sedan_bp, _make_transform(cx - 22.0, cy - 2.0, cz, 0.0, self._carla))
            cross_veh = world.spawn_actor(van_bp, _make_transform(cx + 2.0, cy - 20.0, cz, 90.0, self._carla))
            actors.extend([red_runner, cross_veh])
            vehicles.extend([red_runner, cross_veh])

            def step_cb(step_idx: int, _w: Any) -> None:
                red_runner.apply_control(_make_vehicle_control(throttle=0.90, carla_mod=self._carla))
                cross_veh.apply_control(_make_vehicle_control(throttle=0.65, carla_mod=self._carla))

        elif spec.scenario_type == "pedestrian_hit":
            oncoming = world.spawn_actor(sedan_bp, _make_transform(cx - 20.0, cy - 2.0, cz, 0.0, self._carla))
            ped = world.spawn_actor(walker_bp, _make_transform(cx + 2.0, cy - 8.0, cz + 0.3, 90.0, self._carla))
            actors.extend([oncoming, ped])
            vehicles.append(oncoming)

            def step_cb(step_idx: int, _w: Any) -> None:
                oncoming.apply_control(_make_vehicle_control(throttle=0.80, carla_mod=self._carla))
                ped.apply_control(_make_walker_control(0.0, 1.0, speed=2.2, carla_mod=self._carla))

        elif spec.scenario_type == "stalled_vehicle":
            stalled = world.spawn_actor(sedan_bp, _make_transform(cx + 1.0, cy - 2.0, cz, 0.0, self._carla))
            queued_1 = world.spawn_actor(van_bp, _make_transform(cx - 12.0, cy - 2.0, cz, 0.0, self._carla))
            queued_2 = world.spawn_actor(sedan_bp, _make_transform(cx - 22.0, cy - 2.0, cz, 0.0, self._carla))
            actors.extend([stalled, queued_1, queued_2])
            vehicles.extend([stalled, queued_1, queued_2])

            def step_cb(step_idx: int, _w: Any) -> None:
                stalled.apply_control(_make_vehicle_control(brake=1.0, hand_brake=True, carla_mod=self._carla))
                if step_idx < int(1.8 * fps):
                    queued_1.apply_control(_make_vehicle_control(throttle=0.45, carla_mod=self._carla))
                    queued_2.apply_control(_make_vehicle_control(throttle=0.45, carla_mod=self._carla))
                else:
                    queued_1.apply_control(_make_vehicle_control(brake=0.9, carla_mod=self._carla))
                    queued_2.apply_control(_make_vehicle_control(brake=0.9, carla_mod=self._carla))

        elif spec.scenario_type == "occluded_crash":
            # Large BoxTruck/CarlaCola parked between CAM01/CAM02 and the impact zone
            occluder = world.spawn_actor(truck_bp, _make_transform(cx - 2.0, cy + 5.5, cz, 0.0, self._carla))
            lead = world.spawn_actor(sedan_bp, _make_transform(cx + 2.0, cy - 2.0, cz, 0.0, self._carla))
            follower = world.spawn_actor(sedan_bp, _make_transform(cx - 13.0, cy - 2.0, cz, 0.0, self._carla))
            actors.extend([occluder, lead, follower])
            vehicles.extend([occluder, lead, follower])

            def step_cb(step_idx: int, _w: Any) -> None:
                occluder.apply_control(_make_vehicle_control(brake=1.0, hand_brake=True, carla_mod=self._carla))
                lead.apply_control(_make_vehicle_control(brake=1.0, hand_brake=True, carla_mod=self._carla))
                follower.apply_control(_make_vehicle_control(throttle=0.85, carla_mod=self._carla))

        elif spec.scenario_type == "near_miss":
            # High-speed approach followed by emergency braking + swerve, zero contact
            ego = world.spawn_actor(sedan_bp, _make_transform(cx - 22.0, cy - 2.0, cz, 0.0, self._carla))
            cross = world.spawn_actor(van_bp, _make_transform(cx + 2.0, cy - 12.0, cz, 90.0, self._carla))
            actors.extend([ego, cross])
            vehicles.extend([ego, cross])

            def step_cb(step_idx: int, _w: Any) -> None:
                if step_idx < int(1.8 * fps):
                    ego.apply_control(_make_vehicle_control(throttle=0.80, carla_mod=self._carla))
                else:
                    ego.apply_control(_make_vehicle_control(brake=1.0, steer=-0.35, carla_mod=self._carla))
                cross.apply_control(_make_vehicle_control(throttle=0.45, carla_mod=self._carla))

        elif spec.scenario_type == "sudden_braking_no_crash":
            veh = world.spawn_actor(sedan_bp, _make_transform(cx - 20.0, cy - 2.0, cz, 0.0, self._carla))
            actors.append(veh)
            vehicles.append(veh)

            def step_cb(step_idx: int, _w: Any) -> None:
                if step_idx < int(2.0 * fps):
                    veh.apply_control(_make_vehicle_control(throttle=0.70, carla_mod=self._carla))
                else:
                    veh.apply_control(_make_vehicle_control(brake=1.0, carla_mod=self._carla))

        else:  # normal_traffic
            v1 = world.spawn_actor(sedan_bp, _make_transform(cx - 22.0, cy - 2.0, cz, 0.0, self._carla))
            v2 = world.spawn_actor(van_bp, _make_transform(cx + 22.0, cy + 2.0, cz, 180.0, self._carla))
            v3 = world.spawn_actor(sedan_bp, _make_transform(cx + 2.0, cy - 22.0, cz, 90.0, self._carla))
            actors.extend([v1, v2, v3])
            vehicles.extend([v1, v2, v3])

            def step_cb(step_idx: int, _w: Any) -> None:
                for veh in vehicles:
                    veh.apply_control(_make_vehicle_control(throttle=0.40, carla_mod=self._carla))

        return actors, vehicles, step_cb

    def run_scenario(
        self,
        spec: ScenarioSpec,
        *,
        output_root: str | Path | None = None,
        load_configured_map: bool = True,
    ) -> Path:
        """Execute a scripted scenario, record CARLA binary log, and export episode data."""
        rig = CarlaCCTVRig(
            self.rig_config,
            carla_module=self._carla,
            client_factory=self._client_factory,
        )
        root = Path(output_root or self.rig_config.output_root)
        episode_dir = root / spec.scenario_id
        episode_dir.mkdir(parents=True, exist_ok=True)
        recorder_path = (episode_dir / "simulation_recorder.log").resolve()

        num_frames = max(1, int(round(spec.duration_seconds * self.rig_config.fps)))
        spawned_actors: list[Any] = []
        recorder_started = False

        try:
            world = rig.connect(load_configured_map=load_configured_map)
            if hasattr(rig.client, "start_recorder"):
                rig.client.start_recorder(str(recorder_path), True)
                recorder_started = True

            spawned_actors, vehicles, step_cb = self._spawn_scenario_actors(world, spec)
            rig.record_episode(
                spec.scenario_id,
                num_frames=num_frames,
                collision_vehicles=vehicles,
                step_callback=step_cb,
                output_root=root,
                load_configured_map=load_configured_map,
            )
        finally:
            if recorder_started and rig.client is not None and hasattr(rig.client, "stop_recorder"):
                try:
                    rig.client.stop_recorder()
                except Exception:
                    pass
            for actor in spawned_actors:
                try:
                    if hasattr(actor, "destroy"):
                        actor.destroy()
                except Exception:
                    pass
            rig.cleanup()

        manifest = {
            "scenario_id": spec.scenario_id,
            "scenario_type": spec.scenario_type,
            "label": spec.label,
            "is_positive": spec.is_positive,
            "is_hard_negative": not spec.is_positive,
            "duration_seconds": spec.duration_seconds,
            "num_frames": num_frames,
            "seed": spec.seed,
            "weather_preset": "clear_noon",
            "recorder_log_path": str(recorder_path),
        }
        (episode_dir / "scenario_manifest.json").write_text(
            json.dumps(manifest, indent=2), encoding="utf-8"
        )
        return episode_dir

    def generate_suite(
        self,
        specs: Sequence[ScenarioSpec],
        *,
        output_root: str | Path | None = None,
        load_configured_map: bool = True,
    ) -> list[Path]:
        """Run a sequence of positive and hard-negative scenarios."""
        return [
            self.run_scenario(
                spec,
                output_root=output_root,
                load_configured_map=load_configured_map,
            )
            for spec in specs
        ]


def main(argv: Sequence[str] | None = None) -> None:
    """CLI entrypoint for running a CARLA 1.0 scripted CCTV episode."""
    parser = argparse.ArgumentParser(
        description="Run a CARLA 1.0 4-camera intersection scenario capture."
    )
    parser.add_argument(
        "--scenario",
        required=True,
        choices=sorted(ALL_SCENARIOS),
        help="Scenario type to execute.",
    )
    parser.add_argument(
        "--scenario-id",
        default="dryrun_001",
        help="Output episode directory identifier under datasets/carla_raw/.",
    )
    parser.add_argument(
        "--duration",
        type=float,
        default=5.0,
        help="Episode duration in seconds (default: 5.0).",
    )
    parser.add_argument(
        "--config",
        default="configs/carla_rig.yaml",
        help="Path to CARLA rig YAML configuration.",
    )
    parser.add_argument(
        "--output-root",
        default=None,
        help="Optional override for output root directory.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed recorded in scenario_manifest.json.",
    )
    args = parser.parse_args(argv)

    rig_cfg = load_rig_config(args.config)
    generator = ScenarioGenerator(rig_cfg)
    spec = ScenarioSpec(
        scenario_id=args.scenario_id,
        scenario_type=args.scenario,  # type: ignore[arg-type]
        duration_seconds=args.duration,
        seed=args.seed,
    )
    out_dir = generator.run_scenario(spec, output_root=args.output_root)
    print(f"Recorded episode saved to: {out_dir}")


if __name__ == "__main__":  # pragma: no cover
    main()

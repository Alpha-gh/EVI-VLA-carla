"""Modular urban incident & hard-negative scenario generator for CARLA 1.0.

Records synchronized 4-camera episodes together with CARLA's native binary
simulation recorder (`client.start_recorder`) for deterministic weather replays.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import socket
import subprocess
import time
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


def _is_four_wheeled(bp: Any) -> bool:
    """Return True if blueprint has 4 wheels (or lacks wheel metadata in mocks)."""
    if hasattr(bp, "has_attribute") and bp.has_attribute("number_of_wheels"):
        try:
            return int(bp.get_attribute("number_of_wheels").as_int()) == 4
        except Exception:
            return True
    return True


def _find_blueprint(
    bp_lib: Any,
    candidates: Sequence[str],
    *,
    fallback_filter: str = "vehicle.*",
    require_four_wheels: bool = False,
) -> Any:
    """Safely resolve a blueprint from `candidates` via `filter()`, with fallback.

    Supports exact blueprint IDs as well as wildcard patterns (e.g., `*ambulance*`).
    Never calls `bp_lib.find(...)` directly on unverified candidate IDs.
    """
    for pattern in candidates:
        matches: list[Any] = []
        if hasattr(bp_lib, "filter"):
            try:
                matches = list(bp_lib.filter(pattern))
            except Exception:
                matches = []
        elif hasattr(bp_lib, "find") and "*" not in pattern:
            try:
                matches = [bp_lib.find(pattern)]
            except Exception:
                matches = []

        if require_four_wheels:
            four_wheel_matches = [bp for bp in matches if _is_four_wheeled(bp)]
            if four_wheel_matches:
                return four_wheel_matches[0]
        elif matches:
            return matches[0]

    # Fall back to broad library filter so missing specific IDs never crash a scenario.
    fallback_matches: list[Any] = []
    if hasattr(bp_lib, "filter"):
        try:
            fallback_matches = list(bp_lib.filter(fallback_filter))
        except Exception:
            fallback_matches = []

    if require_four_wheels and fallback_matches:
        four_wheel_fallback = [bp for bp in fallback_matches if _is_four_wheeled(bp)]
        if four_wheel_fallback:
            return four_wheel_fallback[0]

    if fallback_matches:
        return fallback_matches[0]

    raise RuntimeError(
        f"No blueprints matched candidates {list(candidates)} or fallback filter {fallback_filter!r}."
    )


def _extract_tf_coords(transform: Any) -> tuple[float, float, float, float, float, float]:
    """Extract (x, y, z, pitch, yaw, roll) from a CARLA Transform or dict."""
    if isinstance(transform, dict):
        loc = transform["location"]
        rot = transform["rotation"]
        return (
            float(loc["x"]),
            float(loc["y"]),
            float(loc["z"]),
            float(rot["pitch"]),
            float(rot["yaw"]),
            float(rot["roll"]),
        )
    return (
        float(transform.location.x),
        float(transform.location.y),
        float(transform.location.z),
        float(transform.rotation.pitch),
        float(transform.rotation.yaw),
        float(transform.rotation.roll),
    )


def _offset_transform(
    base_transform: Any,
    dx: float,
    dy: float,
    dz: float,
    carla_mod: Any,
) -> Any:
    """Create a shifted Transform preserving orientation."""
    x, y, z, pitch, yaw, roll = _extract_tf_coords(base_transform)
    if carla_mod is None:
        return {
            "location": {"x": x + dx, "y": y + dy, "z": z + dz},
            "rotation": {"pitch": pitch, "yaw": yaw, "roll": roll},
        }
    return carla_mod.Transform(
        carla_mod.Location(x=x + dx, y=y + dy, z=z + dz),
        carla_mod.Rotation(pitch=pitch, yaw=yaw, roll=roll),
    )


def _cleanup_existing_actors(world: Any) -> int:
    """Destroy lingering vehicle, walker, and sensor actors and tick once to clear bounds."""
    destroyed = 0
    for actor in list(world.get_actors()):
        type_id = str(getattr(actor, "type_id", "")).lower()
        if not (
            type_id.startswith("vehicle.")
            or type_id.startswith("walker.")
            or type_id.startswith("sensor.")
        ):
            continue
        try:
            if type_id.startswith("sensor.") and hasattr(actor, "stop"):
                actor.stop()
        except Exception:
            pass
        try:
            if hasattr(actor, "destroy"):
                actor.destroy()
                destroyed += 1
        except Exception:
            pass
    if destroyed > 0 and hasattr(world, "tick"):
        try:
            world.tick()
        except Exception:
            pass
    return destroyed


def _safe_spawn_actor(
    world: Any,
    bp: Any,
    base_transform: Any,
    carla_mod: Any = None,
    *,
    max_retries: int = 6,
) -> Any:
    """Spawn an actor with `try_spawn_actor`, jittering/snapping on collision."""
    if not hasattr(world, "try_spawn_actor"):
        return world.spawn_actor(bp, base_transform)

    actor = world.try_spawn_actor(bp, base_transform)
    if actor is not None:
        return actor

    rng = random.Random(hash(getattr(bp, "id", "bp")) & 0xFFFFFFFF)
    x, y, z, _, yaw, _ = _extract_tf_coords(base_transform)
    yaw_rad = math.radians(yaw)

    candidate_transforms: list[Any] = []
    # Try nearest drivable waypoint first when available
    if hasattr(world, "get_map") and carla_mod is not None and hasattr(carla_mod, "Location"):
        try:
            world_map = world.get_map()
            if hasattr(world_map, "get_waypoint"):
                wp = world_map.get_waypoint(
                    carla_mod.Location(x=x, y=y, z=z), project_to_road=True
                )
                if wp is not None:
                    wp_tf = wp.transform
                    candidate_transforms.append(
                        _offset_transform(wp_tf, 0.0, 0.0, 0.35, carla_mod)
                    )
        except Exception:
            pass

    # Deterministic along-lane + lateral jitter offsets in [-1.5, +1.5]m with +0.3m z clearance
    preset_offsets = [
        (1.2 * math.cos(yaw_rad), 1.2 * math.sin(yaw_rad), 0.3),
        (-1.2 * math.cos(yaw_rad), -1.2 * math.sin(yaw_rad), 0.3),
        (0.8 * -math.sin(yaw_rad), 0.8 * math.cos(yaw_rad), 0.3),
        (-0.8 * -math.sin(yaw_rad), -0.8 * math.cos(yaw_rad), 0.3),
    ]
    for dx, dy, dz in preset_offsets:
        candidate_transforms.append(_offset_transform(base_transform, dx, dy, dz, carla_mod))

    while len(candidate_transforms) < max(0, max_retries - 1):
        dx = rng.uniform(-1.5, 1.5)
        dy = rng.uniform(-1.5, 1.5)
        candidate_transforms.append(_offset_transform(base_transform, dx, dy, 0.3, carla_mod))

    for tf in candidate_transforms[: max(0, max_retries - 1)]:
        actor = world.try_spawn_actor(bp, tf)
        if actor is not None:
            return actor

    bp_id = getattr(bp, "id", str(bp))
    raise RuntimeError(
        f"Spawn failed because of collision at spawn position for {bp_id!r} "
        f"after {max_retries} attempts near ({x:.2f}, {y:.2f}, {z:.2f})."
    )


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
        bp_cfg = getattr(self.rig_config, "blueprints", {}) or {}
        sedan_candidates = bp_cfg.get(
            "sedans",
            [
                "vehicle.tesla.model3",
                "vehicle.lincoln.mkz",
                "vehicle.dodge.charger",
                "*sedan*",
                "*charger*",
                "*model3*",
            ],
        )
        van_candidates = bp_cfg.get(
            "vans",
            [
                "vehicle.ambulance.ford",
                "vehicle.sprinter.mercedes",
                "*ambulance*",
                "*sprinter*",
                "*van*",
            ],
        )
        truck_candidates = bp_cfg.get(
            "trucks",
            [
                "vehicle.carlacola.actors",
                "vehicle.fuso.mitsubishi",
                "vehicle.firetruck.actors",
                "*carlacola*",
                "*fuso*",
                "*truck*",
            ],
        )
        walker_candidates = bp_cfg.get(
            "walkers",
            [
                "walker.pedestrian.0015",
                "walker.pedestrian.0016",
                "walker.pedestrian.*",
            ],
        )

        sedan_bp = _find_blueprint(
            bp_lib, sedan_candidates, fallback_filter="vehicle.*", require_four_wheels=True
        )
        van_bp = _find_blueprint(
            bp_lib, van_candidates, fallback_filter="vehicle.*", require_four_wheels=True
        )
        truck_bp = _find_blueprint(
            bp_lib, truck_candidates, fallback_filter="vehicle.*", require_four_wheels=True
        )
        walker_bp = _find_blueprint(
            bp_lib, walker_candidates, fallback_filter="walker.pedestrian.*", require_four_wheels=False
        )

        actors: list[Any] = []
        vehicles: list[Any] = []
        fps = max(1, self.rig_config.fps)

        if spec.scenario_type == "rear_end_collision":
            lead = _safe_spawn_actor(world, sedan_bp, _make_transform(cx - 4.0, cy - 2.0, cz, 0.0, self._carla), self._carla)
            follower = _safe_spawn_actor(world, van_bp, _make_transform(cx - 16.0, cy - 2.0, cz, 0.0, self._carla), self._carla)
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
            red_runner = _safe_spawn_actor(world, sedan_bp, _make_transform(cx - 22.0, cy - 2.0, cz, 0.0, self._carla), self._carla)
            cross_veh = _safe_spawn_actor(world, van_bp, _make_transform(cx + 2.0, cy - 20.0, cz, 90.0, self._carla), self._carla)
            actors.extend([red_runner, cross_veh])
            vehicles.extend([red_runner, cross_veh])

            def step_cb(step_idx: int, _w: Any) -> None:
                red_runner.apply_control(_make_vehicle_control(throttle=0.90, carla_mod=self._carla))
                cross_veh.apply_control(_make_vehicle_control(throttle=0.65, carla_mod=self._carla))

        elif spec.scenario_type == "pedestrian_hit":
            oncoming = _safe_spawn_actor(world, sedan_bp, _make_transform(cx - 20.0, cy - 2.0, cz, 0.0, self._carla), self._carla)
            ped = _safe_spawn_actor(world, walker_bp, _make_transform(cx + 2.0, cy - 8.0, cz + 0.3, 90.0, self._carla), self._carla)
            actors.extend([oncoming, ped])
            vehicles.append(oncoming)

            def step_cb(step_idx: int, _w: Any) -> None:
                oncoming.apply_control(_make_vehicle_control(throttle=0.80, carla_mod=self._carla))
                ped.apply_control(_make_walker_control(0.0, 1.0, speed=2.2, carla_mod=self._carla))

        elif spec.scenario_type == "stalled_vehicle":
            stalled = _safe_spawn_actor(world, sedan_bp, _make_transform(cx + 1.0, cy - 2.0, cz, 0.0, self._carla), self._carla)
            queued_1 = _safe_spawn_actor(world, van_bp, _make_transform(cx - 12.0, cy - 2.0, cz, 0.0, self._carla), self._carla)
            queued_2 = _safe_spawn_actor(world, sedan_bp, _make_transform(cx - 22.0, cy - 2.0, cz, 0.0, self._carla), self._carla)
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
            occluder = _safe_spawn_actor(world, truck_bp, _make_transform(cx - 2.0, cy + 5.5, cz, 0.0, self._carla), self._carla)
            lead = _safe_spawn_actor(world, sedan_bp, _make_transform(cx + 2.0, cy - 2.0, cz, 0.0, self._carla), self._carla)
            follower = _safe_spawn_actor(world, sedan_bp, _make_transform(cx - 13.0, cy - 2.0, cz, 0.0, self._carla), self._carla)
            actors.extend([occluder, lead, follower])
            vehicles.extend([occluder, lead, follower])

            def step_cb(step_idx: int, _w: Any) -> None:
                occluder.apply_control(_make_vehicle_control(brake=1.0, hand_brake=True, carla_mod=self._carla))
                lead.apply_control(_make_vehicle_control(brake=1.0, hand_brake=True, carla_mod=self._carla))
                follower.apply_control(_make_vehicle_control(throttle=0.85, carla_mod=self._carla))

        elif spec.scenario_type == "near_miss":
            # High-speed approach followed by emergency braking + swerve, zero contact
            ego = _safe_spawn_actor(world, sedan_bp, _make_transform(cx - 22.0, cy - 2.0, cz, 0.0, self._carla), self._carla)
            cross = _safe_spawn_actor(world, van_bp, _make_transform(cx + 2.0, cy - 12.0, cz, 90.0, self._carla), self._carla)
            actors.extend([ego, cross])
            vehicles.extend([ego, cross])

            def step_cb(step_idx: int, _w: Any) -> None:
                if step_idx < int(1.8 * fps):
                    ego.apply_control(_make_vehicle_control(throttle=0.80, carla_mod=self._carla))
                else:
                    ego.apply_control(_make_vehicle_control(brake=1.0, steer=-0.35, carla_mod=self._carla))
                cross.apply_control(_make_vehicle_control(throttle=0.45, carla_mod=self._carla))

        elif spec.scenario_type == "sudden_braking_no_crash":
            veh = _safe_spawn_actor(world, sedan_bp, _make_transform(cx - 20.0, cy - 2.0, cz, 0.0, self._carla), self._carla)
            actors.append(veh)
            vehicles.append(veh)

            def step_cb(step_idx: int, _w: Any) -> None:
                if step_idx < int(2.0 * fps):
                    veh.apply_control(_make_vehicle_control(throttle=0.70, carla_mod=self._carla))
                else:
                    veh.apply_control(_make_vehicle_control(brake=1.0, carla_mod=self._carla))

        else:  # normal_traffic
            v1 = _safe_spawn_actor(world, sedan_bp, _make_transform(cx - 22.0, cy - 2.0, cz, 0.0, self._carla), self._carla)
            v2 = _safe_spawn_actor(world, van_bp, _make_transform(cx + 22.0, cy + 2.0, cz, 180.0, self._carla), self._carla)
            v3 = _safe_spawn_actor(world, sedan_bp, _make_transform(cx + 2.0, cy - 22.0, cz, 90.0, self._carla), self._carla)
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
            _cleanup_existing_actors(world)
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


def wait_for_carla_port(
    host: str,
    port: int,
    *,
    timeout_seconds: float = 90.0,
    poll_interval: float = 0.5,
    process: subprocess.Popen[bytes] | None = None,
) -> None:
    """Wait until CARLA RPC TCP port accepts connections or raise TimeoutError."""
    deadline = time.monotonic() + timeout_seconds
    while time.monotonic() < deadline:
        if process is not None and process.poll() is not None:
            raise RuntimeError(
                f"CarlaUnreal.exe exited prematurely with code {process.returncode} "
                f"before opening {host}:{port}."
            )
        try:
            with socket.create_connection((host, port), timeout=1.0):
                return
        except OSError:
            time.sleep(poll_interval)
    raise TimeoutError(
        f"Timed out after {timeout_seconds:.1f}s waiting for CARLA server on {host}:{port}."
    )


def resolve_carla_executable(carla_path: str | Path) -> Path:
    """Resolve `CarlaUnreal.exe` (or any `Carla*.exe`) from a file or root folder."""
    candidate = Path(carla_path)
    if candidate.is_file():
        return candidate
    if candidate.is_dir():
        preferred = candidate / "CarlaUnreal.exe"
        if preferred.is_file():
            return preferred
        matches = sorted(candidate.glob("Carla*.exe"))
        if matches:
            return matches[0]
    raise FileNotFoundError(
        f"No CarlaUnreal.exe or Carla*.exe found in: {candidate}"
    )


def launch_carla_server(
    carla_exe: str | Path,
    host: str = "localhost",
    port: int = 2000,
    *,
    timeout_seconds: float = 90.0,
) -> subprocess.Popen[bytes]:
    """Launch `CarlaUnreal.exe -RenderOffScreen` and wait until `port` responds."""
    exe_path = resolve_carla_executable(carla_exe)

    cmd = [str(exe_path), "-RenderOffScreen"]
    if port != 2000:
        cmd.append(f"-carla-rpc-port={port}")

    proc = subprocess.Popen(
        cmd,
        cwd=str(exe_path.parent),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        wait_for_carla_port(host, port, timeout_seconds=timeout_seconds, process=proc)
    except Exception:
        stop_carla_server(proc)
        raise
    return proc


def stop_carla_server(proc: subprocess.Popen[bytes] | None) -> None:
    """Cleanly terminate a background `CarlaUnreal.exe` subprocess."""
    if proc is None or proc.poll() is not None:
        return
    proc.terminate()
    try:
        proc.wait(timeout=10.0)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=5.0)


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
    parser.add_argument(
        "--carla-exe",
        default=None,
        help=(
            "Optional path to CarlaUnreal.exe to launch in -RenderOffScreen mode "
            "before running the scenario and terminate on exit."
        ),
    )
    parser.add_argument(
        "--auto-launch",
        action="store_true",
        help=(
            "Auto-launch CarlaUnreal.exe -RenderOffScreen using `carla_root` from "
            "configs/carla_rig.yaml (or --carla-exe) and terminate it on exit."
        ),
    )
    parser.add_argument(
        "--launch-timeout",
        type=float,
        default=90.0,
        help="Seconds to wait for auto-launched CARLA port to respond (default: 90.0).",
    )
    args = parser.parse_args(argv)

    rig_cfg = load_rig_config(args.config)
    exe_to_launch: str | None = args.carla_exe
    if exe_to_launch is None and args.auto_launch:
        if not rig_cfg.carla_root:
            raise RuntimeError(
                "--auto-launch requires `carla_root` in configs/carla_rig.yaml or --carla-exe."
            )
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

        generator = ScenarioGenerator(rig_cfg)
        spec = ScenarioSpec(
            scenario_id=args.scenario_id,
            scenario_type=args.scenario,  # type: ignore[arg-type]
            duration_seconds=args.duration,
            seed=args.seed,
        )
        out_dir = generator.run_scenario(spec, output_root=args.output_root)
        print(f"Recorded episode saved to: {out_dir}")
    finally:
        stop_carla_server(server_proc)


if __name__ == "__main__":  # pragma: no cover
    main()

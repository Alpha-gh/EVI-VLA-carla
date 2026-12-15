"""Synchronous 4-camera CCTV rig and ground-truth exporter for CARLA 1.0 (UE 5.8)."""

from __future__ import annotations

import json
import queue
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from PIL import Image

from carla_sim.bbox_utils import (
    CollisionEventLogger,
    build_world_to_camera_matrix,
    compute_camera_intrinsics,
    project_actors_to_camera,
)

try:
    import carla  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover - allows offline unit tests without CARLA wheel
    carla = None  # type: ignore[assignment]


@dataclass(frozen=True)
class CameraSpec:
    """Configuration for a single pole-mounted RGB CCTV camera."""

    camera_id: str
    location: dict[str, float]
    rotation: dict[str, float]
    image_width: int = 1280
    image_height: int = 720
    fov: float = 90.0
    sensor_tick: float = 0.1
    blueprint: str = "sensor.camera.rgb"


@dataclass(frozen=True)
class RigConfig:
    """Top-level configuration parsed from `configs/carla_rig.yaml`."""

    carla_root: str = ""
    host: str = "localhost"
    port: int = 2000
    timeout_seconds: float = 30.0
    traffic_manager_port: int = 8000
    map_name: str = "Town10HD_Opt"
    synchronous_mode: bool = True
    no_rendering_mode: bool = False
    fps: int = 10
    fixed_delta_seconds: float = 0.1
    warmup_ticks: int = 5
    max_distance_m: float = 60.0
    min_bbox_area_px: float = 16.0
    occlusion_threshold: float = 0.50
    output_root: str = "datasets/carla_raw"
    cameras: list[CameraSpec] = field(default_factory=list)
    blueprints: dict[str, list[str]] = field(default_factory=dict)


def load_rig_config(config_path: str | Path = "configs/carla_rig.yaml") -> RigConfig:
    """Load and validate CARLA CCTV rig configuration from a YAML file."""
    path = Path(config_path)
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}

    conn = raw.get("connection", {})
    world = raw.get("world", {})
    proj = raw.get("projection", {})
    output = raw.get("output", {})
    defaults = raw.get("camera_defaults", {})

    cameras: list[CameraSpec] = []
    for cam in raw.get("cameras", []):
        cameras.append(
            CameraSpec(
                camera_id=str(cam["camera_id"]),
                location={k: float(v) for k, v in cam["location"].items()},
                rotation={k: float(v) for k, v in cam["rotation"].items()},
                image_width=int(cam.get("image_width", defaults.get("image_width", 1280))),
                image_height=int(cam.get("image_height", defaults.get("image_height", 720))),
                fov=float(cam.get("fov", defaults.get("fov", 90.0))),
                sensor_tick=float(cam.get("sensor_tick", defaults.get("sensor_tick", 0.1))),
                blueprint=str(cam.get("blueprint", defaults.get("blueprint", "sensor.camera.rgb"))),
            )
        )

    return RigConfig(
        carla_root=str(raw.get("carla_root", "")),
        host=str(conn.get("host", "localhost")),
        port=int(conn.get("port", 2000)),
        timeout_seconds=float(conn.get("timeout_seconds", 30.0)),
        traffic_manager_port=int(conn.get("traffic_manager_port", 8000)),
        map_name=str(world.get("map_name", "Town10HD_Opt")),
        synchronous_mode=bool(world.get("synchronous_mode", True)),
        no_rendering_mode=bool(world.get("no_rendering_mode", False)),
        fps=int(world.get("fps", 10)),
        fixed_delta_seconds=float(world.get("fixed_delta_seconds", 0.1)),
        warmup_ticks=int(world.get("warmup_ticks", 5)),
        max_distance_m=float(proj.get("max_distance_m", 60.0)),
        min_bbox_area_px=float(proj.get("min_bbox_area_px", 16.0)),
        occlusion_threshold=float(proj.get("occlusion_threshold", 0.50)),
        output_root=str(output.get("root_dir", "datasets/carla_raw")),
        cameras=cameras,
        blueprints={
            str(k): [str(item) for item in v]
            for k, v in raw.get("blueprints", {}).items()
        },
    )


def _to_carla_transform(spec: CameraSpec, carla_mod: Any) -> Any:
    """Construct a CARLA Transform (or dict fallback when carla is mocked)."""
    if carla_mod is None:
        return {"location": spec.location, "rotation": spec.rotation}
    return carla_mod.Transform(
        carla_mod.Location(
            x=spec.location["x"],
            y=spec.location["y"],
            z=spec.location["z"],
        ),
        carla_mod.Rotation(
            pitch=spec.rotation["pitch"],
            yaw=spec.rotation["yaw"],
            roll=spec.rotation["roll"],
        ),
    )


def _image_to_rgb_array(image: Any) -> np.ndarray:
    """Convert a CARLA BGRA Image (or mock array-like) to an (H, W, 3) uint8 RGB array."""
    height = int(image.height)
    width = int(image.width)
    raw = np.frombuffer(image.raw_data, dtype=np.uint8)
    bgra = raw.reshape((height, width, 4))
    return bgra[:, :, [2, 1, 0]].copy()


class CarlaCCTVRig:
    """Manages synchronous CARLA 1.0 world, 4-corner RGB rig, and ground-truth export."""

    def __init__(
        self,
        config: RigConfig,
        *,
        carla_module: Any = None,
        client_factory: Callable[[str, int], Any] | None = None,
    ) -> None:
        self.config = config
        self._carla = carla_module if carla_module is not None else carla
        self._client_factory = client_factory

        self.client: Any = None
        self.world: Any = None
        self.traffic_manager: Any = None
        self._original_settings: Any = None

        self._camera_sensors: dict[str, Any] = {}
        self._camera_queues: dict[str, queue.Queue[Any]] = {}
        self._camera_transforms: dict[str, Any] = {}
        self._collision_sensors: list[Any] = []
        self._spawned_actors: list[Any] = []
        self.collision_logger = CollisionEventLogger()

    def connect(self, *, load_configured_map: bool = True) -> Any:
        """Connect to CARLA server, optionally load map, and enable 10 FPS sync mode."""
        if self._client_factory is not None:
            self.client = self._client_factory(self.config.host, self.config.port)
        elif self._carla is not None:
            self.client = self._carla.Client(self.config.host, self.config.port)
        else:
            py_tag = f"cp{sys.version_info.major}{sys.version_info.minor}"
            whl_hint = (
                f"{Path(self.config.carla_root) / 'PythonAPI' / 'carla' / 'dist' / f'carla-1.0-{py_tag}-{py_tag}-win_amd64.whl'}"
                if self.config.carla_root
                else f"<CARLA_ROOT>/PythonAPI/carla/dist/carla-1.0-{py_tag}-{py_tag}-win_amd64.whl"
            )
            raise RuntimeError(
                "The `carla` Python package is missing from the active Python environment "
                f"({sys.executable}). Install the matching CARLA 1.0 wheel with:\n"
                f"  {Path(sys.executable).with_name('pip.exe')} install \"{whl_hint}\""
            )

        self.client.set_timeout(self.config.timeout_seconds)
        try:
            self.world = self.client.get_world()
        except Exception as exc:
            exe_hint = (
                str(Path(self.config.carla_root) / "CarlaUnreal.exe")
                if self.config.carla_root
                else "CarlaUnreal.exe"
            )
            raise RuntimeError(
                f"CARLA server (CarlaUnreal.exe) is not responding on "
                f"{self.config.host}:{self.config.port}. Start `{exe_hint}` first "
                f"(or pass `--auto-launch` / `--carla-exe` to scenario_generator). "
                f"Underlying error: {exc}"
            ) from exc

        if load_configured_map:
            current_map = self.world.get_map().name
            if not current_map.endswith(self.config.map_name):
                self.world = self.client.load_world(self.config.map_name)

        if self._original_settings is None:
            self._original_settings = self.world.get_settings()
        settings = self.world.get_settings()
        settings.synchronous_mode = self.config.synchronous_mode
        settings.fixed_delta_seconds = self.config.fixed_delta_seconds
        if hasattr(settings, "no_rendering_mode"):
            settings.no_rendering_mode = self.config.no_rendering_mode
        self.world.apply_settings(settings)

        self.traffic_manager = self.client.get_trafficmanager(
            self.config.traffic_manager_port
        )
        self.traffic_manager.set_synchronous_mode(self.config.synchronous_mode)
        return self.world

    def spawn_cameras(self) -> dict[str, Any]:
        """Spawn the 4 fixed pole-mounted RGB cameras and bind per-camera queues."""
        if self.world is None:
            raise RuntimeError("Call connect() before spawn_cameras().")

        bp_library = self.world.get_blueprint_library()
        for spec in self.config.cameras:
            bp = bp_library.find(spec.blueprint)
            bp.set_attribute("image_size_x", str(spec.image_width))
            bp.set_attribute("image_size_y", str(spec.image_height))
            bp.set_attribute("fov", str(spec.fov))
            bp.set_attribute("sensor_tick", str(spec.sensor_tick))

            transform = _to_carla_transform(spec, self._carla)
            sensor = self.world.spawn_actor(bp, transform)
            cam_queue: queue.Queue[Any] = queue.Queue()
            sensor.listen(cam_queue.put)

            self._camera_sensors[spec.camera_id] = sensor
            self._camera_queues[spec.camera_id] = cam_queue
            self._camera_transforms[spec.camera_id] = sensor.get_transform()
        return dict(self._camera_sensors)

    def warmup_cameras(self, warmup_ticks: int | None = None) -> None:
        """Advance synchronous ticks and drain camera queues to initialize UE5 render targets."""
        if self.world is None:
            raise RuntimeError("Call connect() before warmup_cameras().")
        ticks = self.config.warmup_ticks if warmup_ticks is None else int(warmup_ticks)
        if ticks <= 0:
            return

        for _ in range(ticks):
            self.world.tick()
            for cam_queue in self._camera_queues.values():
                while True:
                    try:
                        cam_queue.get_nowait()
                    except queue.Empty:
                        break

    def attach_collision_sensors(self, vehicles: Sequence[Any]) -> list[Any]:
        """Attach `sensor.other.collision` to each scenario vehicle for GT event logging."""
        if self.world is None:
            raise RuntimeError("Call connect() before attach_collision_sensors().")

        bp_library = self.world.get_blueprint_library()
        col_bp = bp_library.find("sensor.other.collision")
        origin = _to_carla_transform(
            CameraSpec("origin", {"x": 0.0, "y": 0.0, "z": 0.0}, {"pitch": 0.0, "yaw": 0.0, "roll": 0.0}),
            self._carla,
        )

        attached: list[Any] = []
        for vehicle in vehicles:
            sensor = self.world.spawn_actor(col_bp, origin, attach_to=vehicle)
            sensor.listen(self.collision_logger.record_event)
            self._collision_sensors.append(sensor)
            attached.append(sensor)
        return attached

    def _pull_synchronized_frames(
        self,
        expected_frame: int,
        timeout_seconds: float = 5.0,
    ) -> dict[str, Any]:
        """Pull one image per camera and verify identical frame numbers across all views."""
        images: dict[str, Any] = {}
        for cam_id, cam_queue in self._camera_queues.items():
            while True:
                try:
                    img = cam_queue.get(timeout=timeout_seconds)
                except queue.Empty as exc:
                    raise TimeoutError(
                        f"Timed out waiting for frame {expected_frame} from {cam_id}."
                    ) from exc
                img_frame = int(img.frame)
                if img_frame < expected_frame:
                    # Drain any stale pre-tick frame still sitting in the queue.
                    continue
                if img_frame > expected_frame:
                    raise RuntimeError(
                        f"Frame desync on {cam_id}: expected {expected_frame}, got {img_frame}."
                    )
                images[cam_id] = img
                break

        frame_ids = {int(img.frame) for img in images.values()}
        if len(frame_ids) != 1 or expected_frame not in frame_ids:
            raise RuntimeError(f"Camera frame mismatch across views: {frame_ids}.")
        return images

    def _build_cameras_metadata(self) -> dict[str, Any]:
        """Serialize intrinsics, extrinsics, and pose metadata for all rig cameras."""
        metadata: dict[str, Any] = {}
        for spec in self.config.cameras:
            transform = self._camera_transforms.get(
                spec.camera_id, _to_carla_transform(spec, self._carla)
            )
            k_mat = compute_camera_intrinsics(spec.image_width, spec.image_height, spec.fov)
            w2c = build_world_to_camera_matrix(transform)
            metadata[spec.camera_id] = {
                "camera_id": spec.camera_id,
                "image_width": spec.image_width,
                "image_height": spec.image_height,
                "fov": spec.fov,
                "location": spec.location,
                "rotation": spec.rotation,
                "intrinsics_K": np.round(k_mat, 6).tolist(),
                "world_to_camera": np.round(w2c, 6).tolist(),
            }
        return metadata

    def record_episode(
        self,
        scenario_id: str,
        num_frames: int,
        *,
        collision_vehicles: Sequence[Any] | None = None,
        step_callback: Callable[[int, Any], None] | None = None,
        output_root: str | Path | None = None,
        load_configured_map: bool = True,
    ) -> Path:
        """Run a synchronized recording episode with guaranteed `try...finally` cleanup."""
        episode_dir = Path(output_root or self.config.output_root) / scenario_id
        for spec in self.config.cameras:
            (episode_dir / spec.camera_id).mkdir(parents=True, exist_ok=True)

        gt_boxes: list[dict[str, Any]] = []
        timestamps: list[float] = []

        try:
            if self.world is None:
                self.connect(load_configured_map=load_configured_map)
            if collision_vehicles:
                self.attach_collision_sensors(collision_vehicles)
            self.spawn_cameras()
            self.warmup_cameras()

            for step_idx in range(num_frames):
                if step_callback is not None:
                    step_callback(step_idx, self.world)

                tick_frame = int(self.world.tick())
                images = self._pull_synchronized_frames(
                    tick_frame, timeout_seconds=self.config.timeout_seconds
                )

                snapshot = self.world.get_snapshot()
                sim_time = float(snapshot.timestamp.elapsed_seconds)
                timestamps.append(sim_time)

                actors = list(self.world.get_actors())
                frame_boxes: dict[str, list[dict[str, Any]]] = {}

                for spec in self.config.cameras:
                    img = images[spec.camera_id]
                    rgb = _image_to_rgb_array(img)
                    png_path = episode_dir / spec.camera_id / f"{tick_frame:06d}.png"
                    Image.fromarray(rgb).save(png_path)

                    projected = project_actors_to_camera(
                        actors,
                        self._camera_transforms[spec.camera_id],
                        spec.image_width,
                        spec.image_height,
                        spec.fov,
                        max_distance_m=self.config.max_distance_m,
                        min_area_px=self.config.min_bbox_area_px,
                        occlusion_threshold=self.config.occlusion_threshold,
                    )
                    frame_boxes[spec.camera_id] = [box.to_dict() for box in projected]

                gt_boxes.append(
                    {
                        "step": step_idx,
                        "frame": tick_frame,
                        "timestamp": round(sim_time, 4),
                        "cameras": frame_boxes,
                    }
                )
        finally:
            self.cleanup()

        # Persist episode metadata and ground-truth artifacts.
        cameras_path = episode_dir / "cameras.json"
        cameras_path.write_text(
            json.dumps(self._build_cameras_metadata(), indent=2), encoding="utf-8"
        )
        (episode_dir / "gt_boxes.json").write_text(
            json.dumps(gt_boxes, indent=2), encoding="utf-8"
        )
        self.collision_logger.save(episode_dir / "gt_events.json")
        metadata = {
            "scenario_id": scenario_id,
            "map_name": self.config.map_name,
            "fps": self.config.fps,
            "fixed_delta_seconds": self.config.fixed_delta_seconds,
            "num_frames_recorded": len(gt_boxes),
            "camera_ids": [spec.camera_id for spec in self.config.cameras],
            "start_timestamp": round(timestamps[0], 4) if timestamps else None,
            "end_timestamp": round(timestamps[-1], 4) if timestamps else None,
        }
        (episode_dir / "metadata.json").write_text(
            json.dumps(metadata, indent=2), encoding="utf-8"
        )
        return episode_dir

    def cleanup(self) -> None:
        """Restore asynchronous world mode and destroy all spawned sensors and actors."""
        for sensor in list(self._camera_sensors.values()) + self._collision_sensors:
            try:
                if hasattr(sensor, "stop"):
                    sensor.stop()
            except Exception:
                pass
            try:
                if hasattr(sensor, "destroy"):
                    sensor.destroy()
            except Exception:
                pass
        self._camera_sensors.clear()
        self._collision_sensors.clear()
        self._camera_queues.clear()

        for actor in self._spawned_actors:
            try:
                if hasattr(actor, "destroy"):
                    actor.destroy()
            except Exception:
                pass
        self._spawned_actors.clear()

        if self.traffic_manager is not None:
            try:
                self.traffic_manager.set_synchronous_mode(False)
            except Exception:
                pass

        if self.world is not None:
            try:
                settings = self._original_settings or self.world.get_settings()
                settings.synchronous_mode = False
                self.world.apply_settings(settings)
            except Exception:
                pass

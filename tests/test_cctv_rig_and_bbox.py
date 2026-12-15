"""Unit tests for Task 2: CARLA 1.0 4-camera CCTV rig, 3D-to-2D projection, and GT export."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from carla_sim.bbox_utils import (
    CollisionEventLogger,
    compute_camera_intrinsics,
    project_actors_to_camera,
)
from carla_sim.cctv_rig import CarlaCCTVRig, load_rig_config


@dataclass
class _Vec3:
    x: float
    y: float
    z: float


@dataclass
class _Rot:
    pitch: float
    yaw: float
    roll: float


@dataclass
class _Transform:
    location: _Vec3
    rotation: _Rot


@dataclass
class _BBox:
    location: _Vec3
    extent: _Vec3


class _MockActor:
    def __init__(
        self,
        actor_id: int,
        type_id: str,
        transform: _Transform,
        extent: _Vec3 | None = None,
    ) -> None:
        self.id = actor_id
        self.type_id = type_id
        self._transform = transform
        self.is_alive = True
        self.bounding_box = _BBox(
            location=_Vec3(0.0, 0.0, 0.9),
            extent=extent or _Vec3(2.2, 1.0, 0.8),
        )

    def get_transform(self) -> _Transform:
        return self._transform


class _MockImage:
    def __init__(self, frame: int, width: int, height: int, color_b: int = 40) -> None:
        self.frame = frame
        self.width = width
        self.height = height
        arr = np.zeros((height, width, 4), dtype=np.uint8)
        arr[:, :, 0] = color_b
        arr[:, :, 1] = 120
        arr[:, :, 2] = 200
        arr[:, :, 3] = 255
        self.raw_data = arr.tobytes()


class _MockSensor:
    def __init__(self, blueprint_id: str, transform: _Transform, attach_to: Any = None) -> None:
        self.blueprint_id = blueprint_id
        self._transform = transform
        self.attach_to = attach_to
        self.callback: Any = None
        self.stopped = False
        self.destroyed = False

    def get_transform(self) -> _Transform:
        return self._transform

    def listen(self, callback: Any) -> None:
        self.callback = callback

    def stop(self) -> None:
        self.stopped = True

    def destroy(self) -> None:
        self.destroyed = True


class _MockBlueprint:
    def __init__(self, bp_id: str) -> None:
        self.id = bp_id
        self.attributes: dict[str, str] = {}

    def set_attribute(self, key: str, value: str) -> None:
        self.attributes[key] = value


class _MockBlueprintLibrary:
    def find(self, bp_id: str) -> _MockBlueprint:
        return _MockBlueprint(bp_id)


class _MockSettings:
    def __init__(self) -> None:
        self.synchronous_mode = False
        self.fixed_delta_seconds: float | None = None


class _MockTrafficManager:
    def __init__(self) -> None:
        self.sync_history: list[bool] = []
        self.synchronous_mode = False

    def set_synchronous_mode(self, enabled: bool) -> None:
        self.synchronous_mode = enabled
        self.sync_history.append(enabled)


class _MockWorld:
    def __init__(self, actors: list[_MockActor], *, desync_cam_idx: int | None = None) -> None:
        self.settings = _MockSettings()
        self.actors = actors
        self.sensors: list[_MockSensor] = []
        self.frame = 100
        self.elapsed_seconds = 10.0
        self.desync_cam_idx = desync_cam_idx

    def get_map(self) -> Any:
        return type("Map", (), {"name": "Carla/Maps/Town10HD_Opt"})()

    def get_settings(self) -> _MockSettings:
        copy = _MockSettings()
        copy.synchronous_mode = self.settings.synchronous_mode
        copy.fixed_delta_seconds = self.settings.fixed_delta_seconds
        return copy

    def apply_settings(self, settings: _MockSettings) -> None:
        self.settings.synchronous_mode = settings.synchronous_mode
        self.settings.fixed_delta_seconds = settings.fixed_delta_seconds

    def get_blueprint_library(self) -> _MockBlueprintLibrary:
        return _MockBlueprintLibrary()

    def spawn_actor(self, bp: _MockBlueprint, transform: Any, attach_to: Any = None) -> _MockSensor:
        if isinstance(transform, dict):
            t = _Transform(
                location=_Vec3(**transform["location"]),
                rotation=_Rot(**transform["rotation"]),
            )
        else:
            t = transform
        sensor = _MockSensor(bp.id, t, attach_to=attach_to)
        self.sensors.append(sensor)
        return sensor

    def get_actors(self) -> list[_MockActor]:
        return self.actors

    def get_snapshot(self) -> Any:
        ts = type("TS", (), {"elapsed_seconds": self.elapsed_seconds})()
        return type("Snap", (), {"timestamp": ts})()

    def tick(self) -> int:
        self.frame += 1
        self.elapsed_seconds += 0.1
        rgb_sensors = [s for s in self.sensors if s.blueprint_id == "sensor.camera.rgb"]
        for idx, sensor in enumerate(rgb_sensors):
            if sensor.callback is not None:
                f = self.frame + 1 if (self.desync_cam_idx == idx) else self.frame
                sensor.callback(_MockImage(frame=f, width=1280, height=720))
        return self.frame


class _MockClient:
    def __init__(self, world: _MockWorld, tm: _MockTrafficManager) -> None:
        self._world = world
        self._tm = tm
        self.timeout: float | None = None

    def set_timeout(self, timeout: float) -> None:
        self.timeout = timeout

    def get_world(self) -> _MockWorld:
        return self._world

    def load_world(self, map_name: str) -> _MockWorld:
        return self._world

    def get_trafficmanager(self, port: int) -> _MockTrafficManager:
        return self._tm


class TestBBoxUtils:
    """Tests for 3D-to-2D projection, filtering, occlusion, and collision logging."""

    def test_intrinsics_and_projection_filtering(self) -> None:
        k = compute_camera_intrinsics(1280, 720, 90.0)
        assert k[0, 0] == pytest.approx(640.0)
        assert k[0, 2] == pytest.approx(640.0)
        assert k[1, 2] == pytest.approx(360.0)

        cam_tf = _Transform(_Vec3(0.0, 0.0, 7.0), _Rot(-20.0, 0.0, 0.0))
        front_car = _MockActor(1, "vehicle.tesla.model3", _Transform(_Vec3(20.0, 0.0, 0.0), _Rot(0.0, 0.0, 0.0)))
        behind_car = _MockActor(2, "vehicle.audi.a2", _Transform(_Vec3(-15.0, 0.0, 0.0), _Rot(0.0, 0.0, 0.0)))
        far_car = _MockActor(3, "vehicle.bmw.grandtourer", _Transform(_Vec3(75.0, 0.0, 0.0), _Rot(0.0, 0.0, 0.0)))

        boxes = project_actors_to_camera(
            [front_car, behind_car, far_car],
            cam_tf,
            1280,
            720,
            90.0,
            max_distance_m=60.0,
        )
        assert len(boxes) == 1
        assert boxes[0].track_id == 1
        assert boxes[0].actor_class == "car"
        x1, y1, x2, y2 = boxes[0].bbox
        assert 0.0 <= x1 < x2 <= 1280.0
        assert 0.0 <= y1 < y2 <= 720.0
        assert boxes[0].visibility == "visible"

    def test_occlusion_flag_when_closer_actor_overlaps(self) -> None:
        cam_tf = _Transform(_Vec3(0.0, 0.0, 2.0), _Rot(0.0, 0.0, 0.0))
        near_truck = _MockActor(
            10,
            "vehicle.carlamotors.carlacola",
            _Transform(_Vec3(12.0, 0.0, 0.0), _Rot(0.0, 0.0, 0.0)),
            extent=_Vec3(3.0, 1.5, 1.8),
        )
        far_walker = _MockActor(
            11,
            "walker.pedestrian.0001",
            _Transform(_Vec3(22.0, 0.0, 0.0), _Rot(0.0, 0.0, 0.0)),
            extent=_Vec3(0.4, 0.4, 0.9),
        )
        boxes = project_actors_to_camera(
            [near_truck, far_walker],
            cam_tf,
            1280,
            720,
            90.0,
            occlusion_threshold=0.5,
        )
        by_id = {b.track_id: b for b in boxes}
        assert by_id[10].visibility == "visible"
        assert by_id[11].visibility == "occluded"
        assert by_id[11].occlusion >= 0.5

    def test_collision_event_logger(self, tmp_path: Path) -> None:
        logger = CollisionEventLogger()
        event = type(
            "ColEvent",
            (),
            {
                "frame": 142,
                "timestamp": 14.2,
                "actor": type("A", (), {"id": 17, "type_id": "vehicle.tesla.model3"})(),
                "other_actor": type("B", (), {"id": 23, "type_id": "vehicle.ford.ambulance"})(),
                "normal_impulse": _Vec3(300.0, 400.0, 0.0),
            },
        )()
        rec = logger.record_event(event)
        assert rec["impulse_intensity"] == pytest.approx(500.0)
        out = logger.save(tmp_path / "gt_events.json")
        saved = json.loads(out.read_text(encoding="utf-8"))
        assert len(saved) == 1
        assert saved[0]["actor_id"] == 17
        assert saved[0]["other_actor_id"] == 23


class TestCarlaCCTVRig:
    """Tests for synchronous rig config, episode export, desync guard, and cleanup."""

    def test_load_rig_config_defaults(self) -> None:
        cfg_path = Path(__file__).resolve().parents[1] / "configs" / "carla_rig.yaml"
        cfg = load_rig_config(cfg_path)
        assert cfg.map_name == "Town10HD_Opt"
        assert cfg.fps == 10
        assert cfg.fixed_delta_seconds == pytest.approx(0.1)
        assert len(cfg.cameras) == 4
        assert [c.camera_id for c in cfg.cameras] == ["CAM01", "CAM02", "CAM03", "CAM04"]
        assert all(c.image_width == 1280 and c.image_height == 720 and c.fov == 90.0 for c in cfg.cameras)

    def test_record_episode_outputs_and_cleanup(self, tmp_path: Path) -> None:
        cfg_path = Path(__file__).resolve().parents[1] / "configs" / "carla_rig.yaml"
        cfg = load_rig_config(cfg_path)
        car = _MockActor(
            17,
            "vehicle.tesla.model3",
            _Transform(_Vec3(-45.0, 20.0, 0.0), _Rot(0.0, 0.0, 0.0)),
        )
        world = _MockWorld([car])
        tm = _MockTrafficManager()
        rig = CarlaCCTVRig(cfg, client_factory=lambda h, p: _MockClient(world, tm))

        def _on_step(step_idx: int, w: _MockWorld) -> None:
            if step_idx == 1:
                col_sensors = [s for s in w.sensors if s.blueprint_id == "sensor.other.collision"]
                assert len(col_sensors) == 1
                col_sensors[0].callback(
                    type(
                        "ColEvent",
                        (),
                        {
                            "frame": 102,
                            "timestamp": 10.2,
                            "actor": car,
                            "other_actor": type("B", (), {"id": 99, "type_id": "static.wall"})(),
                            "normal_impulse": _Vec3(120.0, 0.0, 0.0),
                        },
                    )()
                )

        episode_dir = rig.record_episode(
            "carla_0001",
            num_frames=3,
            collision_vehicles=[car],
            step_callback=_on_step,
            output_root=tmp_path,
            load_configured_map=False,
        )

        # Verify synchronous mode restored to False and all sensors destroyed
        assert world.settings.synchronous_mode is False
        assert tm.synchronous_mode is False
        assert tm.sync_history == [True, False]
        assert all(s.destroyed and s.stopped for s in world.sensors)

        # Verify directory layout and JSON artifacts
        for cam_id in ["CAM01", "CAM02", "CAM03", "CAM04"]:
            pngs = sorted((episode_dir / cam_id).glob("*.png"))
            assert len(pngs) == 3

        assert (episode_dir / "cameras.json").exists()
        gt_boxes = json.loads((episode_dir / "gt_boxes.json").read_text(encoding="utf-8"))
        assert len(gt_boxes) == 3
        assert gt_boxes[0]["cameras"]["CAM01"][0]["track_id"] == 17

        gt_events = json.loads((episode_dir / "gt_events.json").read_text(encoding="utf-8"))
        assert len(gt_events) == 1
        assert gt_events[0]["impulse_intensity"] == pytest.approx(120.0)

        meta = json.loads((episode_dir / "metadata.json").read_text(encoding="utf-8"))
        assert meta["map_name"] == "Town10HD_Opt"
        assert meta["num_frames_recorded"] == 3

    def test_desync_raises_and_cleanup_still_runs(self, tmp_path: Path) -> None:
        cfg_path = Path(__file__).resolve().parents[1] / "configs" / "carla_rig.yaml"
        cfg = load_rig_config(cfg_path)
        world = _MockWorld([], desync_cam_idx=2)
        tm = _MockTrafficManager()
        rig = CarlaCCTVRig(cfg, client_factory=lambda h, p: _MockClient(world, tm))

        with pytest.raises(RuntimeError, match="Frame desync"):
            rig.record_episode(
                "carla_desync",
                num_frames=1,
                output_root=tmp_path,
                load_configured_map=False,
            )

        assert world.settings.synchronous_mode is False
        assert tm.synchronous_mode is False
        assert all(s.destroyed for s in world.sensors)

    def test_connect_error_messages_distinguish_missing_pkg_vs_server(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import carla_sim.cctv_rig as cctv_mod

        cfg_path = Path(__file__).resolve().parents[1] / "configs" / "carla_rig.yaml"
        cfg = load_rig_config(cfg_path)
        assert cfg.carla_root == r"C:\CARLA_1.0\Carla-1.0-Win64-Shipping"
        assert cfg.timeout_seconds == pytest.approx(30.0)
        assert cfg.no_rendering_mode is False
        assert cfg.warmup_ticks == 5

        # (a) Missing carla package
        monkeypatch.setattr(cctv_mod, "carla", None)
        rig_no_pkg = CarlaCCTVRig(cfg)
        with pytest.raises(RuntimeError, match="pip.exe"):
            rig_no_pkg.connect(load_configured_map=False)

        # (b) CARLA server not responding
        class _UnreachableClient:
            def set_timeout(self, timeout: float) -> None:
                pass

            def get_world(self) -> Any:
                raise RuntimeError("time-out of 20000ms while waiting for the simulator")

        rig_no_srv = CarlaCCTVRig(cfg, client_factory=lambda h, p: _UnreachableClient())
        with pytest.raises(RuntimeError, match="CarlaUnreal.exe"):
            rig_no_srv.connect(load_configured_map=False)

    def test_warmup_and_stale_frame_draining(self) -> None:
        cfg_path = Path(__file__).resolve().parents[1] / "configs" / "carla_rig.yaml"
        cfg = load_rig_config(cfg_path)
        world = _MockWorld([])
        tm = _MockTrafficManager()
        rig = CarlaCCTVRig(cfg, client_factory=lambda h, p: _MockClient(world, tm))

        rig.connect(load_configured_map=False)
        rig.spawn_cameras()
        # Inject stale earlier frames before warmup
        for cam_q in rig._camera_queues.values():
            cam_q.put(_MockImage(frame=50, width=1280, height=720))

        rig.warmup_cameras(warmup_ticks=5)
        assert world.frame == 105
        assert all(cam_q.empty() for cam_q in rig._camera_queues.values())

        # Inject a stale frame alongside the real tick frame and verify draining
        for cam_q in rig._camera_queues.values():
            cam_q.put(_MockImage(frame=99, width=1280, height=720))
        expected = world.tick()
        pulled = rig._pull_synchronized_frames(expected, timeout_seconds=1.0)
        assert all(int(img.frame) == expected for img in pulled.values())
        rig.cleanup()

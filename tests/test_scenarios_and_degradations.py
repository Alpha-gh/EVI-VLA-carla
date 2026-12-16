"""Unit tests for Task 3: scripted scenarios, hard negatives, and counterfactual degradations."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image

from carla_sim.cctv_rig import load_rig_config
from carla_sim.degradations import (
    SENSOR_CORRUPTIONS,
    WEATHER_PRESETS,
    CounterfactualDegradationEngine,
    load_degradation_config,
)
from carla_sim.scenario_generator import (
    ALL_SCENARIOS,
    HARD_NEGATIVE_SCENARIOS,
    POSITIVE_SCENARIOS,
    ScenarioGenerator,
    ScenarioSpec,
)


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
    def __init__(self, actor_id: int, bp_id: str, transform: _Transform) -> None:
        self.id = actor_id
        self.type_id = bp_id
        self._transform = transform
        self.is_alive = True
        self.destroyed = False
        self.controls: list[Any] = []
        self.bounding_box = _BBox(_Vec3(0.0, 0.0, 0.9), _Vec3(2.0, 0.9, 0.8))

    def get_transform(self) -> _Transform:
        return self._transform

    def apply_control(self, control: Any) -> None:
        self.controls.append(control)

    def destroy(self) -> None:
        self.destroyed = True
        self.is_alive = False


class _MockSensor(_MockActor):
    def __init__(self, actor_id: int, bp_id: str, transform: _Transform) -> None:
        super().__init__(actor_id, bp_id, transform)
        self.callback: Any = None
        self.stopped = False

    def listen(self, cb: Any) -> None:
        self.callback = cb

    def stop(self) -> None:
        self.stopped = True


class _MockImage:
    def __init__(self, frame: int, width: int, height: int) -> None:
        self.frame = frame
        self.width = width
        self.height = height
        arr = np.full((height, width, 4), 128, dtype=np.uint8)
        arr[:, :, 0] = 60
        arr[:, :, 1] = 140
        arr[:, :, 2] = 210
        arr[:, :, 3] = 255
        self.raw_data = arr.tobytes()


class _MockSettings:
    def __init__(self) -> None:
        self.synchronous_mode = False
        self.fixed_delta_seconds: float | None = None


class _MockTM:
    def __init__(self) -> None:
        self.synchronous_mode = False

    def set_synchronous_mode(self, enabled: bool) -> None:
        self.synchronous_mode = enabled


class _MockBP:
    def __init__(self, bp_id: str) -> None:
        self.id = bp_id

    def set_attribute(self, k: str, v: str) -> None:
        pass


class _MockBPLib:
    def find(self, bp_id: str) -> _MockBP:
        return _MockBP(bp_id)


class _MockWorld:
    def __init__(self) -> None:
        self.settings = _MockSettings()
        self.actors: list[_MockActor] = []
        self.sensors: list[_MockSensor] = []
        self.frame = 0
        self.elapsed = 0.0
        self.weather_history: list[Any] = []
        self._next_id = 1

    def get_map(self) -> Any:
        return type("M", (), {"name": "Town10HD_Opt"})()

    def get_settings(self) -> _MockSettings:
        s = _MockSettings()
        s.synchronous_mode = self.settings.synchronous_mode
        s.fixed_delta_seconds = self.settings.fixed_delta_seconds
        return s

    def apply_settings(self, s: _MockSettings) -> None:
        self.settings.synchronous_mode = s.synchronous_mode
        self.settings.fixed_delta_seconds = s.fixed_delta_seconds

    def get_blueprint_library(self) -> _MockBPLib:
        return _MockBPLib()

    def spawn_actor(self, bp: _MockBP, transform: Any, attach_to: Any = None) -> Any:
        aid = self._next_id
        self._next_id += 1
        tf = (
            _Transform(_Vec3(**transform["location"]), _Rot(**transform["rotation"]))
            if isinstance(transform, dict)
            else transform
        )
        if bp.id.startswith("sensor."):
            sensor = _MockSensor(aid, bp.id, tf)
            self.sensors.append(sensor)
            return sensor
        actor = _MockActor(aid, bp.id, tf)
        self.actors.append(actor)
        return actor

    def get_actors(self) -> list[_MockActor]:
        return self.actors

    def get_snapshot(self) -> Any:
        ts = type("TS", (), {"elapsed_seconds": self.elapsed})()
        return type("Snap", (), {"timestamp": ts})()

    def set_weather(self, weather: Any) -> None:
        self.weather_history.append(weather)

    def tick(self) -> int:
        self.frame += 1
        self.elapsed += 0.1
        for sensor in self.sensors:
            if sensor.type_id == "sensor.camera.rgb" and sensor.callback is not None:
                sensor.callback(_MockImage(self.frame, 1280, 720))
        return self.frame


class _MockClient:
    def __init__(self, world: _MockWorld, tm: _MockTM) -> None:
        self._world = world
        self._tm = tm
        self.recorder_calls: list[tuple[str, Any]] = []

    def set_timeout(self, timeout: float) -> None:
        pass

    def get_world(self) -> _MockWorld:
        return self._world

    def load_world(self, map_name: str) -> _MockWorld:
        return self._world

    def get_trafficmanager(self, port: int) -> _MockTM:
        return self._tm

    def start_recorder(self, path: str, additional_data: bool) -> None:
        self.recorder_calls.append(("start", path))

    def stop_recorder(self) -> None:
        self.recorder_calls.append(("stop", None))

    def replay_file(self, path: str, start: float, duration: float, follow_id: int) -> None:
        self.recorder_calls.append(("replay", path))


class TestScenarioGenerator:
    """Tests for positive incidents, hard negatives, and native recorder lifecycle."""

    @pytest.mark.parametrize("scenario_type", sorted(ALL_SCENARIOS))
    def test_all_scenario_types_run_and_cleanup(self, tmp_path: Path, scenario_type: str) -> None:
        cfg_path = Path(__file__).resolve().parents[1] / "configs" / "carla_rig.yaml"
        rig_cfg = load_rig_config(cfg_path)
        world = _MockWorld()
        tm = _MockTM()
        client = _MockClient(world, tm)

        gen = ScenarioGenerator(rig_cfg, client_factory=lambda h, p: client)
        spec = ScenarioSpec(
            scenario_id=f"test_{scenario_type}",
            scenario_type=scenario_type,  # type: ignore[arg-type]
            duration_seconds=0.5,
        )
        out_dir = gen.run_scenario(spec, output_root=tmp_path, load_configured_map=False)

        manifest = json.loads((out_dir / "scenario_manifest.json").read_text(encoding="utf-8"))
        assert manifest["scenario_type"] == scenario_type
        assert manifest["label"] == (1 if scenario_type in POSITIVE_SCENARIOS else 0)
        assert manifest["is_hard_negative"] == (scenario_type in HARD_NEGATIVE_SCENARIOS)
        assert client.recorder_calls[0][0] == "start"
        assert client.recorder_calls[-1][0] == "stop"
        assert world.settings.synchronous_mode is False
        assert all(a.destroyed for a in world.actors)


class TestDegradationEngine:
    """Tests for weather replays and sensor corruption twins."""

    def _create_clean_episode(self, tmp_path: Path) -> Path:
        cfg_path = Path(__file__).resolve().parents[1] / "configs" / "carla_rig.yaml"
        rig_cfg = load_rig_config(cfg_path)
        world = _MockWorld()
        tm = _MockTM()
        client = _MockClient(world, tm)
        gen = ScenarioGenerator(rig_cfg, client_factory=lambda h, p: client)
        spec = ScenarioSpec(
            scenario_id="carla_clean_01",
            scenario_type="rear_end_collision",
            duration_seconds=1.0,
        )
        return gen.run_scenario(spec, output_root=tmp_path / "raw", load_configured_map=False)

    @pytest.mark.parametrize("weather", sorted(WEATHER_PRESETS))
    def test_weather_replay_presets(self, tmp_path: Path, weather: str) -> None:
        clean_dir = self._create_clean_episode(tmp_path)
        rig_cfg = load_rig_config(Path(__file__).resolve().parents[1] / "configs" / "carla_rig.yaml")
        deg_cfg = load_degradation_config(Path(__file__).resolve().parents[1] / "configs" / "degradation.yaml")

        world = _MockWorld()
        tm = _MockTM()
        client = _MockClient(world, tm)
        engine = CounterfactualDegradationEngine(
            deg_cfg, rig_cfg, client_factory=lambda h, p: client
        )

        out_dir = engine.replay_with_weather(
            clean_dir,
            weather,  # type: ignore[arg-type]
            output_root=tmp_path / "degraded",
            load_configured_map=False,
        )
        assert len(world.weather_history) == 1
        assert any(call[0] == "replay" for call in client.recorder_calls)
        manifest = json.loads((out_dir / "degradation_manifest.json").read_text(encoding="utf-8"))
        assert manifest["weather_preset"] == weather
        assert manifest["camera_status"]["CAM01"] == "ok"

    def test_single_camera_dropout_sets_missing_and_black_frames(self, tmp_path: Path) -> None:
        clean_dir = self._create_clean_episode(tmp_path)
        deg_cfg = load_degradation_config(Path(__file__).resolve().parents[1] / "configs" / "degradation.yaml")
        engine = CounterfactualDegradationEngine(deg_cfg)

        out_dir = engine.apply_sensor_corruption(
            clean_dir,
            "single_camera_dropout",
            output_root=tmp_path / "degraded",
            target_camera="CAM02",
        )
        manifest = json.loads((out_dir / "degradation_manifest.json").read_text(encoding="utf-8"))
        assert manifest["camera_status"]["CAM02"] == "missing"
        assert manifest["camera_status"]["CAM01"] == "ok"

        cam02_pngs = sorted((out_dir / "CAM02").glob("*.png"))
        assert len(cam02_pngs) == 10
        with Image.open(cam02_pngs[0]) as im:
            assert np.all(np.asarray(im) == 0)

        cam01_pngs = sorted((out_dir / "CAM01").glob("*.png"))
        with Image.open(cam01_pngs[0]) as im:
            assert np.any(np.asarray(im) > 0)

    @pytest.mark.parametrize(
        "corruption",
        ["gaussian_noise", "motion_blur", "frame_drop_10pct", "frame_drop_30pct"],
    )
    def test_other_sensor_corruptions(self, tmp_path: Path, corruption: str) -> None:
        assert corruption in SENSOR_CORRUPTIONS
        clean_dir = self._create_clean_episode(tmp_path)
        deg_cfg = load_degradation_config(Path(__file__).resolve().parents[1] / "configs" / "degradation.yaml")
        engine = CounterfactualDegradationEngine(deg_cfg)

        out_dir = engine.apply_sensor_corruption(
            clean_dir,
            corruption,  # type: ignore[arg-type]
            output_root=tmp_path / "degraded",
            seed=123,
        )
        manifest = json.loads((out_dir / "degradation_manifest.json").read_text(encoding="utf-8"))
        assert manifest["corruption"] == corruption
        assert manifest["camera_status"]["CAM01"] == "degraded"
        assert (out_dir / "gt_boxes.json").exists()
        assert (out_dir / "gt_events.json").exists()


class TestAutoLaunchServer:
    """Verify --carla-exe / --auto-launch subprocess lifecycle helpers."""

    def test_launch_and_stop_carla_server(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import carla_sim.scenario_generator as sg_mod

        fake_exe = tmp_path / "CarlaUnreal.exe"
        fake_exe.write_bytes(b"")

        spawned: dict[str, Any] = {}

        class _FakeProc:
            def __init__(self, cmd: list[str], **kwargs: Any) -> None:
                self.cmd = cmd
                self.kwargs = kwargs
                self.returncode: int | None = None
                self.terminated = False

            def poll(self) -> int | None:
                return self.returncode

            def terminate(self) -> None:
                self.terminated = True
                self.returncode = 0

            def wait(self, timeout: float | None = None) -> int:
                return 0

            def kill(self) -> None:
                self.returncode = -9

        def _fake_popen(cmd: list[str], **kwargs: Any) -> _FakeProc:
            proc = _FakeProc(cmd, **kwargs)
            spawned["proc"] = proc
            return proc

        monkeypatch.setattr(sg_mod.subprocess, "Popen", _fake_popen)
        monkeypatch.setattr(sg_mod, "wait_for_carla_port", lambda *a, **kw: None)

        proc = sg_mod.launch_carla_server(fake_exe, host="localhost", port=2000)
        assert spawned["proc"].cmd == [str(fake_exe), "-RenderOffScreen"]
        sg_mod.stop_carla_server(proc)
        assert spawned["proc"].terminated is True

        # Fallback to Carla*.exe inside a directory when CarlaUnreal.exe is absent
        alt_dir = tmp_path / "carla_alt"
        alt_dir.mkdir()
        alt_exe = alt_dir / "CarlaUE5.exe"
        alt_exe.write_bytes(b"")
        assert sg_mod.resolve_carla_executable(alt_dir) == alt_exe


class TestBlueprintResolution:
    """Verify safe wildcard and fallback resolution in `_find_blueprint`."""

    def test_wildcard_and_fallback_with_missing_primary_ids(self) -> None:
        import fnmatch
        from carla_sim.scenario_generator import _find_blueprint

        class _StrictBP:
            def __init__(self, bp_id: str, wheels: int | None = None) -> None:
                self.id = bp_id
                self._wheels = wheels

            def has_attribute(self, name: str) -> bool:
                return name == "number_of_wheels" and self._wheels is not None

            def get_attribute(self, name: str) -> Any:
                return type("Attr", (), {"as_int": lambda _s: self._wheels})()

        class _StrictBPLib:
            def __init__(self, blueprints: list[_StrictBP]) -> None:
                self._bps = blueprints

            def find(self, bp_id: str) -> _StrictBP:
                raise IndexError(f"blueprint '{bp_id}' not found")

            def filter(self, pattern: str) -> list[_StrictBP]:
                return [bp for bp in self._bps if fnmatch.fnmatch(bp.id, pattern)]

        lib = _StrictBPLib(
            [
                _StrictBP("vehicle.bh.crossbike", wheels=2),
                _StrictBP("vehicle.ambulance.ford", wheels=4),
                _StrictBP("vehicle.dodge.charger", wheels=4),
                _StrictBP("walker.pedestrian.0015"),
            ]
        )

        # Wildcard match skips exact missing 0.9.x IDs
        van = _find_blueprint(
            lib,
            ["vehicle.ford.ambulance", "*ambulance*"],
            fallback_filter="vehicle.*",
            require_four_wheels=True,
        )
        assert van.id == "vehicle.ambulance.ford"

        # When no candidate matches, fallback_filter skips 2-wheeled crossbike
        sedan = _find_blueprint(
            lib,
            ["vehicle.nonexistent.sedan", "*doesnotexist*"],
            fallback_filter="vehicle.*",
            require_four_wheels=True,
        )
        assert sedan.id in {"vehicle.ambulance.ford", "vehicle.dodge.charger"}

        # Walker fallback resolves without 4-wheel restriction
        walker = _find_blueprint(
            lib,
            ["walker.pedestrian.0001"],
            fallback_filter="walker.pedestrian.*",
            require_four_wheels=False,
        )
        assert walker.id == "walker.pedestrian.0015"


class TestSafeSpawnAndCleanup:
    """Verify `_safe_spawn_actor` retries on collision and `_cleanup_existing_actors`."""

    def test_safe_spawn_actor_retries_on_none_and_raises_when_exhausted(self) -> None:
        from carla_sim.scenario_generator import _cleanup_existing_actors, _safe_spawn_actor

        class _RetryWorld:
            def __init__(self, fail_attempts: int) -> None:
                self.fail_attempts = fail_attempts
                self.calls = 0
                self.ticks = 0
                self.stale = [
                    _MockActor(1, "vehicle.tesla.model3", _Transform(_Vec3(0, 0, 0), _Rot(0, 0, 0))),
                    _MockSensor(2, "sensor.camera.rgb", _Transform(_Vec3(0, 0, 7), _Rot(0, 0, 0))),
                ]

            def get_actors(self) -> list[Any]:
                return self.stale

            def tick(self) -> int:
                self.ticks += 1
                return self.ticks

            def try_spawn_actor(self, bp: Any, transform: Any) -> Any:
                self.calls += 1
                if self.calls <= self.fail_attempts:
                    return None
                return _MockActor(99, bp.id, transform)

        world = _RetryWorld(fail_attempts=2)
        destroyed = _cleanup_existing_actors(world)
        assert destroyed == 2
        assert world.ticks == 1
        assert all(a.destroyed for a in world.stale)

        bp = _MockBP("vehicle.tesla.model3")
        base_tf = {"location": {"x": -45.0, "y": 20.0, "z": 0.2}, "rotation": {"pitch": 0.0, "yaw": 0.0, "roll": 0.0}}
        spawned = _safe_spawn_actor(world, bp, base_tf, carla_mod=None, max_retries=6)
        assert spawned.id == 99
        assert world.calls == 3

        always_blocked = _RetryWorld(fail_attempts=10)
        with pytest.raises(RuntimeError, match="Spawn failed because of collision"):
            _safe_spawn_actor(always_blocked, bp, base_tf, carla_mod=None, max_retries=4)
        assert always_blocked.calls == 4

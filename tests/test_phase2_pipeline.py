"""Fast unit tests for Phase 2 (Tasks 5-7) using synthetic episodes and mocked VLM outputs."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from carla_sim.create_splits import (
    create_zero_leakage_splits,
    discover_episodes,
    format_split_summary_table,
)
from carla_sim.generate_dataset import (
    _is_clean_episode_complete,
    build_scenario_plan,
    load_dataset_gen_config,
)
from evidence.schema import QualityMetrics, load_evidence_jsonl
from experiments.run_baseline_b3 import aggregate_majority_vote, evaluate_baseline_b3
from training.train_action_gate import train_multiseed_gate
from training.train_vlm_qlora import CarlaEvidenceDataset, load_qlora_config
from training.tune_action_gate_optuna import (
    generate_synthetic_gate_samples,
    run_optuna_study,
)
from vlm_agents.qwen_agent import (
    Qwen3VLAgent,
    compute_clip_quality,
    parse_vlm_json_response,
    sample_uniform_frames,
)


def _write_synthetic_png(path: Path, *, sharp: bool = True, black: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if black:
        arr = np.zeros((64, 64, 3), dtype=np.uint8)
    elif sharp:
        arr = np.full((64, 64, 3), 130, dtype=np.uint8)
        arr[8:56, 8:56] = 220
        arr[20:44, 20:44] = 55
        arr[::4, :] = 200
        arr[:, ::4] = 75
    else:
        arr = np.full((64, 64, 3), 120, dtype=np.uint8)
    Image.fromarray(arr).save(path)


def _create_synthetic_episode(
    root: Path,
    episode_id: str,
    scenario_type: str,
    label: int,
    *,
    is_degraded: bool = False,
    base_id: str | None = None,
    degradation: str = "night",
    drop_cam02: bool = False,
) -> Path:
    ep_dir = root / episode_id
    ep_dir.mkdir(parents=True, exist_ok=True)
    base = base_id or episode_id

    (ep_dir / "metadata.json").write_text(
        json.dumps(
            {
                "scenario_id": episode_id,
                "camera_ids": ["CAM01", "CAM02", "CAM03", "CAM04"],
                "start_timestamp": 0.0,
                "end_timestamp": 8.0,
            }
        ),
        encoding="utf-8",
    )
    (ep_dir / "scenario_manifest.json").write_text(
        json.dumps(
            {
                "scenario_id": base,
                "scenario_type": scenario_type,
                "label": label,
            }
        ),
        encoding="utf-8",
    )
    (ep_dir / "gt_boxes.json").write_text(
        json.dumps(
            [
                {
                    "step": 0,
                    "frame": 1,
                    "timestamp": 0.0,
                    "cameras": {
                        "CAM01": [{"track_id": 1, "class": "car", "bbox": [10, 10, 50, 50], "visibility": "visible"}],
                        "CAM02": [],
                        "CAM03": [{"track_id": 1, "class": "car", "bbox": [20, 20, 60, 60], "visibility": "visible"}],
                        "CAM04": [{"track_id": 1, "class": "car", "bbox": [15, 15, 55, 55], "visibility": "occluded"}],
                    },
                }
            ]
        ),
        encoding="utf-8",
    )
    if is_degraded:
        (ep_dir / "degradation_manifest.json").write_text(
            json.dumps(
                {
                    "scenario_id": base,
                    "weather_preset": degradation,
                }
            ),
            encoding="utf-8",
        )

    for cam_id in ["CAM01", "CAM02", "CAM03", "CAM04"]:
        for f_idx in range(10):
            is_black = drop_cam02 and cam_id == "CAM02"
            _write_synthetic_png(ep_dir / cam_id / f"{f_idx:06d}.png", sharp=not is_black, black=is_black)
    return ep_dir


class TestDatasetGenAndZeroLeakageSplits:
    """Task 5 tests: batch planning, resume markers, and zero-leakage 70/15/15 splits."""

    def test_dataset_gen_plan_and_resume_check(self, tmp_path: Path) -> None:
        cfg_path = Path(__file__).resolve().parents[1] / "configs" / "dataset_gen.yaml"
        cfg = load_dataset_gen_config(cfg_path)
        plan = build_scenario_plan(cfg, max_per_scenario=2)
        assert len(plan) == 16  # 8 scenario types * 2

        ep_dir = _create_synthetic_episode(tmp_path, "rear_end_collision_0000", "rear_end_collision", 1)
        assert _is_clean_episode_complete(ep_dir) is True

    def test_zero_leakage_invariant_keeps_twins_together(self, tmp_path: Path) -> None:
        raw_root = tmp_path / "carla_raw"
        deg_root = tmp_path / "carla_degraded"

        # 5 positive base scenarios + 5 hard-negative base scenarios, each with 2 degraded twins
        for i in range(5):
            base_pos = f"rear_end_{i:04d}"
            _create_synthetic_episode(raw_root, base_pos, "rear_end_collision", 1)
            _create_synthetic_episode(
                deg_root, f"{base_pos}__night", "rear_end_collision", 1, is_degraded=True, base_id=base_pos, degradation="night"
            )
            _create_synthetic_episode(
                deg_root, f"{base_pos}__heavy_rain", "rear_end_collision", 1, is_degraded=True, base_id=base_pos, degradation="heavy_rain"
            )

            base_neg = f"near_miss_{i:04d}"
            _create_synthetic_episode(raw_root, base_neg, "near_miss", 0)
            _create_synthetic_episode(
                deg_root, f"{base_neg}__night", "near_miss", 0, is_degraded=True, base_id=base_neg, degradation="night"
            )

        episodes = discover_episodes(raw_root, deg_root)
        assert len(episodes) == 25

        splits_dir = tmp_path / "splits"
        summary = create_zero_leakage_splits(episodes, output_dir=splits_dir, seed=42)
        table = format_split_summary_table(summary)
        assert "train" in table and "val" in table and "test" in table

        train_eps = json.loads((splits_dir / "train.json").read_text(encoding="utf-8"))
        val_eps = json.loads((splits_dir / "val.json").read_text(encoding="utf-8"))
        test_eps = json.loads((splits_dir / "test.json").read_text(encoding="utf-8"))

        train_bases = {e["base_scenario_id"] for e in train_eps}
        val_bases = {e["base_scenario_id"] for e in val_eps}
        test_bases = {e["base_scenario_id"] for e in test_eps}

        # Zero-leakage invariant across clean + degraded twins
        assert train_bases.isdisjoint(val_bases)
        assert train_bases.isdisjoint(test_bases)
        assert val_bases.isdisjoint(test_bases)
        assert len(train_eps) + len(val_eps) + len(test_eps) == 25


class TestQwenAgentAndBaselineB3:
    """Task 6 tests: visual quality, JSON parsing fallback, and majority-vote B3."""

    def test_clip_quality_and_sampling(self, tmp_path: Path) -> None:
        cam_sharp = tmp_path / "CAM01"
        for i in range(12):
            _write_synthetic_png(cam_sharp / f"{i:06d}.png", sharp=True)
        sampled = sample_uniform_frames(cam_sharp, num_frames=8)
        assert len(sampled) == 8
        q_ok, status_ok = compute_clip_quality(sampled)
        assert status_ok == "ok"
        assert q_ok.blur < 0.25

        cam_black = tmp_path / "CAM02"
        for i in range(8):
            _write_synthetic_png(cam_black / f"{i:06d}.png", black=True)
        q_miss, status_miss = compute_clip_quality(sample_uniform_frames(cam_black, 8))
        assert status_miss == "missing"
        assert q_miss.blur == 1.0

    def test_vlm_json_parser_and_malformed_fallback(self) -> None:
        q = QualityMetrics(blur=0.1, occlusion=0.05)
        fenced = (
            "Here is the output:\n```json\n"
            '{"observation": "sedan rear-ends van", "stance": "supports", "confidence": 0.87, '
            '"objects": [{"track_id": 4, "class": "car", "bbox": [10, 20, 100, 120]}]}'
            "\n```"
        )
        rec = parse_vlm_json_response(
            fenced,
            incident_id="ep_01",
            camera_id="CAM01",
            t_start=0.0,
            t_end=8.0,
            incident_type="rear_end_collision",
            quality=q,
            sensor_status="ok",
        )
        assert rec.stance == "supports"
        assert rec.confidence == pytest.approx(0.87)
        assert rec.objects[0].object_class == "car"

        bad = parse_vlm_json_response(
            "Sorry, I cannot output JSON right now {broken",
            incident_id="ep_01",
            camera_id="CAM02",
            t_start=0.0,
            t_end=8.0,
            incident_type="rear_end_collision",
            quality=q,
            sensor_status="ok",
        )
        assert bad.stance == "not_visible"
        assert bad.confidence == 0.0
        assert "MALFORMED_VLM_OUTPUT" in bad.observation

    def test_baseline_b3_majority_vote_ignores_not_visible(self, tmp_path: Path) -> None:
        raw_root = tmp_path / "raw"
        ep_pos = _create_synthetic_episode(raw_root, "pos_01", "rear_end_collision", 1, drop_cam02=True)
        ep_neg = _create_synthetic_episode(raw_root, "neg_01", "normal_traffic", 0)

        split_episodes = [
            {
                "episode_id": "pos_01",
                "base_scenario_id": "pos_01",
                "episode_dir": str(ep_pos),
                "scenario_type": "rear_end_collision",
                "label": 1,
                "is_degraded": False,
                "camera_ids": ["CAM01", "CAM02", "CAM03", "CAM04"],
            },
            {
                "episode_id": "neg_01",
                "base_scenario_id": "neg_01",
                "episode_dir": str(ep_neg),
                "scenario_type": "normal_traffic",
                "label": 0,
                "is_degraded": False,
                "camera_ids": ["CAM01", "CAM02", "CAM03", "CAM04"],
            },
        ]

        def mock_vlm(frames: list[Path], prompt: str) -> str:
            if "pos_01" in str(frames[0]):
                if "CAM04" in prompt:
                    return json.dumps({"observation": "occluded by truck", "stance": "not_visible", "confidence": 0.2, "objects": []})
                return json.dumps({"observation": "collision visible", "stance": "supports", "confidence": 0.9, "objects": []})
            return json.dumps({"observation": "smooth traffic", "stance": "contradicts", "confidence": 0.85, "objects": []})

        agent = Qwen3VLAgent(inference_fn=mock_vlm)
        report = evaluate_baseline_b3(
            split_episodes,
            agent,
            evidence_out=tmp_path / "b3_evidence.jsonl",
            metrics_out=tmp_path / "b3_metrics.json",
            plots_dir=tmp_path / "plots",
        )
        assert report["num_evidence_records"] == 8
        assert report["macro_f1"] == pytest.approx(1.0)
        assert report["coverage"] == pytest.approx(1.0)
        assert report["unsafe_action_rate"] == pytest.approx(0.0)
        assert (tmp_path / "b3_evidence.jsonl").is_file()
        assert (tmp_path / "plots" / "b3_risk_coverage.png").is_file()
        loaded = load_evidence_jsonl(tmp_path / "b3_evidence.jsonl")
        # CAM02 on pos_01 was black -> missing/not_visible without calling VLM
        cam02_pos = [r for r in loaded if r.incident_id == "pos_01" and r.camera_id == "CAM02"][0]
        assert cam02_pos.sensor_status == "missing"
        assert cam02_pos.stance == "not_visible"

        # Pure not_visible tie check in aggregate_majority_vote
        nv_agg = aggregate_majority_vote([cam02_pos])
        assert nv_agg["accepted"] is False
        assert nv_agg["action"] == "abstain"

    def test_baseline_b3_incremental_checkpoint_resume(self, tmp_path: Path) -> None:
        from evidence.schema import EvidenceRecord, save_evidence_jsonl

        raw_root = tmp_path / "raw"
        ep_dir = _create_synthetic_episode(raw_root, "ep_resume_01", "rear_end_collision", 1)
        split_episodes = [
            {
                "episode_id": "ep_resume_01",
                "base_scenario_id": "ep_resume_01",
                "episode_dir": str(ep_dir),
                "scenario_type": "rear_end_collision",
                "label": 1,
                "is_degraded": False,
                "camera_ids": ["CAM01", "CAM02", "CAM03", "CAM04"],
            }
        ]

        evidence_jsonl = tmp_path / "b3_evidence.jsonl"
        preexisting = [
            EvidenceRecord(
                incident_id="ep_resume_01",
                dataset="carla",
                camera_id=cam_id,
                t_start=0.0,
                t_end=8.0,
                incident_type="rear_end_collision",
                observation=f"cached {cam_id}",
                stance="supports",
                objects=[],
                confidence=0.90,
                quality=QualityMetrics(blur=0.1, occlusion=0.05),
                sensor_status="ok",
                model="qwen3-vl-8b",
            )
            for cam_id in ("CAM01", "CAM02")
        ]
        save_evidence_jsonl(preexisting, evidence_jsonl)

        analyzed_cams: list[str] = []

        class _SpyAgent(Qwen3VLAgent):
            def analyze_camera_clip(self, episode_dir, camera_id, **kwargs):  # type: ignore[override]
                analyzed_cams.append(camera_id)
                return super().analyze_camera_clip(episode_dir, camera_id, **kwargs)

        agent = _SpyAgent(
            inference_fn=lambda _f, _p: json.dumps(
                {"observation": "collision", "stance": "supports", "confidence": 0.88, "objects": []}
            )
        )
        report = evaluate_baseline_b3(
            split_episodes,
            agent,
            evidence_out=evidence_jsonl,
            metrics_out=tmp_path / "b3_metrics.json",
            plots_dir=tmp_path / "plots",
            resume=True,
            show_progress=False,
        )
        assert analyzed_cams == ["CAM03", "CAM04"]
        assert report["resumed_clips"] == 2
        assert report["inferred_clips"] == 2
        assert report["num_evidence_records"] == 4
        loaded = load_evidence_jsonl(evidence_jsonl)
        assert len(loaded) == 4
        assert {r.camera_id for r in loaded} == {"CAM01", "CAM02", "CAM03", "CAM04"}


class TestTrainingAndOptunaGate:
    """Task 7 tests: QLoRA dataset contract, 3-trial Optuna dry-run, and multi-seed gate."""

    def test_qlora_config_and_dataset_contract(self, tmp_path: Path) -> None:
        import torch.nn as nn
        from training.train_vlm_qlora import (
            build_qlora_load_kwargs,
            build_qlora_optimizer,
            freeze_vision_encoder,
        )

        qlora_cfg = load_qlora_config(Path(__file__).resolve().parents[1] / "configs" / "vlm_qlora.yaml")
        assert qlora_cfg.model_name == "Qwen/Qwen3-VL-4B-Instruct"
        assert qlora_cfg.output_dir == "checkpoints/qwen3_vl_4b_qlora_v2"
        assert qlora_cfg.optim == "paged_adamw_8bit"
        assert qlora_cfg.num_frames_per_clip == 4
        assert qlora_cfg.max_pixels == 200704
        assert qlora_cfg.per_device_train_batch_size == 1
        assert qlora_cfg.gradient_accumulation_steps == 8
        assert qlora_cfg.gradient_checkpointing is True
        assert qlora_cfg.lora_r == 16
        assert qlora_cfg.lora_alpha == 32

        q_bnb, q_load = build_qlora_load_kwargs(qlora_cfg)
        assert q_bnb["llm_int8_enable_fp32_cpu_offload"] is True
        assert q_load["device_map"] == "auto"
        assert q_load["low_cpu_mem_usage"] is True
        assert qlora_cfg.max_memory == {0: "6.5GiB", "cpu": "14GiB"}

        class _DummyVLM(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.visual = nn.Linear(4, 4)
                self.vision_tower = nn.Linear(4, 4)
                self.language_model = nn.Linear(4, 4)

        dummy = _DummyVLM()
        frozen_count = freeze_vision_encoder(dummy)
        assert frozen_count == 4
        assert all(not p.requires_grad for p in dummy.visual.parameters())
        assert all(not p.requires_grad for p in dummy.vision_tower.parameters())
        assert all(p.requires_grad for p in dummy.language_model.parameters())
        opt = build_qlora_optimizer(dummy, qlora_cfg)
        assert opt is not None

        agent = Qwen3VLAgent()
        bnb_kw, load_kw = agent.build_quantization_and_load_kwargs()
        assert bnb_kw["load_in_4bit"] is True
        assert bnb_kw["bnb_4bit_quant_type"] == "nf4"
        assert bnb_kw["bnb_4bit_use_double_quant"] is True
        assert bnb_kw["llm_int8_enable_fp32_cpu_offload"] is True
        assert load_kw["device_map"] == "auto"
        assert load_kw["low_cpu_mem_usage"] is True
        assert agent.min_pixels == 128 * 28 * 28
        assert agent.max_pixels == 256 * 28 * 28
        assert agent.max_memory == {0: "6.5GiB", "cpu": "14GiB"}

        ep_dir = _create_synthetic_episode(tmp_path, "ep_train_01", "rear_end_collision", 1, drop_cam02=True)
        split_file = tmp_path / "train.json"
        split_file.write_text(
            json.dumps(
                [
                    {
                        "episode_id": "ep_train_01",
                        "episode_dir": str(ep_dir),
                        "scenario_type": "rear_end_collision",
                        "label": 1,
                        "camera_ids": ["CAM01", "CAM02", "CAM03", "CAM04"],
                    }
                ]
            ),
            encoding="utf-8",
        )
        ds = CarlaEvidenceDataset(split_file, num_frames=8)
        assert len(ds) == 4
        cam01_target = json.loads(ds[0]["target_json"])
        cam02_target = json.loads(ds[1]["target_json"])
        cam04_target = json.loads(ds[3]["target_json"])
        assert cam01_target["stance"] == "supports"
        assert cam02_target["stance"] == "not_visible"
        assert cam02_target["sensor_status"] == "missing"
        assert cam04_target["stance"] == "not_visible"

    def test_qlora_target_builder_balanced_stances_and_no_empty_box_collapse(
        self, tmp_path: Path
    ) -> None:
        # Positive episode with empty gt_boxes.json + gt_events.json must NOT collapse to not_visible
        ep_pos = _create_synthetic_episode(
            tmp_path / "raw", "pos_empty_boxes", "rear_end_collision", 1, drop_cam02=True
        )
        (ep_pos / "gt_boxes.json").write_text("[]", encoding="utf-8")
        (ep_pos / "gt_events.json").write_text(
            json.dumps(
                [
                    {
                        "frame": 10,
                        "timestamp": 1.0,
                        "actor_type": "vehicle.ambulance.ford",
                        "other_actor_type": "vehicle.tesla.model3",
                        "impulse_intensity": 9500.0,
                    }
                ]
            ),
            encoding="utf-8",
        )
        # Two negative episodes with empty gt_boxes.json -> contradicts
        ep_neg1 = _create_synthetic_episode(
            tmp_path / "raw", "neg_nm", "near_miss", 0
        )
        (ep_neg1 / "gt_boxes.json").write_text("[]", encoding="utf-8")
        ep_neg2 = _create_synthetic_episode(
            tmp_path / "raw", "neg_norm", "normal_traffic", 0
        )
        (ep_neg2 / "gt_boxes.json").write_text("[]", encoding="utf-8")

        split_file = tmp_path / "train_bal.json"
        split_file.write_text(
            json.dumps(
                [
                    {
                        "episode_id": "pos_empty_boxes",
                        "episode_dir": str(ep_pos),
                        "scenario_type": "rear_end_collision",
                        "label": 1,
                        "camera_ids": ["CAM01", "CAM02", "CAM03", "CAM04"],
                    },
                    {
                        "episode_id": "neg_nm",
                        "episode_dir": str(ep_neg1),
                        "scenario_type": "near_miss",
                        "label": 0,
                        "camera_ids": ["CAM01", "CAM02", "CAM03", "CAM04"],
                    },
                    {
                        "episode_id": "neg_norm",
                        "episode_dir": str(ep_neg2),
                        "scenario_type": "normal_traffic",
                        "label": 0,
                        "camera_ids": ["CAM01", "CAM02", "CAM03", "CAM04"],
                    },
                ]
            ),
            encoding="utf-8",
        )

        raw_ds = CarlaEvidenceDataset(split_file, num_frames=4, balance_classes=False)
        assert raw_ds.raw_stance_counts["supports"] == 3
        assert raw_ds.raw_stance_counts["contradicts"] == 8
        assert raw_ds.raw_stance_counts["not_visible"] == 1
        pos_sample = json.loads(raw_ds[0]["target_json"])
        assert pos_sample["stance"] == "supports"
        assert "ambulance" in pos_sample["observation"]

        bal_ds = CarlaEvidenceDataset(split_file, num_frames=4, balance_classes=True, seed=42)
        total = len(bal_ds)
        assert bal_ds.stance_counts["supports"] == 8
        assert bal_ds.stance_counts["contradicts"] == 8
        assert bal_ds.stance_counts["not_visible"] == 4
        assert total == 20  # 40% / 40% / 20%

    def test_qlora_mid_epoch_checkpoint_and_resume_state(self, tmp_path: Path) -> None:
        import torch
        import torch.nn as nn
        from training.train_vlm_qlora import resolve_resume_state, save_training_checkpoint

        class _MockAdapterModel(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.proj = nn.Linear(4, 4)

            def save_pretrained(self, path: str) -> None:
                Path(path).mkdir(parents=True, exist_ok=True)
                (Path(path) / "adapter_config.json").write_text("{}", encoding="utf-8")

        model = _MockAdapterModel()
        opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
        latest_dir = tmp_path / "latest"

        # Save mid-epoch checkpoint after batch_idx=24 (25 clips processed)
        save_training_checkpoint(
            latest_dir,
            model,
            None,
            opt,
            epoch=2,
            batch_idx=24,
            global_step=125,
            epoch_completed=False,
            best_val_loss=0.42,
            total_train=10.0,
            n_train=25,
        )
        assert (latest_dir / "adapter_config.json").is_file()
        assert (latest_dir / "optimizer.pt").is_file()
        assert (latest_dir / "trainer_state.json").is_file()

        mid_resume = resolve_resume_state(latest_dir)
        assert mid_resume is not None
        assert mid_resume["start_epoch"] == 2
        assert mid_resume["start_batch_idx"] == 25
        assert mid_resume["global_step"] == 125
        assert mid_resume["n_train"] == 25

        # Save completed-epoch checkpoint -> skips to epoch 3, batch_idx 0
        save_training_checkpoint(
            latest_dir,
            model,
            None,
            opt,
            epoch=2,
            batch_idx=99,
            global_step=200,
            epoch_completed=True,
            best_val_loss=0.38,
        )
        end_resume = resolve_resume_state(latest_dir)
        assert end_resume is not None
        assert end_resume["start_epoch"] == 3
        assert end_resume["start_batch_idx"] == 0

    def test_optuna_three_trial_dry_run_and_multiseed_eval(self, tmp_path: Path) -> None:
        policy_cfg = Path(__file__).resolve().parents[1] / "configs" / "action_policy.yaml"
        train_samples = generate_synthetic_gate_samples(48, seed=42, policy_config_path=policy_cfg)
        val_samples = generate_synthetic_gate_samples(24, seed=43, policy_config_path=policy_cfg)
        test_samples = generate_synthetic_gate_samples(24, seed=44, policy_config_path=policy_cfg)

        db_path = tmp_path / "optuna_test.db"
        best_out = tmp_path / "best_gate_params.json"
        study_res = run_optuna_study(
            train_samples,
            val_samples,
            n_trials=3,
            epochs=6,
            target_max_uar=0.05,
            target_min_coverage=0.70,
            storage_url=f"sqlite:///{db_path.as_posix()}",
            study_name="test_gate_study",
            best_params_out=best_out,
            seed=42,
        )
        assert study_res["n_trials"] == 3
        assert study_res["target_min_coverage"] == pytest.approx(0.70)
        assert study_res["data_source"] == "real_evidence"
        assert best_out.is_file()
        assert db_path.is_file()

        report = train_multiseed_gate(
            train_samples,
            val_samples,
            best_params=study_res["best_params"],
            seeds=(42, 43),
            epochs=6,
            checkpoint_dir=tmp_path / "ckpts",
            test_samples=test_samples,
            eval_test=True,
            results_out=tmp_path / "gate_results.json",
        )
        assert "val_summary_mean_std" in report
        assert "test_summary_mean_std" in report
        assert "unsafe_action_rate" in report["test_summary_mean_std"]
        assert (tmp_path / "ckpts" / "gate_seed_42.pt").is_file()
        assert (tmp_path / "ckpts" / "gate_seed_43.pt").is_file()

    def test_load_gate_samples_uses_real_evidence_and_blocks_silent_oracle(
        self, tmp_path: Path
    ) -> None:
        from evidence.schema import EvidenceRecord, save_evidence_jsonl
        from training.tune_action_gate_optuna import load_gate_samples_from_split

        policy_cfg = Path(__file__).resolve().parents[1] / "configs" / "action_policy.yaml"
        split_file = tmp_path / "val.json"
        split_file.write_text(
            json.dumps(
                [
                    {
                        "episode_id": "ep_real_01",
                        "scenario_type": "rear_end_collision",
                        "label": 1,
                        "is_degraded": False,
                    }
                ]
            ),
            encoding="utf-8",
        )
        ev_file = tmp_path / "val_evidence.jsonl"
        recs = [
            EvidenceRecord(
                incident_id="ep_real_01",
                dataset="carla",
                camera_id="CAM01",
                t_start=0.0,
                t_end=8.0,
                incident_type="rear_end_collision",
                observation="clear impact",
                stance="supports",
                objects=[],
                confidence=0.90,
                quality=QualityMetrics(blur=0.10, occlusion=0.05),
                sensor_status="ok",
                model="qwen3-vl-4b",
            ),
            EvidenceRecord(
                incident_id="ep_real_01",
                dataset="carla",
                camera_id="CAM02",
                t_start=0.0,
                t_end=8.0,
                incident_type="rear_end_collision",
                observation="looks clear",
                stance="contradicts",
                objects=[],
                confidence=0.60,
                quality=QualityMetrics(blur=0.20, occlusion=0.10),
                sensor_status="ok",
                model="qwen3-vl-4b",
            ),
        ]
        save_evidence_jsonl(recs, ev_file)

        samples = load_gate_samples_from_split(
            split_file, evidence_jsonl=ev_file, policy_config_path=policy_cfg
        )
        assert len(samples) == 1
        # Reliability-weighted p must reflect real records (not hardcoded 0.85 oracle)
        assert samples[0].p_incident != pytest.approx(0.85)
        assert 0.5 < samples[0].p_incident < 0.8

        # Missing episode in provided evidence file must fail loudly (no silent oracle leak)
        split_file_missing = tmp_path / "val_missing.json"
        split_file_missing.write_text(
            json.dumps(
                [
                    {
                        "episode_id": "ep_not_in_jsonl",
                        "scenario_type": "rear_end_collision",
                        "label": 1,
                        "is_degraded": False,
                    }
                ]
            ),
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match="Refusing silent oracle fallback"):
            load_gate_samples_from_split(
                split_file_missing, evidence_jsonl=ev_file, policy_config_path=policy_cfg
            )

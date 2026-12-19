"""4-bit QLoRA fine-tuning script for Qwen3-VL-8B-Instruct on CARLA splits."""

from __future__ import annotations

import argparse
import csv
import dataclasses
import gc
import hashlib
import json
import logging
import random
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import islice
from pathlib import Path
from typing import Any

import torch
import yaml
from PIL import Image
from torch.utils.data import Dataset
from tqdm import tqdm

from evidence.schema import EvidenceRecord
from vlm_agents.qwen_agent import compute_clip_quality, sample_uniform_frames

LOGGER = logging.getLogger("evi_vla.train_vlm_qlora")


@dataclass(frozen=True)
class QLoRAConfig:
    """Configuration parsed from `configs/vlm_qlora.yaml`."""

    model_name: str = "Qwen/Qwen3-VL-4B-Instruct"
    train_split: str = "datasets/splits/train.json"
    val_split: str = "datasets/splits/val.json"
    output_dir: str = "checkpoints/qwen3_vl_qlora"
    log_dir: str = "logs/vlm_qlora"
    num_frames_per_clip: int = 4
    min_pixels: int = 128 * 28 * 28
    max_pixels: int = 200704
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    target_modules: tuple[str, ...] = (
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    )
    learning_rate: float = 1e-4
    weight_decay: float = 0.01
    optim: str = "paged_adamw_8bit"
    bf16: bool = True
    gradient_checkpointing: bool = True
    gradient_accumulation_steps: int = 8
    per_device_train_batch_size: int = 1
    num_train_epochs: int = 3
    max_seq_length: int = 2048
    seed: int = 42
    max_memory: dict[int | str, str] = dataclasses.field(
        default_factory=lambda: {0: "6.5GiB", "cpu": "14GiB"}
    )


def load_qlora_config(config_path: str | Path = "configs/vlm_qlora.yaml") -> QLoRAConfig:
    """Load QLoRA training settings from YAML."""
    raw = yaml.safe_load(Path(config_path).read_text(encoding="utf-8")) or {}
    lora = raw.get("lora", {})
    tr = raw.get("training", {})
    return QLoRAConfig(
        model_name=str(raw.get("model_name", "Qwen/Qwen3-VL-4B-Instruct")),
        train_split=str(raw.get("train_split", "datasets/splits/train.json")),
        val_split=str(raw.get("val_split", "datasets/splits/val.json")),
        output_dir=str(raw.get("output_dir", "checkpoints/qwen3_vl_qlora")),
        log_dir=str(raw.get("log_dir", "logs/vlm_qlora")),
        num_frames_per_clip=int(raw.get("num_frames_per_clip", 4)),
        min_pixels=int(raw.get("min_pixels", 128 * 28 * 28)),
        max_pixels=int(raw.get("max_pixels", 200704)),
        lora_r=int(lora.get("r", 16)),
        lora_alpha=int(lora.get("lora_alpha", 32)),
        lora_dropout=float(lora.get("lora_dropout", 0.05)),
        target_modules=tuple(lora.get("target_modules", QLoRAConfig.target_modules)),
        learning_rate=float(tr.get("learning_rate", 1e-4)),
        weight_decay=float(tr.get("weight_decay", 0.01)),
        optim=str(tr.get("optim", "paged_adamw_8bit")),
        bf16=bool(tr.get("bf16", True)),
        gradient_checkpointing=bool(tr.get("gradient_checkpointing", True)),
        gradient_accumulation_steps=int(tr.get("gradient_accumulation_steps", 8)),
        per_device_train_batch_size=int(tr.get("per_device_train_batch_size", 1)),
        num_train_epochs=int(tr.get("num_train_epochs", 3)),
        max_seq_length=int(tr.get("max_seq_length", 2048)),
        seed=int(tr.get("seed", 42)),
    )


def _clean_actor_label(actor_type: str) -> str:
    """Convert CARLA blueprint ID into a concise semantic vehicle/walker noun."""
    low = actor_type.lower()
    if "walker." in low or "pedestrian" in low:
        return "pedestrian"
    if "ambulance" in low:
        return "ambulance"
    if "carlacola" in low or "fuso" in low or "truck" in low:
        return "truck"
    if "firetruck" in low:
        return "firetruck"
    if "sprinter" in low or "van" in low:
        return "van"
    if "taxi" in low:
        return "taxi"
    if "police" in low or "cop" in low:
        return "patrol car"
    return "sedan"


def _summarize_gt_events(ep_dir: Path) -> str:
    """Extract concise actor and impulse summary from `gt_events.json` if present."""
    events_path = ep_dir / "gt_events.json"
    if not events_path.is_file():
        return ""
    try:
        events = json.loads(events_path.read_text(encoding="utf-8"))
    except Exception:
        return ""
    if not events:
        return ""
    strongest = max(events, key=lambda e: float(e.get("impulse_intensity", 0.0)))
    a1 = _clean_actor_label(str(strongest.get("actor_type", "vehicle")))
    a2 = _clean_actor_label(str(strongest.get("other_actor_type", "vehicle")))
    impulse = float(strongest.get("impulse_intensity", 0.0))
    if impulse > 0.0:
        return f"collision between {a1} and {a2} (impulse {impulse:.0f} N*s)"
    return f"contact involving {a1} and {a2}"


def _build_varied_observation(
    *,
    episode_id: str,
    cam_id: str,
    scenario_type: str,
    stance: str,
    event_summary: str,
    sensor_status: str,
) -> str:
    """Generate concise, varied descriptions tied to `incident_type` and `gt_events.json`."""
    idx = int(hashlib.md5(f"{episode_id}:{cam_id}".encode("utf-8")).hexdigest()[:8], 16)
    if stance == "not_visible":
        if sensor_status == "missing":
            return f"{cam_id}: camera feed missing or black; unable to observe junction."
        return f"{cam_id}: target actors severely occluded or obscured; visibility insufficient."

    if stance == "supports":
        if event_summary:
            templates = [
                f"{cam_id}: {event_summary} observed during {scenario_type} incident.",
                f"{cam_id}: visual evidence confirms {scenario_type} with {event_summary}.",
                f"{cam_id}: detected {event_summary} in junction consistent with {scenario_type}.",
            ]
        elif scenario_type == "stalled_vehicle":
            templates = [
                f"{cam_id}: stationary vehicle blocking active intersection lane with queuing traffic.",
                f"{cam_id}: stalled vehicle stopped inside junction lane causing upstream buildup.",
            ]
        elif scenario_type == "occluded_crash":
            templates = [
                f"{cam_id}: impact and abrupt deceleration observed near heavy vehicle in junction.",
                f"{cam_id}: collision cues visible beside large truck inside intersection.",
            ]
        elif scenario_type == "pedestrian_hit":
            templates = [
                f"{cam_id}: pedestrian struck by oncoming vehicle at intersection crosswalk.",
                f"{cam_id}: vehicle-pedestrian collision observed in crosswalk zone.",
            ]
        else:
            templates = [
                f"{cam_id}: observed {scenario_type} anomaly inside intersection.",
                f"{cam_id}: visual trajectory confirms {scenario_type} event.",
            ]
        return templates[idx % len(templates)]

    # stance == "contradicts" (clear observation showing no incident)
    if scenario_type == "near_miss":
        templates = [
            f"{cam_id}: vehicles execute emergency swerve/braking with zero contact; no collision.",
            f"{cam_id}: close approach resolved safely without impact in junction.",
        ]
    elif scenario_type == "sudden_braking_no_crash":
        templates = [
            f"{cam_id}: vehicle brakes sharply at junction and stops cleanly with no collision.",
            f"{cam_id}: hard deceleration observed with safe separation and zero impact.",
        ]
    else:
        templates = [
            f"{cam_id}: normal intersection traffic flow with no {scenario_type} observed.",
            f"{cam_id}: vehicles traverse junction safely without incident.",
            f"{cam_id}: clear traffic movement; no collision or blockage detected.",
        ]
    return templates[idx % len(templates)]


def _infer_static_camera_metadata(
    ep_dir: Path,
    cam_id: str,
    scenario_type: str,
    label: int,
) -> dict[str, Any]:
    """Infer stance, sensor_status, and visible boxes quickly from episode manifests."""
    deg_manifest_path = ep_dir / "degradation_manifest.json"
    manifest_status = "ok"
    degradation_name = "clean"
    if deg_manifest_path.is_file():
        try:
            deg_m = json.loads(deg_manifest_path.read_text(encoding="utf-8"))
            manifest_status = str(deg_m.get("camera_status", {}).get(cam_id, "ok"))
            degradation_name = str(
                deg_m.get("weather_preset") or deg_m.get("corruption") or "degraded"
            )
        except Exception:
            pass

    cam_dir = ep_dir / cam_id
    pngs = sorted(cam_dir.glob("*.png")) if cam_dir.is_dir() else []
    if not pngs:
        manifest_status = "missing"
    elif manifest_status == "ok":
        # Fast strided check on middle frame so black/dropped feeds without manifest are caught
        try:
            with Image.open(pngs[len(pngs) // 2]) as im:
                import numpy as np

                arr = np.asarray(im.convert("RGB"), dtype=np.float32)[::8, ::8]
                if float(arr.mean()) < 2.0 and float(arr.std()) < 2.0:
                    manifest_status = "missing"
        except Exception:
            manifest_status = "missing"

    # Extract best frame's visible boxes across gt_boxes.json
    visible_objs: list[dict[str, Any]] = []
    all_occluded = False
    gt_boxes_path = ep_dir / "gt_boxes.json"
    if gt_boxes_path.is_file():
        try:
            gt_frames = json.loads(gt_boxes_path.read_text(encoding="utf-8"))
        except Exception:
            gt_frames = []
        best_vis: list[dict[str, Any]] = []
        saw_any_box = False
        for frame_entry in gt_frames:
            cam_boxes = frame_entry.get("cameras", {}).get(cam_id, [])
            if cam_boxes:
                saw_any_box = True
            frame_vis = [
                {
                    "track_id": int(box["track_id"]),
                    "class": str(box["class"]),
                    "bbox": [round(float(v), 1) for v in box["bbox"]],
                }
                for box in cam_boxes
                if box.get("visibility", "visible") == "visible"
            ]
            if len(frame_vis) > len(best_vis):
                best_vis = frame_vis
        visible_objs = best_vis[:8]
        if saw_any_box and not visible_objs:
            all_occluded = True

    if manifest_status == "missing" or all_occluded:
        stance = "not_visible"
    elif label == 1:
        stance = "supports"
    else:
        stance = "contradicts"

    return {
        "manifest_status": manifest_status,
        "degradation_name": degradation_name,
        "visible_objs": visible_objs,
        "all_occluded": all_occluded,
        "stance": stance,
        "event_summary": _summarize_gt_events(ep_dir),
    }


def _balance_samples_by_stance(
    samples: list[dict[str, Any]],
    *,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Balance samples to ~40% supports / 40% contradicts / 20% not_visible."""
    by_stance: dict[str, list[dict[str, Any]]] = {
        "supports": [],
        "contradicts": [],
        "not_visible": [],
    }
    for s in samples:
        by_stance[s["stance"]].append(s)

    sup = by_stance["supports"]
    con = by_stance["contradicts"]
    nv = by_stance["not_visible"]
    rng = random.Random(seed)

    # Target equal counts for supports & contradicts (~40% each) and half that for not_visible (~20%)
    target_major = max(len(sup), len(con), 1)
    balanced: list[dict[str, Any]] = []

    for bucket in (sup, con):
        if not bucket:
            continue
        if len(bucket) >= target_major:
            balanced.extend(rng.sample(bucket, target_major))
        else:
            reps = (target_major // len(bucket))
            rem = target_major % len(bucket)
            balanced.extend(bucket * reps + rng.sample(bucket, rem))

    if nv:
        target_nv = max(1, int(round(0.5 * target_major)))
        if len(nv) >= target_nv:
            balanced.extend(rng.sample(nv, target_nv))
        else:
            reps = (target_nv // len(nv))
            rem = target_nv % len(nv)
            balanced.extend(nv * reps + rng.sample(nv, rem))

    rng.shuffle(balanced)
    return balanced


def format_stance_distribution(samples: Sequence[dict[str, Any]], label: str) -> str:
    """Format exact stance counts and percentages for console/log auditing."""
    counts = Counter(s["stance"] for s in samples)
    total = max(1, len(samples))
    return (
        f"[{label}] Stance distribution (total={len(samples)}): "
        f"supports={counts['supports']} ({counts['supports'] / total:.1%}), "
        f"contradicts={counts['contradicts']} ({counts['contradicts'] / total:.1%}), "
        f"not_visible={counts['not_visible']} ({counts['not_visible'] / total:.1%})"
    )


class CarlaEvidenceDataset(Dataset[dict[str, Any]]):
    """Per-camera training/validation dataset pairing clips with EvidenceRecord JSON."""

    def __init__(
        self,
        split_path: str | Path,
        *,
        num_frames: int = 4,
        model_name: str = "qwen3-vl-4b",
        balance_classes: bool = False,
        seed: int = 42,
    ) -> None:
        self.num_frames = num_frames
        self.model_name = model_name
        episodes = json.loads(Path(split_path).read_text(encoding="utf-8"))
        raw_samples: list[dict[str, Any]] = []

        for ep in episodes:
            ep_dir = Path(ep["episode_dir"])
            scen_type = str(ep["scenario_type"])
            label = int(ep["label"])
            for cam_id in ep.get("camera_ids", ["CAM01", "CAM02", "CAM03", "CAM04"]):
                cam_str = str(cam_id)
                meta_info = _infer_static_camera_metadata(
                    ep_dir, cam_str, scen_type, label
                )
                raw_samples.append(
                    {
                        "episode_id": str(ep["episode_id"]),
                        "episode_dir": ep_dir,
                        "camera_id": cam_str,
                        "scenario_type": scen_type,
                        "label": label,
                        **meta_info,
                    }
                )

        self.raw_stance_counts = dict(Counter(s["stance"] for s in raw_samples))
        raw_msg = format_stance_distribution(raw_samples, f"Audit {Path(split_path).name} raw")
        LOGGER.info(raw_msg)
        print(raw_msg, flush=True)

        if balance_classes and raw_samples:
            self.samples = _balance_samples_by_stance(raw_samples, seed=seed)
            bal_msg = format_stance_distribution(
                self.samples, f"Audit {Path(split_path).name} balanced"
            )
            LOGGER.info(bal_msg)
            print(bal_msg, flush=True)
        else:
            self.samples = raw_samples
        self.stance_counts = dict(Counter(s["stance"] for s in self.samples))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> dict[str, Any]:
        item = self.samples[index]
        ep_dir: Path = item["episode_dir"]
        cam_id: str = item["camera_id"]
        frames = sample_uniform_frames(ep_dir / cam_id, num_frames=self.num_frames)
        quality, computed_status = compute_clip_quality(frames)

        # Honor explicit missing status from degradation_manifest or black frames
        sensor_status = (
            "missing"
            if item["manifest_status"] == "missing" or computed_status == "missing"
            else (
                "degraded"
                if item["manifest_status"] == "degraded" or computed_status == "degraded"
                else "ok"
            )
        )

        # Only assign not_visible for missing feeds, severe visual occlusion/blur, or occluded gt_boxes
        severe_visual_loss = quality.occlusion >= 0.65 or quality.blur >= 0.85
        if sensor_status == "missing" or item["all_occluded"] or severe_visual_loss:
            stance = "not_visible"
            conf = 0.0 if sensor_status == "missing" else 0.25
        elif item["label"] == 1:
            stance = "supports"
            conf = 0.90 if sensor_status == "ok" else 0.75
        else:
            stance = "contradicts"
            conf = 0.88 if sensor_status == "ok" else 0.72

        obs = _build_varied_observation(
            episode_id=item["episode_id"],
            cam_id=cam_id,
            scenario_type=item["scenario_type"],
            stance=stance,
            event_summary=item["event_summary"],
            sensor_status=sensor_status,
        )

        record = EvidenceRecord.model_validate(
            {
                "incident_id": item["episode_id"],
                "dataset": "carla",
                "camera_id": cam_id,
                "t_start": 0.0,
                "t_end": 8.0,
                "incident_type": item["scenario_type"],
                "observation": obs,
                "stance": stance,
                "objects": item["visible_objs"],
                "confidence": conf,
                "quality": quality.to_dict(),
                "sensor_status": sensor_status,
                "model": self.model_name,
            }
        )
        return {
            "frames": frames,
            "camera_id": cam_id,
            "incident_type": item["scenario_type"],
            "stance": stance,
            "target_json": record.to_json(indent=None, by_alias=True),
        }


def _encode_sample(processor: Any, sample: dict[str, Any], max_length: int = 2048) -> dict[str, torch.Tensor]:
    """Encode sampled frames + prompt + ground-truth JSON target for causal LM loss."""
    images: list[Image.Image] = []
    for p in sample["frames"]:
        with Image.open(p) as im:
            images.append(im.convert("RGB"))
    prompt = (
        f"Analyze camera {sample['camera_id']} for '{sample['incident_type']}' "
        "and output strict EvidenceRecord JSON."
    )
    user_msg = {
        "role": "user",
        "content": [*[{"type": "image", "image": im} for im in images], {"type": "text", "text": prompt}],
    }
    full_msgs = [user_msg, {"role": "assistant", "content": [{"type": "text", "text": sample["target_json"]}]}]

    prompt_text = processor.apply_chat_template([user_msg], tokenize=False, add_generation_prompt=True)
    full_text = processor.apply_chat_template(full_msgs, tokenize=False, add_generation_prompt=False)

    prompt_ids = processor(text=[prompt_text], images=images, return_tensors="pt")["input_ids"]
    encoded = processor(
        text=[full_text],
        images=images,
        truncation=True,
        max_length=max_length,
        return_tensors="pt",
    )
    labels = encoded["input_ids"].clone()
    prompt_len = min(prompt_ids.shape[1], labels.shape[1])
    labels[:, :prompt_len] = -100
    encoded["labels"] = labels
    return encoded


def build_qlora_load_kwargs(cfg: QLoRAConfig) -> tuple[dict[str, Any], dict[str, Any]]:
    """Build 4-bit NF4 + hybrid GPU/CPU offload kwargs for 8GB VRAM + 16GB RAM."""
    compute_dtype = torch.bfloat16 if cfg.bf16 else torch.float16
    bnb_kwargs: dict[str, Any] = {
        "load_in_4bit": True,
        "bnb_4bit_quant_type": "nf4",
        "bnb_4bit_compute_dtype": compute_dtype,
        "bnb_4bit_use_double_quant": True,
        "llm_int8_enable_fp32_cpu_offload": True,
    }
    load_kwargs: dict[str, Any] = {
        "device_map": "auto",
        "max_memory": dict(cfg.max_memory)
        if torch.cuda.is_available()
        else {"cpu": cfg.max_memory.get("cpu", "14GiB")},
        "low_cpu_mem_usage": True,
        "torch_dtype": compute_dtype,
    }
    return bnb_kwargs, load_kwargs


def freeze_vision_encoder(model: torch.nn.Module) -> int:
    """Freeze all visual/vision_tower parameters so LoRA trains strictly on LLM layers."""
    frozen = 0
    for name, param in model.named_parameters():
        if "visual" in name or "vision" in name:
            param.requires_grad = False
            frozen += 1
    return frozen


def build_qlora_optimizer(model: torch.nn.Module, cfg: QLoRAConfig) -> torch.optim.Optimizer:
    """Instantiate configured optimizer (defaulting to `paged_adamw_8bit`)."""
    trainable = [p for p in model.parameters() if p.requires_grad]
    optim_name = cfg.optim.strip().lower()
    if optim_name == "paged_adamw_8bit":
        try:
            from bitsandbytes.optim import PagedAdamW8bit

            return PagedAdamW8bit(
                trainable, lr=cfg.learning_rate, weight_decay=cfg.weight_decay
            )
        except Exception as exc:
            LOGGER.warning(
                "Falling back to torch.optim.AdamW because PagedAdamW8bit is unavailable: %s",
                exc,
            )
    elif optim_name == "adamw_8bit":
        try:
            from bitsandbytes.optim import AdamW8bit

            return AdamW8bit(
                trainable, lr=cfg.learning_rate, weight_decay=cfg.weight_decay
            )
        except Exception as exc:
            LOGGER.warning(
                "Falling back to torch.optim.AdamW because AdamW8bit is unavailable: %s",
                exc,
            )
    return torch.optim.AdamW(
        trainable, lr=cfg.learning_rate, weight_decay=cfg.weight_decay
    )


def save_training_checkpoint(
    checkpoint_dir: Path,
    model: Any,
    processor: Any,
    optimizer: torch.optim.Optimizer,
    *,
    epoch: int,
    batch_idx: int,
    global_step: int,
    epoch_completed: bool,
    best_val_loss: float,
    total_train: float = 0.0,
    n_train: int = 0,
) -> Path:
    """Persist LoRA adapter weights, optimizer state, and `trainer_state.json`."""
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(checkpoint_dir))
    if processor is not None and hasattr(processor, "save_pretrained"):
        processor.save_pretrained(str(checkpoint_dir))
    torch.save(optimizer.state_dict(), checkpoint_dir / "optimizer.pt")

    state = {
        "epoch": int(epoch),
        "batch_idx": int(batch_idx),
        "global_step": int(global_step),
        "epoch_completed": bool(epoch_completed),
        "best_val_loss": float(best_val_loss),
        "total_train": float(total_train),
        "n_train": int(n_train),
    }
    state_path = checkpoint_dir / "trainer_state.json"
    tmp_path = checkpoint_dir / "trainer_state.json.tmp"
    tmp_path.write_text(json.dumps(state, indent=2), encoding="utf-8")
    tmp_path.replace(state_path)
    return checkpoint_dir


def resolve_resume_state(checkpoint_dir: Path) -> dict[str, Any] | None:
    """Load `trainer_state.json` and compute `(start_epoch, start_batch_idx, ...)`."""
    state_path = checkpoint_dir / "trainer_state.json"
    if not state_path.is_file():
        return None
    raw = json.loads(state_path.read_text(encoding="utf-8"))
    saved_epoch = int(raw["epoch"])
    saved_batch_idx = int(raw.get("batch_idx", -1))
    epoch_completed = bool(raw.get("epoch_completed", False))

    if epoch_completed:
        start_epoch = saved_epoch + 1
        start_batch_idx = 0
        total_train = 0.0
        n_train = 0
    else:
        start_epoch = saved_epoch
        start_batch_idx = saved_batch_idx + 1
        total_train = float(raw.get("total_train", 0.0))
        n_train = int(raw.get("n_train", 0))

    return {
        "start_epoch": start_epoch,
        "start_batch_idx": start_batch_idx,
        "global_step": int(raw.get("global_step", 0)),
        "best_val_loss": float(raw.get("best_val_loss", float("inf"))),
        "total_train": total_train,
        "n_train": n_train,
    }


def train_qlora(
    cfg: QLoRAConfig,
    *,
    save_every: int = 25,
    resume: bool = False,
) -> Path:
    """Run 4-bit QLoRA fine-tuning strictly on `train_split` and validate on `val_split`."""
    from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoProcessor, BitsAndBytesConfig

    try:
        from transformers import Qwen3VLForConditionalGeneration as VLMClass
    except ImportError:  # pragma: no cover
        from transformers import AutoModelForImageTextToText as VLMClass

    torch.manual_seed(cfg.seed)
    out_dir = Path(cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    latest_dir = out_dir / "latest"
    resume_state = resolve_resume_state(latest_dir) if resume else None

    bnb_kwargs, load_kwargs = build_qlora_load_kwargs(cfg)
    bnb_config = BitsAndBytesConfig(**bnb_kwargs)
    processor = AutoProcessor.from_pretrained(
        cfg.model_name,
        min_pixels=cfg.min_pixels,
        max_pixels=cfg.max_pixels,
    )
    base_model = VLMClass.from_pretrained(
        cfg.model_name,
        quantization_config=bnb_config,
        **load_kwargs,
    )
    freeze_vision_encoder(base_model)
    base_model = prepare_model_for_kbit_training(base_model)
    if cfg.gradient_checkpointing:
        base_model.gradient_checkpointing_enable()
        if hasattr(base_model, "enable_input_require_grads"):
            base_model.enable_input_require_grads()

    if resume_state is not None:
        LOGGER.info(
            "Resuming LoRA adapter from %s (epoch=%d, batch_idx=%d, global_step=%d)",
            latest_dir,
            resume_state["start_epoch"],
            resume_state["start_batch_idx"],
            resume_state["global_step"],
        )
        model = PeftModel.from_pretrained(base_model, str(latest_dir), is_trainable=True)
    else:
        lora_cfg = LoraConfig(
            r=cfg.lora_r,
            lora_alpha=cfg.lora_alpha,
            lora_dropout=cfg.lora_dropout,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=list(cfg.target_modules),
        )
        model = get_peft_model(base_model, lora_cfg)

    freeze_vision_encoder(model)
    optimizer = build_qlora_optimizer(model, cfg)
    if resume_state is not None and (latest_dir / "optimizer.pt").is_file():
        opt_state = torch.load(
            latest_dir / "optimizer.pt", map_location="cpu", weights_only=False
        )
        optimizer.load_state_dict(opt_state)

    train_ds = CarlaEvidenceDataset(
        cfg.train_split,
        num_frames=cfg.num_frames_per_clip,
        model_name=cfg.model_name,
        balance_classes=True,
        seed=cfg.seed,
    )
    val_ds = CarlaEvidenceDataset(
        cfg.val_split,
        num_frames=cfg.num_frames_per_clip,
        model_name=cfg.model_name,
        balance_classes=False,
        seed=cfg.seed,
    )

    log_dir = Path(cfg.log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    csv_path = log_dir / "training_metrics.csv"

    writer: Any = None
    try:
        from torch.utils.tensorboard import SummaryWriter

        writer = SummaryWriter(log_dir=str(log_dir))
    except Exception:
        writer = None

    amp_dtype = torch.bfloat16 if cfg.bf16 else torch.float16
    device = next(model.parameters()).device
    start_epoch = resume_state["start_epoch"] if resume_state is not None else 1
    best_val_loss = resume_state["best_val_loss"] if resume_state is not None else float("inf")
    global_step = resume_state["global_step"] if resume_state is not None else 0

    csv_exists = resume_state is not None and csv_path.is_file() and csv_path.stat().st_size > 0
    csv_mode = "a" if csv_exists else "w"

    with csv_path.open(csv_mode, newline="", encoding="utf-8") as csv_file:
        csv_writer = csv.writer(csv_file)
        if not csv_exists:
            csv_writer.writerow(["epoch", "train_loss", "val_loss"])

        for epoch in range(start_epoch, cfg.num_train_epochs + 1):
            model.train()
            optimizer.zero_grad()

            if resume_state is not None and epoch == start_epoch:
                initial_batch_idx = min(resume_state["start_batch_idx"], len(train_ds))
                total_train = resume_state["total_train"]
                n_train = resume_state["n_train"]
            else:
                initial_batch_idx = 0
                total_train = 0.0
                n_train = 0

            train_iter = islice(enumerate(train_ds), initial_batch_idx, None)
            train_pbar = tqdm(
                train_iter,
                initial=initial_batch_idx,
                total=len(train_ds),
                desc=f"Epoch {epoch}/{cfg.num_train_epochs} [train]",
                unit="clip",
                dynamic_ncols=True,
            )
            last_batch_idx = initial_batch_idx - 1
            for batch_idx, sample in train_pbar:
                last_batch_idx = batch_idx
                if not sample["frames"]:
                    continue
                batch = _encode_sample(processor, sample, max_length=cfg.max_seq_length)
                batch = {k: v.to(device) for k, v in batch.items()}
                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=torch.cuda.is_available()):
                    raw_loss = model(**batch).loss
                    loss = raw_loss / cfg.gradient_accumulation_steps
                loss.backward()
                step_loss = float(raw_loss.item())
                total_train += step_loss
                n_train += 1
                global_step += 1

                clips_done = batch_idx + 1
                if clips_done % cfg.gradient_accumulation_steps == 0 or clips_done == len(train_ds):
                    optimizer.step()
                    optimizer.zero_grad()

                lr = float(optimizer.param_groups[0]["lr"])
                vram = (
                    float(torch.cuda.memory_allocated() / (1024**3))
                    if torch.cuda.is_available()
                    else 0.0
                )
                train_pbar.set_postfix(
                    loss=f"{step_loss:.4f}",
                    lr=f"{lr:.2e}",
                    vram_gb=f"{vram:.2f}",
                )

                del batch, raw_loss, loss
                if clips_done % cfg.gradient_accumulation_steps == 0:
                    gc.collect()
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()

                if save_every > 0 and clips_done % save_every == 0:
                    save_training_checkpoint(
                        latest_dir,
                        model,
                        processor,
                        optimizer,
                        epoch=epoch,
                        batch_idx=batch_idx,
                        global_step=global_step,
                        epoch_completed=False,
                        best_val_loss=best_val_loss,
                        total_train=total_train,
                        n_train=n_train,
                    )

            train_loss = total_train / max(1, n_train)

            model.eval()
            total_val = 0.0
            n_val = 0
            val_pbar = tqdm(
                val_ds,
                total=len(val_ds),
                desc=f"Epoch {epoch}/{cfg.num_train_epochs} [val]",
                unit="clip",
                dynamic_ncols=True,
            )
            with torch.no_grad():
                for sample in val_pbar:
                    if not sample["frames"]:
                        continue
                    batch = _encode_sample(processor, sample, max_length=cfg.max_seq_length)
                    batch = {k: v.to(device) for k, v in batch.items()}
                    with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=torch.cuda.is_available()):
                        v_loss = model(**batch).loss
                    val_step_loss = float(v_loss.item())
                    total_val += val_step_loss
                    n_val += 1
                    vram = (
                        float(torch.cuda.memory_allocated() / (1024**3))
                        if torch.cuda.is_available()
                        else 0.0
                    )
                    val_pbar.set_postfix(
                        loss=f"{val_step_loss:.4f}",
                        vram_gb=f"{vram:.2f}",
                    )
                    del batch, v_loss
            val_loss = total_val / max(1, n_val)

            csv_writer.writerow([epoch, f"{train_loss:.6f}", f"{val_loss:.6f}"])
            csv_file.flush()
            if writer is not None:
                writer.add_scalar("loss/train", train_loss, epoch)
                writer.add_scalar("loss/val", val_loss, epoch)

            epoch_msg = (
                f"Epoch {epoch}/{cfg.num_train_epochs} | "
                f"train_loss={train_loss:.4f} | val_loss={val_loss:.4f}"
            )
            LOGGER.info(epoch_msg)
            print(epoch_msg, flush=True)

            epoch_dir = out_dir / f"epoch_{epoch}"
            model.save_pretrained(str(epoch_dir))
            processor.save_pretrained(str(epoch_dir))

            if val_loss <= best_val_loss:
                best_val_loss = val_loss
                model.save_pretrained(str(out_dir / "best_adapter"))
                processor.save_pretrained(str(out_dir / "best_adapter"))

            save_training_checkpoint(
                latest_dir,
                model,
                processor,
                optimizer,
                epoch=epoch,
                batch_idx=max(0, last_batch_idx),
                global_step=global_step,
                epoch_completed=True,
                best_val_loss=best_val_loss,
                total_train=0.0,
                n_train=0,
            )

    model.save_pretrained(str(out_dir / "final_adapter"))
    if writer is not None:
        writer.close()
    return out_dir


def main(argv: Sequence[str] | None = None) -> None:
    """CLI entrypoint for Qwen3-VL QLoRA fine-tuning."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    parser = argparse.ArgumentParser(description="QLoRA fine-tuning for Qwen3-VL-Instruct.")
    parser.add_argument("--config", default="configs/vlm_qlora.yaml", help="Path to QLoRA YAML.")
    parser.add_argument(
        "--model-id",
        default=None,
        help="Optional HuggingFace model override (e.g., Qwen/Qwen3-VL-8B-Instruct on 16GB+ GPUs).",
    )
    parser.add_argument(
        "--save-every",
        type=int,
        default=25,
        help="Save mid-epoch checkpoint to latest/ every N clips (default: 25).",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume training from checkpoints/.../latest/trainer_state.json if available.",
    )
    args = parser.parse_args(argv)
    cfg = load_qlora_config(args.config)
    if args.model_id:
        cfg = dataclasses.replace(cfg, model_name=args.model_id)
    out = train_qlora(cfg, save_every=args.save_every, resume=args.resume)
    print(f"Saved QLoRA adapters to: {out}")


if __name__ == "__main__":  # pragma: no cover
    main()

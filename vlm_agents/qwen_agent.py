"""4-bit Qwen3-VL-8B camera perception agent and visual quality estimator.

Each camera view (`CAM01`..`CAM04`) is evaluated strictly independently over
8 uniformly sampled frames and serialized into `evidence.schema.EvidenceRecord`.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from evidence.schema import (
    DetectedObject,
    EvidenceRecord,
    QualityMetrics,
    SensorStatusType,
)

DEFAULT_MODEL_ID = "Qwen/Qwen3-VL-8B-Instruct"
DEFAULT_MIN_PIXELS = 128 * 28 * 28
DEFAULT_MAX_PIXELS = 256 * 28 * 28
DEFAULT_MAX_MEMORY: dict[int | str, str] = {0: "6.5GiB", "cpu": "14GiB"}

_SYSTEM_PROMPT = (
    "You are a roadside CCTV traffic incident verification agent analyzing ONE camera view.\n"
    "Inspect the 8 ordered frames from this single camera and output STRICT JSON only.\n"
    "CRITICAL STANCE RULES:\n"
    "- 'supports': you directly observe visual evidence of the queried incident.\n"
    "- 'contradicts': you clearly observe the scene/junction and see normal/safe traffic with NO incident.\n"
    "- 'not_visible': the view is occluded, out of frame, dark/black, or cannot verify either way "
    "(NEVER collapse 'not_visible' into 'contradicts').\n"
    "Output keys: observation (str), stance ('supports'|'contradicts'|'not_visible'), "
    "confidence (float 0..1), objects (list of {track_id: int, class: str, bbox: [x1,y1,x2,y2]})."
)


def sample_uniform_frames(
    camera_dir: str | Path,
    num_frames: int = 8,
) -> list[Path]:
    """Sample up to `num_frames` uniformly spaced PNG frames from one camera directory."""
    cam_path = Path(camera_dir)
    if not cam_path.is_dir():
        return []
    pngs = sorted(cam_path.glob("*.png"))
    if not pngs:
        return []
    if len(pngs) <= num_frames:
        return pngs
    indices = np.linspace(0, len(pngs) - 1, num=num_frames, dtype=int)
    return [pngs[int(i)] for i in indices]


def _laplacian_variance(gray: np.ndarray) -> float:
    """Compute discrete 2D Laplacian variance as a sharpness measure."""
    if gray.shape[0] < 3 or gray.shape[1] < 3:
        return 0.0
    center = gray[1:-1, 1:-1]
    lap = (
        gray[:-2, 1:-1]
        + gray[2:, 1:-1]
        + gray[1:-1, :-2]
        + gray[1:-1, 2:]
        - 4.0 * center
    )
    return float(np.var(lap))


def compute_clip_quality(
    frame_paths: Sequence[str | Path],
    *,
    blur_ref_variance: float = 120.0,
) -> tuple[QualityMetrics, SensorStatusType]:
    """Compute normalized visual `blur`, `occlusion` proxy, and `sensor_status`.

    - Frames that are missing or entirely black (`mean < 2.0` and `std < 2.0`)
      yield `sensor_status="missing"`.
    - Sharpness is measured via Laplacian variance and normalized into `[0, 1]`.
    """
    if not frame_paths:
        return QualityMetrics(blur=1.0, occlusion=1.0), "missing"

    lap_vars: list[float] = []
    occlusion_proxies: list[float] = []
    black_count = 0

    for fp in frame_paths:
        path = Path(fp)
        if not path.is_file():
            black_count += 1
            continue
        with Image.open(path) as im:
            rgb = np.asarray(im.convert("RGB"), dtype=np.float32)

        if float(np.mean(rgb)) < 2.0 and float(np.std(rgb)) < 2.0:
            black_count += 1
            continue

        gray = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]
        # Downsample large 720p+ frames 2x for fast, noise-robust Laplacian variance
        step = 2 if gray.shape[0] > 360 else 1
        gray_ds = gray[::step, ::step]
        lap_vars.append(_laplacian_variance(gray_ds))

        # Occlusion/darkness proxy: fraction of very dark or flat low-contrast patches
        dark_frac = float(np.mean(gray_ds < 18.0))
        occlusion_proxies.append(min(1.0, dark_frac * 1.25))

    n_total = len(frame_paths)
    if black_count == n_total or not lap_vars:
        return QualityMetrics(blur=1.0, occlusion=1.0), "missing"

    mean_var = float(np.mean(lap_vars))
    blur_score = float(1.0 / (1.0 + (mean_var / max(1e-6, blur_ref_variance))))
    blur_score = max(0.0, min(1.0, round(blur_score, 4)))

    drop_fraction = black_count / float(n_total)
    occ_raw = float(np.mean(occlusion_proxies)) if occlusion_proxies else 0.0
    occlusion_score = max(0.0, min(1.0, round(max(occ_raw, drop_fraction), 4)))

    if black_count > 0 or blur_score >= 0.45 or occlusion_score >= 0.50:
        status: SensorStatusType = "degraded"
    else:
        status = "ok"

    return QualityMetrics(blur=blur_score, occlusion=occlusion_score), status


def _extract_json_blob(raw_text: str) -> dict[str, Any]:
    """Extract the first JSON object from VLM text output, stripping code fences."""
    cleaned = raw_text.strip()
    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, flags=re.DOTALL)
    if fence_match:
        cleaned = fence_match.group(1)
    else:
        brace_match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
        if brace_match:
            cleaned = brace_match.group(0)
    parsed = json.loads(cleaned)
    if not isinstance(parsed, dict):
        raise ValueError("Extracted JSON root must be a dictionary.")
    return parsed


def parse_vlm_json_response(
    raw_text: str,
    *,
    incident_id: str,
    camera_id: str,
    t_start: float,
    t_end: float,
    incident_type: str,
    quality: QualityMetrics,
    sensor_status: SensorStatusType,
    model_name: str = DEFAULT_MODEL_ID,
    dataset: str = "carla",
) -> EvidenceRecord:
    """Parse VLM JSON text into a strict `EvidenceRecord` with malformed-output fallback."""
    try:
        payload = _extract_json_blob(raw_text)
        # Allow VLM to return either full EvidenceRecord fields or partial perception fields
        stance_raw = str(payload.get("stance", "not_visible")).strip()
        if stance_raw not in ("supports", "contradicts", "not_visible"):
            raise ValueError(f"Invalid stance {stance_raw!r}")

        conf_raw = float(payload.get("confidence", 0.0))
        conf = max(0.0, min(1.0, conf_raw))

        obs = str(payload.get("observation", "")).strip()
        objs_raw = payload.get("objects", [])
        objs: list[dict[str, Any]] = []
        if isinstance(objs_raw, list):
            for idx, obj in enumerate(objs_raw):
                if not isinstance(obj, dict):
                    continue
                bbox = obj.get("bbox", [0, 0, 0, 0])
                if not isinstance(bbox, list) or len(bbox) != 4:
                    continue
                x1, y1, x2, y2 = [max(0.0, float(v)) for v in bbox]
                if x2 < x1:
                    x1, x2 = x2, x1
                if y2 < y1:
                    y1, y2 = y2, y1
                objs.append(
                    DetectedObject(
                        track_id=max(0, int(obj.get("track_id", idx))),
                        object_class=str(obj.get("class", obj.get("object_class", "object")) or "object"),
                        bbox=[x1, y1, x2, y2],
                    ).to_dict(by_alias=True)
                )

        return EvidenceRecord.model_validate(
            {
                "incident_id": incident_id,
                "dataset": dataset,
                "camera_id": camera_id,
                "t_start": float(t_start),
                "t_end": float(max(t_start, t_end)),
                "incident_type": incident_type,
                "observation": obs or "no observation text provided",
                "stance": stance_raw,
                "objects": objs,
                "confidence": conf,
                "quality": quality.to_dict(),
                "sensor_status": sensor_status,
                "model": model_name,
            }
        )
    except Exception as exc:
        snippet = raw_text.strip().replace("\n", " ")[:160]
        return EvidenceRecord(
            incident_id=incident_id,
            dataset=dataset,
            camera_id=camera_id,
            t_start=float(t_start),
            t_end=float(max(t_start, t_end)),
            incident_type=incident_type,
            observation=f"MALFORMED_VLM_OUTPUT ({type(exc).__name__}): {snippet}",
            stance="not_visible",
            objects=[],
            confidence=0.0,
            quality=quality,
            sensor_status=sensor_status,
            model=model_name,
        )


class Qwen3VLAgent:
    """Single-camera 4-bit NF4 Qwen3-VL-8B-Instruct evidence extractor."""

    def __init__(
        self,
        model_id: str = DEFAULT_MODEL_ID,
        *,
        adapter_path: str | Path | None = None,
        num_frames: int = 8,
        max_new_tokens: int = 384,
        min_pixels: int = DEFAULT_MIN_PIXELS,
        max_pixels: int = DEFAULT_MAX_PIXELS,
        max_memory: dict[int | str, str] | None = None,
        inference_fn: Callable[[list[Path], str], str] | None = None,
    ) -> None:
        self.model_id = model_id
        self.adapter_path = Path(adapter_path) if adapter_path else None
        self.num_frames = num_frames
        self.max_new_tokens = max_new_tokens
        self.min_pixels = min_pixels
        self.max_pixels = max_pixels
        self.max_memory = dict(max_memory) if max_memory is not None else dict(DEFAULT_MAX_MEMORY)
        self._inference_fn = inference_fn
        self._model: Any = None
        self._processor: Any = None

    def build_quantization_and_load_kwargs(self) -> tuple[dict[str, Any], dict[str, Any]]:
        """Build 4-bit NF4 + hybrid GPU/CPU offload kwargs for 8GB VRAM + 16GB RAM."""
        import torch

        bnb_kwargs: dict[str, Any] = {
            "load_in_4bit": True,
            "bnb_4bit_quant_type": "nf4",
            "bnb_4bit_use_double_quant": True,
            "bnb_4bit_compute_dtype": torch.bfloat16,
            "llm_int8_enable_fp32_cpu_offload": True,
        }
        load_kwargs: dict[str, Any] = {
            "device_map": "auto",
            "max_memory": dict(self.max_memory)
            if torch.cuda.is_available()
            else {"cpu": self.max_memory.get("cpu", "14GiB")},
            "low_cpu_mem_usage": True,
            "torch_dtype": torch.bfloat16,
        }
        return bnb_kwargs, load_kwargs

    def load_model(self) -> None:
        """Lazy-load 4-bit NF4 Qwen3-VL with hybrid GPU+CPU offload (8GB VRAM safe)."""
        if self._model is not None or self._inference_fn is not None:
            return

        from transformers import AutoProcessor, BitsAndBytesConfig

        try:
            from transformers import Qwen3VLForConditionalGeneration as VLMClass
        except ImportError:  # pragma: no cover - fallback for transformers aliases
            from transformers import AutoModelForImageTextToText as VLMClass

        bnb_kwargs, load_kwargs = self.build_quantization_and_load_kwargs()
        bnb_config = BitsAndBytesConfig(**bnb_kwargs)
        self._processor = AutoProcessor.from_pretrained(
            self.model_id,
            min_pixels=self.min_pixels,
            max_pixels=self.max_pixels,
        )
        model = VLMClass.from_pretrained(
            self.model_id,
            quantization_config=bnb_config,
            **load_kwargs,
        )
        if self.adapter_path is not None:
            from peft import PeftModel

            model = PeftModel.from_pretrained(model, str(self.adapter_path))
        model.eval()
        self._model = model

    def build_prompt(self, camera_id: str, incident_type: str) -> str:
        """Construct the single-camera JSON-constrained VLM prompt."""
        return (
            f"{_SYSTEM_PROMPT}\n"
            f"Camera ID: {camera_id}\n"
            f"Target incident hypothesis: {incident_type}\n"
            "Return ONLY a single JSON object."
        )

    def _run_vlm_inference(self, frame_paths: list[Path], prompt: str) -> str:
        """Run 4-bit Qwen3-VL generation over 8 sampled images from one camera."""
        if self._inference_fn is not None:
            return self._inference_fn(frame_paths, prompt)

        self.load_model()
        import torch

        images: list[Image.Image] = []
        for p in frame_paths:
            with Image.open(p) as im:
                images.append(im.convert("RGB"))
        messages = [
            {
                "role": "user",
                "content": [
                    *[{"type": "image", "image": img} for img in images],
                    {"type": "text", "text": prompt},
                ],
            }
        ]
        text = self._processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self._processor(
            text=[text],
            images=images,
            padding=True,
            return_tensors="pt",
        ).to(self._model.device)

        with torch.no_grad():
            generated_ids = self._model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
            )
        trimmed = [
            out_ids[len(in_ids) :]
            for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
        ]
        decoded = self._processor.batch_decode(
            trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )
        return str(decoded[0]) if decoded else ""

    def analyze_camera_clip(
        self,
        episode_dir: str | Path,
        camera_id: str,
        *,
        incident_id: str,
        incident_type: str,
        t_start: float = 0.0,
        t_end: float = 8.0,
        dataset: str = "carla",
    ) -> EvidenceRecord:
        """Analyze one camera view independently and return a validated `EvidenceRecord`."""
        ep_path = Path(episode_dir)
        frames = sample_uniform_frames(ep_path / camera_id, num_frames=self.num_frames)
        quality, sensor_status = compute_clip_quality(frames)

        # Short-circuit missing/black camera streams without hallucinating visual evidence
        if sensor_status == "missing":
            return EvidenceRecord(
                incident_id=incident_id,
                dataset=dataset,
                camera_id=camera_id,
                t_start=float(t_start),
                t_end=float(max(t_start, t_end)),
                incident_type=incident_type,
                observation=f"{camera_id} feed missing or black; unable to observe scene.",
                stance="not_visible",
                objects=[],
                confidence=0.0,
                quality=quality,
                sensor_status="missing",
                model=self.model_id,
            )

        prompt = self.build_prompt(camera_id, incident_type)
        raw_response = self._run_vlm_inference(frames, prompt)
        return parse_vlm_json_response(
            raw_response,
            incident_id=incident_id,
            camera_id=camera_id,
            t_start=t_start,
            t_end=t_end,
            incident_type=incident_type,
            quality=quality,
            sensor_status=sensor_status,
            model_name=self.model_id,
            dataset=dataset,
        )

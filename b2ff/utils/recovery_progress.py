from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image


def _load_rgb(path_text: str) -> np.ndarray:
    image = Image.open(path_text).convert("RGB")
    return np.asarray(image, dtype=np.uint8)


def _resize_to_match(src: np.ndarray, target_hw: Tuple[int, int]) -> np.ndarray:
    target_h, target_w = target_hw
    if int(src.shape[0]) == int(target_h) and int(src.shape[1]) == int(target_w):
        return src
    pil = Image.fromarray(src)
    pil = pil.resize((int(target_w), int(target_h)), Image.Resampling.LANCZOS)
    return np.asarray(pil, dtype=np.uint8)


def mse_distance(ref: np.ndarray, other: np.ndarray) -> float:
    ref_f = ref.astype(np.float64) / 255.0
    other_f = other.astype(np.float64) / 255.0
    return float(np.mean((ref_f - other_f) ** 2))


def _compute_view_progress(
    *,
    start_image: Optional[np.ndarray],
    recovery_images: Sequence[np.ndarray],
    fixed_image_path: str,
) -> Dict[str, object]:
    fixed_path = str(fixed_image_path or "")
    if start_image is None or not fixed_path or not Path(fixed_path).exists():
        return {
            "available": False,
            "fixed_image_path": fixed_path,
            "num_recovery_frames": int(len(recovery_images)),
            "start_distance": 0.0,
            "end_distance": 0.0,
            "min_distance": 0.0,
            "mean_distance": 0.0,
            "best_progress": 0.0,
            "end_progress": 0.0,
            "regression": 0.0,
            "per_step_distance": [],
        }

    fixed_image = _load_rgb(fixed_path)
    start_resized = _resize_to_match(start_image, (fixed_image.shape[0], fixed_image.shape[1]))
    start_distance = mse_distance(fixed_image, start_resized)
    denom = max(start_distance, 1.0e-8)

    per_step_distance: List[float] = []
    for frame in recovery_images:
        frame_resized = _resize_to_match(np.asarray(frame, dtype=np.uint8), (fixed_image.shape[0], fixed_image.shape[1]))
        per_step_distance.append(mse_distance(fixed_image, frame_resized))

    if per_step_distance:
        end_distance = float(per_step_distance[-1])
        min_distance = float(min(per_step_distance))
        mean_distance = float(sum(per_step_distance) / len(per_step_distance))
    else:
        end_distance = float(start_distance)
        min_distance = float(start_distance)
        mean_distance = float(start_distance)

    best_progress = float(np.clip((start_distance - min_distance) / denom, 0.0, 1.0))
    end_progress = float(np.clip((start_distance - end_distance) / denom, -1.0, 1.0))
    regression = float(np.clip((end_distance - min_distance) / denom, 0.0, 1.0))

    return {
        "available": True,
        "fixed_image_path": fixed_path,
        "num_recovery_frames": int(len(recovery_images)),
        "start_distance": float(start_distance),
        "end_distance": float(end_distance),
        "min_distance": float(min_distance),
        "mean_distance": float(mean_distance),
        "best_progress": float(best_progress),
        "end_progress": float(end_progress),
        "regression": float(regression),
        "per_step_distance": [float(x) for x in per_step_distance],
    }


def compute_recovery_progress(
    *,
    start_agent_image: Optional[np.ndarray],
    recovery_agent_images: Sequence[np.ndarray],
    fixed_agent_image_path: str,
    start_wrist_image: Optional[np.ndarray] = None,
    recovery_wrist_images: Optional[Sequence[np.ndarray]] = None,
    fixed_wrist_image_path: str = "",
) -> Dict[str, object]:
    recovery_wrist_images = list(recovery_wrist_images or [])
    agent = _compute_view_progress(
        start_image=None if start_agent_image is None else np.asarray(start_agent_image, dtype=np.uint8),
        recovery_images=[np.asarray(frame, dtype=np.uint8) for frame in recovery_agent_images],
        fixed_image_path=str(fixed_agent_image_path or ""),
    )
    wrist = _compute_view_progress(
        start_image=None if start_wrist_image is None else np.asarray(start_wrist_image, dtype=np.uint8),
        recovery_images=[np.asarray(frame, dtype=np.uint8) for frame in recovery_wrist_images],
        fixed_image_path=str(fixed_wrist_image_path or ""),
    )

    available_views = [view for view in (agent, wrist) if bool(view["available"])]
    combined_best_progress = (
        float(sum(float(view["best_progress"]) for view in available_views) / len(available_views))
        if available_views
        else 0.0
    )
    combined_end_progress = (
        float(sum(float(view["end_progress"]) for view in available_views) / len(available_views))
        if available_views
        else 0.0
    )
    combined_regression = (
        float(sum(float(view["regression"]) for view in available_views) / len(available_views))
        if available_views
        else 0.0
    )

    return {
        "distance_metric": "mse",
        "agent_view": agent,
        "wrist_view": wrist,
        "combined_best_progress": float(combined_best_progress),
        "combined_end_progress": float(combined_end_progress),
        "combined_regression": float(combined_regression),
    }


def write_recovery_progress_json(output_path: str | Path, summary: Dict[str, object]) -> str:
    path = Path(output_path).expanduser().resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return str(path)

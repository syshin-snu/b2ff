from __future__ import annotations

import copy
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image


DEFAULT_CANDIDATE_OFFSETS: Tuple[int, ...] = (-1, 0, 1, 2, 4)
DEFAULT_CANDIDATE_SLOT_NAMES: Tuple[str, ...] = ("prev", "curr", "near", "mid", "far")


@dataclass(frozen=True)
class CandidateSpec:
    slot_id: int
    slot_name: str
    candidate_index: int
    delta_index: int
    raw_index: int
    was_clipped: bool
    is_duplicate: bool = False

    def to_dict(self) -> Dict[str, object]:
        return {
            "slot_id": int(self.slot_id),
            "slot_name": str(self.slot_name),
            "candidate_index": int(self.candidate_index),
            "delta_index": int(self.delta_index),
            "raw_index": int(self.raw_index),
            "was_clipped": bool(self.was_clipped),
            "is_duplicate": bool(self.is_duplicate),
        }


@dataclass
class MilestoneBankEntry:
    index: int
    image_path: str = ""
    wrist_image_path: str = ""
    token_ids_path: str = ""
    feature_path: str = ""
    visual_asset_path: str = ""
    token_ids: Optional[np.ndarray] = None
    metadata: Dict[str, object] = field(default_factory=dict)

    def to_fixed_ref(self) -> Dict[str, object]:
        token_ids = None if self.token_ids is None else np.asarray(self.token_ids, dtype=np.int64).reshape(-1)
        return {
            "pred_subgoal_path": str(self.image_path or self.visual_asset_path or ""),
            "pred_wrist_subgoal_path": str(self.wrist_image_path or ""),
            "pred_token_ids_path": str(self.token_ids_path or ""),
            "visual_asset_path": str(self.visual_asset_path or self.image_path or ""),
            "subgoal_hash": str(self.metadata.get("subgoal_hash", "") or ""),
            "fixed_subgoal_token_ids": token_ids,
            "fixed_wrist_subgoal_token_ids": None,
            "subgoal_token_count": int(0 if token_ids is None else token_ids.size),
        }

    def to_dict(self) -> Dict[str, object]:
        return {
            "index": int(self.index),
            "image_path": str(self.image_path),
            "wrist_image_path": str(self.wrist_image_path),
            "token_ids_path": str(self.token_ids_path),
            "feature_path": str(self.feature_path),
            "visual_asset_path": str(self.visual_asset_path),
            "token_ids": [] if self.token_ids is None else np.asarray(self.token_ids, dtype=np.int64).reshape(-1).tolist(),
            "metadata": dict(self.metadata),
        }


def _resolve_bounds(horizon: int, index_base: int) -> Tuple[int, int]:
    if int(horizon) <= 0:
        raise ValueError(f"horizon must be positive, got {horizon}")
    min_index = int(index_base)
    max_index = int(index_base) + int(horizon) - 1
    return min_index, max_index


def build_candidate_slots(
    active_index: int,
    horizon: int,
    offsets: Sequence[int] = DEFAULT_CANDIDATE_OFFSETS,
    slot_names: Sequence[str] = DEFAULT_CANDIDATE_SLOT_NAMES,
    *,
    index_base: int = 0,
    dedupe: bool = True,
) -> List[CandidateSpec]:
    if len(offsets) != len(slot_names):
        raise ValueError("offsets and slot_names must have the same length.")
    min_index, max_index = _resolve_bounds(horizon=horizon, index_base=index_base)
    active_index = int(active_index)

    seen: set[int] = set()
    specs: List[CandidateSpec] = []
    for slot_id, (offset, slot_name) in enumerate(zip(offsets, slot_names)):
        raw_index = active_index + int(offset)
        candidate_index = int(np.clip(raw_index, min_index, max_index))
        spec = CandidateSpec(
            slot_id=int(slot_id),
            slot_name=str(slot_name),
            candidate_index=int(candidate_index),
            delta_index=int(candidate_index - active_index),
            raw_index=int(raw_index),
            was_clipped=bool(candidate_index != raw_index),
            is_duplicate=bool(candidate_index in seen),
        )
        if dedupe and spec.is_duplicate:
            continue
        specs.append(spec)
        seen.add(candidate_index)
    return specs


def build_candidate_set(
    active_index: int,
    horizon: int,
    offsets: Sequence[int] = DEFAULT_CANDIDATE_OFFSETS,
    *,
    index_base: int = 0,
) -> List[int]:
    return [spec.candidate_index for spec in build_candidate_slots(active_index, horizon, offsets=offsets, index_base=index_base)]


def _clone_observation(observation: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    return {
        str(key): np.asarray(value).copy()
        for key, value in observation.items()
        if value is not None
    }


def _load_rgb(path_text: str) -> np.ndarray:
    image = Image.open(path_text).convert("RGB")
    return np.asarray(image, dtype=np.uint8)


def observation_from_result(
    result: Dict[str, object],
    fallback_observation: Dict[str, np.ndarray],
) -> Dict[str, np.ndarray]:
    next_observation = _clone_observation(fallback_observation)
    pred_subgoal_path = str(result.get("pred_subgoal_path", "") or "")
    if pred_subgoal_path and Path(pred_subgoal_path).exists():
        next_observation["full_image"] = _load_rgb(pred_subgoal_path)
    pred_wrist_subgoal_path = str(result.get("pred_wrist_subgoal_path", "") or "")
    if pred_wrist_subgoal_path and Path(pred_wrist_subgoal_path).exists():
        next_observation["wrist_image"] = _load_rgb(pred_wrist_subgoal_path)
    return next_observation


def build_imagination_bank(
    obs: Dict[str, np.ndarray],
    instruction: str,
    horizon: int,
    *,
    model,
    task_id: int = 0,
    episode_idx: int = 0,
    start_env_step: int = 0,
    use_gripper: bool = True,
    output_dir: Optional[Path] = None,
    artifact_prefix: str = "imag",
    runtime_overrides: Optional[Dict[str, object]] = None,
    run_one_step_fn=None,
    recovery_module=None,
    reset_model: bool = True,
) -> List[MilestoneBankEntry]:
    if run_one_step_fn is None:
        import b2ff.libero.vla_runner as base

        run_one_step_fn = base.run_one_step
    if recovery_module is None:
        import b2ff.libero.recovery as recovery_module

    out_dir = Path(output_dir or Path.cwd() / "tmp_imagination_bank").expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    import time as _time_module

    _bank_total_t0 = _time_module.time()
    current_observation = _clone_observation(obs)
    bank: List[MilestoneBankEntry] = []
    for bank_index in range(int(horizon)):
        _bank_step_t0 = _time_module.time()
        step_result = run_one_step_fn(
            model=model,
            observation=current_observation,
            task_description=str(instruction),
            task_id=int(task_id),
            episode_idx=int(episode_idx),
            env_step=int(start_env_step) + int(bank_index),
            use_gripper=bool(use_gripper),
            subgoal_dir=out_dir,
            fallback_stem=f"{artifact_prefix}_{int(bank_index):03d}",
            artifact_index=int(bank_index),
            runtime_overrides=copy.deepcopy(runtime_overrides),
            reset_model=bool(reset_model and bank_index == 0),
        )
        _bank_step_dt = _time_module.time() - _bank_step_t0
        print(
            f"[TIMING] BANK_STEP dt={_bank_step_dt:.4f} task={int(task_id)} ep={int(episode_idx)} bank_index={int(bank_index)}",
            flush=True,
        )
        token_ids_path = str(step_result.get("pred_token_ids_path", "") or "")
        token_ids = recovery_module.load_fixed_subgoal_token_ids(token_ids_path, model=model, token_mode="combined")
        if token_ids is None:
            pred_subgoal_path = str(step_result.get("pred_subgoal_path", "") or "")
            if pred_subgoal_path:
                token_ids = recovery_module.encode_subgoal_image_to_visual_tokens(pred_subgoal_path, model)
        bank.append(
            MilestoneBankEntry(
                index=int(bank_index),
                image_path=str(step_result.get("pred_subgoal_path", "") or ""),
                wrist_image_path=str(step_result.get("pred_wrist_subgoal_path", "") or ""),
                token_ids_path=token_ids_path,
                feature_path=token_ids_path,
                visual_asset_path=str(step_result.get("pred_subgoal_path", "") or ""),
                token_ids=None if token_ids is None else np.asarray(token_ids, dtype=np.int64).reshape(-1),
                metadata={
                    "pred_prob_path": str(step_result.get("pred_prob_path", "") or ""),
                    "subgoal_token_count": int(step_result.get("subgoal_token_count", 0) or 0),
                    "subgoal_save_status": str(step_result.get("subgoal_save_status", "") or ""),
                },
            )
        )
        current_observation = observation_from_result(step_result, current_observation)
    _bank_total_dt = _time_module.time() - _bank_total_t0
    print(
        f"[TIMING] BANK_TOTAL dt={_bank_total_dt:.4f} task={int(task_id)} ep={int(episode_idx)} horizon={int(horizon)}",
        flush=True,
    )
    return bank


def load_bank_from_results_json(
    results_path: str | Path,
    *,
    model=None,
    episode_idx: Optional[int] = None,
    horizon: int = 0,
    index_field: str = "decision_idx",
) -> List[MilestoneBankEntry]:
    import b2ff.libero.recovery as recovery_module

    path = Path(results_path).expanduser().resolve()
    rows = json.loads(path.read_text(encoding="utf-8"))
    selected: List[MilestoneBankEntry] = []
    for row in rows:
        row_episode = int(row.get("episode_idx", -1))
        if episode_idx is not None and row_episode != int(episode_idx):
            continue
        bank_index = int(row.get(index_field, -1))
        if bank_index < 0:
            continue
        token_ids_path = str(row.get("subgoal_token_ids_path", "") or row.get("pred_token_ids_path", "") or "")
        token_ids = None
        if model is not None:
            token_ids = recovery_module.load_fixed_subgoal_token_ids(token_ids_path, model=model, token_mode="combined")
            if token_ids is None:
                image_path = str(row.get("subgoal_path", "") or row.get("pred_subgoal_path", "") or "")
                if image_path:
                    token_ids = recovery_module.encode_subgoal_image_to_visual_tokens(image_path, model)
        selected.append(
            MilestoneBankEntry(
                index=int(bank_index),
                image_path=str(row.get("subgoal_path", "") or row.get("pred_subgoal_path", "") or ""),
                wrist_image_path=str(row.get("wrist_subgoal_path", "") or row.get("pred_wrist_subgoal_path", "") or ""),
                token_ids_path=token_ids_path,
                feature_path=token_ids_path,
                visual_asset_path=str(row.get("visual_asset_path", "") or row.get("subgoal_path", "") or row.get("pred_subgoal_path", "") or ""),
                token_ids=None if token_ids is None else np.asarray(token_ids, dtype=np.int64).reshape(-1),
                metadata={
                    "env_step": int(row.get("env_step", -1)),
                    "subgoal_hash": str(row.get("subgoal_hash", "") or ""),
                    "episode_idx": int(row_episode),
                },
            )
        )
    selected = sorted(selected, key=lambda entry: entry.index)
    if int(horizon) > 0:
        selected = selected[: int(horizon)]
    return selected


def save_bank_json(path: str | Path, bank: Sequence[MilestoneBankEntry]) -> None:
    out_path = Path(path).expanduser().resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = [entry.to_dict() for entry in bank]
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def summarize_bank(bank: Sequence[MilestoneBankEntry]) -> Dict[str, object]:
    token_lengths = [
        int(np.asarray(entry.token_ids).size)
        for entry in bank
        if entry.token_ids is not None
    ]
    return {
        "num_entries": int(len(bank)),
        "indices": [int(entry.index) for entry in bank],
        "num_with_tokens": int(sum(entry.token_ids is not None for entry in bank)),
        "min_token_length": None if not token_lengths else int(min(token_lengths)),
        "max_token_length": None if not token_lengths else int(max(token_lengths)),
    }

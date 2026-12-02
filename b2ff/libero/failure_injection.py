#!/usr/bin/env python3
"""
Build counterfactual recovery evaluation data for LIBERO tasks.

Assumption:
- The "imagination bank" G is approximated by the clean rollout's sequential
  subgoal bank for each episode, since this repo does not expose a separate
  one-shot bank builder from only the initial observation.
"""

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
from PIL import Image
import torch


os.environ.setdefault("NUMBA_DISABLE_JIT", "1")
os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
os.environ.setdefault("MUJOCO_GL", "egl")
if "CUDA_VISIBLE_DEVICES" in os.environ and "," not in os.environ["CUDA_VISIBLE_DEVICES"]:
    os.environ.setdefault("EGL_VISIBLE_DEVICES", "0")


import b2ff.libero.vla_runner as base
import b2ff.libero.recovery as recovery_mod


def with_recovery_defaults(namespace: argparse.Namespace, **updates) -> argparse.Namespace:
    argv_backup = list(sys.argv)
    try:
        sys.argv = [argv_backup[0]]
        defaults = recovery_mod.parse_args()
    finally:
        sys.argv = argv_backup
    data = dict(vars(defaults))
    data.update(vars(namespace))
    data.update(updates)
    return argparse.Namespace(**data)


def parse_str_list(text: str) -> List[str]:
    return [x.strip() for x in str(text).split(",") if x.strip()]


def parse_int_list_required(text: str) -> List[int]:
    values = base.parse_int_list(str(text))
    if values is None or not values:
        raise ValueError(f"Expected non-empty comma-separated integer list, got: {text}")
    return values


def clone_args(args, **updates):
    return with_recovery_defaults(args, **updates)


def normalize_action_sequence(action) -> np.ndarray:
    arr = np.asarray(action, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    return arr


def family_tag(failure_type: str) -> str:
    mapping = {
        "object_xy_shift": "object_shift",
        "gripper_xy_offset": "gripper_shift",
    }
    return mapping.get(str(failure_type), str(failure_type))


def candidate_type_from_delta(delta_index: int) -> str:
    if int(delta_index) < 0:
        return "prev"
    if int(delta_index) == 0:
        return "active"
    return "future"


def encode_image_tokens_from_array(image_rgb: np.ndarray, model, image_size: Tuple[int, int]) -> np.ndarray:
    image = Image.fromarray(np.asarray(image_rgb, dtype=np.uint8), mode="RGB")
    image = image.resize(tuple(image_size))
    image_x = model.image_processor(image, return_tensors="pt")["pixel_values"].to(model.device)
    with torch.no_grad():
        image_code = model.image_tokenizer.encode(image_x)
    return np.asarray(image_code.detach().cpu(), dtype=np.int64).reshape(-1)


def encode_observation_tokens(observation: Dict[str, np.ndarray], model) -> np.ndarray:
    full_size = tuple(getattr(model, "img_size", (200, 200)) or (200, 200))
    main_tokens = encode_image_tokens_from_array(observation["full_image"], model=model, image_size=full_size)
    wrist_image = observation.get("wrist_image", None)
    if wrist_image is None:
        return main_tokens.astype(np.int64)
    wrist_size = tuple(getattr(model, "wrist_img_size", (80, 80)) or (80, 80))
    wrist_tokens = encode_image_tokens_from_array(wrist_image, model=model, image_size=wrist_size)
    if wrist_tokens.size <= 0:
        return main_tokens.astype(np.int64)
    return np.concatenate([main_tokens, wrist_tokens], axis=0).astype(np.int64)


def build_task_context(args, task_id: int):
    repo_root = base.get_repo_root()
    benchmark, get_libero_path, env_cls = base.ensure_libero_imports(repo_root)
    benchmark_dict = benchmark.get_benchmark_dict()
    task_suite = benchmark_dict[args.task_suite_name]()
    if int(task_id) < 0 or int(task_id) >= int(task_suite.n_tasks):
        raise ValueError(f"task_id out of range: {task_id}")
    task = task_suite.get_task(int(task_id))
    initial_states = task_suite.get_task_init_states(int(task_id))
    env, task_description = base.get_libero_env(task, args.resolution, get_libero_path, env_cls)
    task_description = str(args.instruction_override).strip() or str(task_description)
    return task, initial_states, env, task_description


def ensure_clean_bank_for_task(args, task_id: int, episode_indices: Sequence[int], out_root: Path) -> Path:
    clean_root_override = str(getattr(args, "clean_bank_dir", "") or "").strip()
    if clean_root_override:
        clean_root = Path(clean_root_override).expanduser().resolve()
        task_root = clean_root / f"task{int(task_id):02d}"
        candidate_paths = [
            task_root / "clean_none" / "results.json",
            task_root / "clean_ep10" / "clean_none" / "results.json",
            task_root / "clean_ep5" / "clean_none" / "results.json",
        ]
        for candidate in candidate_paths:
            if candidate.exists():
                return candidate
        nested = sorted(task_root.glob("**/clean_none/results.json"))
        if nested:
            return nested[0]
        raise FileNotFoundError(
            f"Could not find reusable clean bank results under: {task_root}"
        )

    spec_dir = out_root / "clean_bank" / f"task{int(task_id):02d}" / "clean_none"
    results_path = spec_dir / "results.json"
    if results_path.exists():
        return results_path

    spec_dir.mkdir(parents=True, exist_ok=True)
    task, initial_states, env, task_description = build_task_context(args, task_id=int(task_id))
    try:
        clean_args = clone_args(
            args,
            task_id=int(task_id),
            modes="clean",
            clean_only=True,
            output_dir=str(spec_dir.parent),
            failure_type="object_xy_shift",
        )
        model = base.build_model(clean_args, spec_dir / "_bootstrap_pred_subgoals")
        try:
            recovery_mod.run_spec(
                args=clean_args,
                task=task,
                task_description=task_description,
                initial_states=initial_states,
                episode_indices=list(episode_indices),
                mode="clean",
                severity="none",
                env=env,
                model=model,
                spec_dir=spec_dir,
            )
        finally:
            del model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    finally:
        env.close()
    if not results_path.exists():
        raise FileNotFoundError(f"Failed to build clean bank at: {results_path}")
    return results_path


def prepare_episode(env, initial_state, num_steps_wait: int):
    env.reset()
    obs = env.set_init_state(initial_state)
    for _ in range(int(num_steps_wait)):
        obs, _, done, _ = env.step(base.get_libero_dummy_action())
        if done:
            break
    return obs


def write_jsonl(path: Path, records: Sequence[Dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

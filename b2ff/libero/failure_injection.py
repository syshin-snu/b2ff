#!/usr/bin/env python3
"""
Build counterfactual recovery evaluation data for LIBERO tasks.

Assumption:
- The "imagination bank" G is approximated by the clean rollout's sequential
  subgoal bank for each episode, since this repo does not expose a separate
  one-shot bank builder from only the initial observation.
"""

from b2ff import paths
import argparse
import copy
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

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


def parse_args():
    parser = argparse.ArgumentParser(
        description="Build counterfactual recovery evaluation data on LIBERO tasks."
    )
    parser.add_argument(
        "--task_suite_name",
        type=str,
        default="libero_object",
        choices=["libero_spatial", "libero_object", "libero_goal", "libero_10", "libero_90"],
    )
    parser.add_argument("--task_ids", type=str, default="0,1", help="Comma-separated task ids for the selected LIBERO suite.")
    parser.add_argument("--episode_indices", type=str, default="0,1,2,3,4,5,6,7,8,9")
    parser.add_argument("--num_failures_per_family", type=int, default=20)
    parser.add_argument("--failure_families", type=str, default="object_xy_shift,gripper_xy_offset")
    parser.add_argument("--candidate_offsets", type=str, default="-1,0,1,2,4")
    parser.add_argument("--num_steps_wait", type=int, default=10)
    parser.add_argument("--resolution", type=int, default=256)
    parser.add_argument("--max_env_steps", type=int, default=280)
    parser.add_argument("--panel_size", type=int, default=256)
    parser.add_argument("--disable_gripper", action="store_true")
    parser.add_argument("--instruction_override", type=str, default="")

    parser.add_argument("--failure_trigger", type=str, default="t_fail", choices=["t_fail", "pre_grasp"])
    parser.add_argument("--failure_t_fail_min", type=int, default=40)
    parser.add_argument("--failure_t_fail_max", type=int, default=40)
    parser.add_argument("--pregrasp_eef_object_tol_cm", type=float, default=4.5)
    parser.add_argument("--pregrasp_object_lift_tol_cm", type=float, default=1.5)
    parser.add_argument("--failure_seed", type=int, default=0)

    parser.add_argument("--small_shift_min_cm", type=float, default=1.0)
    parser.add_argument("--small_shift_max_cm", type=float, default=2.0)
    parser.add_argument("--medium_shift_min_cm", type=float, default=5.0)
    parser.add_argument("--medium_shift_max_cm", type=float, default=8.0)
    parser.add_argument("--small_gripper_shift_min_cm", type=float, default=4.0)
    parser.add_argument("--small_gripper_shift_max_cm", type=float, default=6.0)
    parser.add_argument("--medium_gripper_shift_min_cm", type=float, default=6.0)
    parser.add_argument("--medium_gripper_shift_max_cm", type=float, default=8.0)
    parser.add_argument("--gripper_shift_gain", type=float, default=40.0)
    parser.add_argument("--gripper_shift_max_steps", type=int, default=12)
    parser.add_argument("--gripper_shift_target_tol_cm", type=float, default=0.2)
    parser.add_argument("--failure_yaw_jitter_deg", type=float, default=0.0)
    parser.add_argument("--failure_object_clearance_cm", type=float, default=0.0)
    parser.add_argument("--failure_object_clearance_angle_trials", type=int, default=36)
    parser.add_argument("--failure_object_clearance_max_angle_deg", type=float, default=30.0)

    parser.add_argument("--recovery_horizon", type=int, default=5)
    parser.add_argument("--recovery_granularity", type=str, default="decision", choices=["env_step", "decision"])
    parser.add_argument("--action_chunk", type=int, default=10)
    parser.add_argument("--replan_action_chunk", type=int, default=0)

    parser.add_argument(
        "--wrapper_module",
        type=str,
        default="model_wrapper_emu_fixation",
        help="Wrapper used for both clean-bank generation and counterfactual fixed-subgoal recovery.",
    )
    parser.add_argument("--model_variant", type=str, default="1stage", choices=["1stage", "2stage"])
    parser.add_argument(
        "--subgoal_extract_mode",
        type=str,
        default="boundary_repair",
        choices=["boundary_repair", "legacy_positional", "legacy_onestage_layout"],
    )
    parser.add_argument("--denoise_steps", type=int, default=72)
    parser.add_argument("--image_steps", type=int, default=32)
    parser.add_argument("--action_steps", type=int, default=12)
    parser.add_argument("--use_libero10_norm", action="store_true")
    parser.add_argument("--trace_unmask", action="store_true")
    parser.add_argument("--trace_unmask_no_gif", action="store_true")

    parser.add_argument(
        "--emu_hub",
        type=str,
        default=paths.EMU_HUB,
    )
    parser.add_argument("--vq_hub", type=str, default=paths.VQ_HUB)
    parser.add_argument("--vision_hub", type=str, default=paths.VISION_HUB)
    parser.add_argument("--fast_path", type=str, default=paths.FAST_PATH)
    parser.add_argument("--device", type=str, default="cuda", choices=["cuda"])

    parser.add_argument("--clean_bank_dir", type=str, default="", help="Optional existing clean-bank root to reuse.")
    parser.add_argument("--output_dir", type=str, default="")
    return parser.parse_args()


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


def build_output_root(args) -> Path:
    if str(args.output_dir).strip():
        return Path(args.output_dir).expanduser().resolve()
    stamp = time.strftime("%Y%m%d_%H%M%S")
    suite_name = str(getattr(args, "task_suite_name", "libero_object") or "libero_object").strip()
    return Path(__file__).resolve().parents[2] / "outputs" / f"{suite_name}_counterfactual_recovery_{stamp}"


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


def load_clean_banks_by_episode(results_path: Path, model) -> Dict[int, Dict[int, Dict[str, object]]]:
    rows = json.loads(results_path.read_text(encoding="utf-8"))
    banks: Dict[int, Dict[int, Dict[str, object]]] = {}
    encode_cache: Dict[str, Optional[np.ndarray]] = {}
    for row in rows:
        episode_idx = int(row.get("episode_idx", -1))
        decision_idx = int(row.get("decision_idx", -1))
        if episode_idx < 0 or decision_idx < 0:
            continue
        subgoal_path = str(row.get("subgoal_path", "") or row.get("pred_subgoal_path", "") or "")
        token_ids_path = str(row.get("subgoal_token_ids_path", "") or "")
        token_ids = recovery_mod.load_fixed_subgoal_token_ids(token_ids_path, model=model, token_mode="combined")
        if token_ids is None and subgoal_path:
            if subgoal_path not in encode_cache:
                encode_cache[subgoal_path] = recovery_mod.encode_subgoal_image_to_visual_tokens(subgoal_path, model)
            token_ids = encode_cache[subgoal_path]
        if token_ids is None or np.asarray(token_ids).size <= 0:
            continue
        banks.setdefault(episode_idx, {})[decision_idx] = {
            "decision_idx": int(decision_idx),
            "env_step": int(row.get("env_step", -1)),
            "pred_subgoal_path": subgoal_path,
            "pred_wrist_subgoal_path": str(row.get("wrist_subgoal_path", "") or row.get("pred_wrist_subgoal_path", "") or ""),
            "pred_token_ids_path": token_ids_path,
            "visual_asset_path": str(row.get("visual_asset_path", "") or subgoal_path),
            "subgoal_hash": str(row.get("subgoal_hash", "") or ""),
            "fixed_subgoal_token_ids": np.asarray(token_ids, dtype=np.int64).reshape(-1),
            "fixed_wrist_subgoal_token_ids": None,
            "subgoal_token_count": int(np.asarray(token_ids).size),
        }
    return banks


def prepare_episode(env, initial_state, num_steps_wait: int):
    env.reset()
    obs = env.set_init_state(initial_state)
    for _ in range(int(num_steps_wait)):
        obs, _, done, _ = env.step(base.get_libero_dummy_action())
        if done:
            break
    return obs


def run_until_failure_snapshot(
    args,
    env,
    model,
    task_description: str,
    task_id: int,
    episode_idx: int,
    initial_state,
    failure_type: str,
    rollout_dir: Path,
) -> Optional[Dict[str, object]]:
    rollout_dir.mkdir(parents=True, exist_ok=True)
    pred_dir = rollout_dir / "pred_subgoals"
    pred_dir.mkdir(parents=True, exist_ok=True)

    obs = prepare_episode(env, initial_state=initial_state, num_steps_wait=int(args.num_steps_wait))
    model.reset()
    done = False
    t = int(args.num_steps_wait)
    decision_idx = 0
    action_counter = 0
    current_action = None
    active_subgoal_ref = None
    active_index = -1
    artifact_counter = 0

    failure_args = clone_args(args, failure_type=str(failure_type))
    failure_plan = recovery_mod.build_failure_plan(failure_args, episode_idx=int(episode_idx), severity="medium")
    planned_failure_object_name = recovery_mod.pick_failure_object_name(env)
    planned_failure_object_initial_xyz = recovery_mod.get_object_body_xyz(env, planned_failure_object_name)

    episode_horizon = recovery_mod.resolve_max_env_steps(args.task_suite_name, args.max_env_steps)
    while t < episode_horizon + int(args.num_steps_wait):
        need_new_policy = action_counter == 0
        if need_new_policy:
            observation = base.build_observation(obs)
            stem = f"task{int(task_id):02d}_ep{int(episode_idx):03d}_prefail_dec{int(decision_idx):03d}_t{int(t):03d}"
            result = recovery_mod.run_policy_step(
                args=failure_args,
                model=model,
                env=env,
                raw_obs=obs,
                observation=observation,
                task_description=task_description,
                task_id=int(task_id),
                episode_idx=int(episode_idx),
                env_step=int(t),
                subgoal_dir=pred_dir,
                fallback_stem=stem,
                artifact_index=int(artifact_counter),
                fixed_ref=None,
                failure_object_name="",
                action_chunk_override=None,
                reset_model=False,
            )
            artifact_counter += 1
            active_subgoal_ref = recovery_mod.build_subgoal_ref(result, model=model)
            active_index = int(decision_idx)
            current_action = normalize_action_sequence(result["pred_action"])
            action_counter = int(current_action.shape[0])
            applied_action = np.asarray(current_action[-action_counter], dtype=np.float32)
            decision_idx += 1
        else:
            applied_action = np.asarray(current_action[-action_counter], dtype=np.float32)

        obs, _, done, _ = env.step(np.asarray(applied_action, dtype=np.float32).tolist())

        trigger_failure, trigger_meta = recovery_mod.evaluate_failure_trigger(
            args=failure_args,
            env=env,
            obs=obs,
            t=int(t),
            failure_plan=failure_plan,
            failure_object_name=planned_failure_object_name,
            failure_object_initial_xyz=planned_failure_object_initial_xyz,
        )
        if trigger_failure:
            failure_object_name = planned_failure_object_name or recovery_mod.pick_failure_object_name(env)
            perturb_extra_steps = 0
            if str(failure_type) == "object_xy_shift":
                perturb = recovery_mod.apply_object_xy_shift(
                    env=env,
                    object_name=failure_object_name,
                    dx_m=float(failure_plan["dx_m"]),
                    dy_m=float(failure_plan["dy_m"]),
                    yaw_deg=float(failure_plan["yaw_deg"]),
                    min_clearance_m=float(args.failure_object_clearance_cm) / 100.0,
                    angle_trials=int(args.failure_object_clearance_angle_trials),
                    max_angle_deg=float(args.failure_object_clearance_max_angle_deg),
                )
                obs = perturb["obs_after"]
                meta_extra = {
                    "actual_xy_delta_m": float(np.linalg.norm(np.asarray(perturb["body_xy_after"]) - np.asarray(perturb["body_xy_before"]))),
                    "actual_gripper_xy_delta_m": 0.0,
                }
            elif str(failure_type) == "gripper_xy_offset":
                perturb = recovery_mod.apply_gripper_xy_offset(
                    env=env,
                    obs_before=obs,
                    dx_m=float(failure_plan["gripper_dx_m"]),
                    dy_m=float(failure_plan["gripper_dy_m"]),
                    gain=float(args.gripper_shift_gain),
                    max_steps=int(args.gripper_shift_max_steps),
                    target_tol_m=float(args.gripper_shift_target_tol_cm) / 100.0,
                )
                obs = perturb["obs_after"]
                perturb_extra_steps = int(perturb.get("extra_env_steps", 0) or 0)
                done = bool(done or bool(perturb.get("done_after", False)))
                meta_extra = {
                    "actual_xy_delta_m": 0.0,
                    "actual_gripper_xy_delta_m": float(perturb.get("actual_xy_delta_m", 0.0) or 0.0),
                }
            else:
                raise ValueError(f"Unsupported failure_type: {failure_type}")

            failure_observation = base.build_observation(obs)
            failure_obs_tokens = encode_observation_tokens(failure_observation, model=model)
            failure_snapshot = recovery_mod.snapshot_env_runtime_state(env)
            recovery_start_t = int(t) + int(perturb_extra_steps) + 1
            return {
                "snapshot": failure_snapshot,
                "failure_observation": failure_observation,
                "failure_obs_tokens": failure_obs_tokens.astype(np.int64),
                "active_index": int(active_index),
                "active_subgoal_ref": copy.deepcopy(active_subgoal_ref),
                "decision_idx_next": int(decision_idx),
                "recovery_start_t": int(recovery_start_t),
                "failure_plan": copy.deepcopy(failure_plan),
                "failure_meta": {
                    "failure_type": str(failure_type),
                    "failure_family": family_tag(str(failure_type)),
                    "failure_object_name": str(failure_object_name),
                    "t_fail": int(t),
                    "trigger_meta": trigger_meta,
                    **meta_extra,
                },
                "done_after_failure": bool(done),
            }

        if current_action is not None and action_counter > 0:
            action_counter -= 1
        t += 1
        if done:
            break

    return None


def run_counterfactual_trial(
    args,
    env,
    model,
    task_description: str,
    task_id: int,
    episode_idx: int,
    failure_state: Dict[str, object],
    candidate_ref: Dict[str, object],
    candidate_index: int,
    delta_index: int,
    trial_dir: Path,
) -> Dict[str, object]:
    trial_dir.mkdir(parents=True, exist_ok=True)
    pred_dir = trial_dir / "pred_subgoals"
    pred_dir.mkdir(parents=True, exist_ok=True)

    recovery_mod.restore_env_runtime_state(env, failure_state["snapshot"])
    model.reset()

    obs = base.render_current_observation(env)
    done = bool(failure_state.get("done_after_failure", False))
    t = int(failure_state["recovery_start_t"])
    decision_idx = int(failure_state["decision_idx_next"])
    current_action = None
    action_counter = 0
    recovery_remaining = int(args.recovery_horizon)
    recovery_chunks = 0
    steps_after_failure = 0
    first_success_step = None
    artifact_counter = 0
    episode_horizon = recovery_mod.resolve_max_env_steps(args.task_suite_name, args.max_env_steps)

    while t < episode_horizon + int(args.num_steps_wait):
        in_recovery = recovery_remaining > 0
        if in_recovery:
            need_new_policy = True if str(args.recovery_granularity) == "env_step" else action_counter == 0
        else:
            need_new_policy = action_counter == 0

        if need_new_policy:
            observation = base.build_observation(obs)
            stem = (
                f"task{int(task_id):02d}_ep{int(episode_idx):03d}_cand{int(candidate_index):03d}"
                f"_dec{int(decision_idx):03d}_t{int(t):03d}"
            )
            result = recovery_mod.run_policy_step(
                args=args,
                model=model,
                env=env,
                raw_obs=obs,
                observation=observation,
                task_description=task_description,
                task_id=int(task_id),
                episode_idx=int(episode_idx),
                env_step=int(t),
                subgoal_dir=pred_dir,
                fallback_stem=stem,
                artifact_index=int(artifact_counter),
                fixed_ref=(candidate_ref if in_recovery else None),
                failure_object_name="",
                action_chunk_override=(
                    int(args.replan_action_chunk)
                    if (in_recovery and int(args.replan_action_chunk) > 0)
                    else None
                ),
                reset_model=False,
            )
            artifact_counter += 1
            pred_action = normalize_action_sequence(result["pred_action"])
            if in_recovery:
                recovery_chunks += 1
                if str(args.recovery_granularity) == "env_step":
                    applied_action = np.asarray(pred_action[0], dtype=np.float32)
                    current_action = None
                    action_counter = 0
                else:
                    current_action = pred_action
                    if (
                        int(args.replan_action_chunk) > 0
                        and int(args.action_chunk) > 0
                        and int(current_action.shape[0]) > int(args.action_chunk)
                    ):
                        current_action = np.asarray(current_action[: int(args.action_chunk)], dtype=np.float32)
                    action_counter = int(current_action.shape[0])
                    applied_action = np.asarray(current_action[-action_counter], dtype=np.float32)
                recovery_remaining = max(0, int(recovery_remaining) - 1)
            else:
                current_action = pred_action
                action_counter = int(current_action.shape[0])
                applied_action = np.asarray(current_action[-action_counter], dtype=np.float32)
            decision_idx += 1
        else:
            applied_action = np.asarray(current_action[-action_counter], dtype=np.float32)

        obs, _, done, _ = env.step(np.asarray(applied_action, dtype=np.float32).tolist())
        steps_after_failure += 1
        if first_success_step is None and bool(env.check_success()):
            first_success_step = int(steps_after_failure)

        if current_action is not None and action_counter > 0 and ((not in_recovery) or str(args.recovery_granularity) == "decision"):
            action_counter -= 1

        t += 1
        if done:
            break

    final_success = bool(env.check_success())
    if final_success and first_success_step is not None:
        recovery_steps = int(first_success_step)
    else:
        recovery_steps = int(steps_after_failure)

    obs_tokens = np.asarray(failure_state["failure_obs_tokens"], dtype=np.int64).reshape(-1)
    milestone_tokens = np.asarray(candidate_ref["fixed_subgoal_token_ids"], dtype=np.int64).reshape(-1)
    return {
        "task_id": f"libero_task{int(task_id):02d}",
        "episode_id": int(episode_idx),
        "failure_id": "",
        "failure_family": family_tag(str(failure_state["failure_meta"]["failure_type"])),
        "failure_type": str(failure_state["failure_meta"]["failure_type"]),
        "active_index": int(failure_state["active_index"]),
        "candidate_index": int(candidate_index),
        "candidate_type": candidate_type_from_delta(int(delta_index)),
        "delta_index": int(delta_index),
        "obs_embed": obs_tokens.tolist(),
        "milestone_embed": milestone_tokens.tolist(),
        "final_success": int(final_success),
        "recovery_steps": int(recovery_steps),
        "recovery_chunks": int(recovery_chunks),
        "retry_count": int(max(0, recovery_chunks - 1)),
        "failure_t_fail": int(failure_state["failure_meta"]["t_fail"]),
        "failure_object_name": str(failure_state["failure_meta"]["failure_object_name"]),
        "failure_actual_xy_delta_m": float(failure_state["failure_meta"].get("actual_xy_delta_m", 0.0) or 0.0),
        "failure_actual_gripper_xy_delta_m": float(failure_state["failure_meta"].get("actual_gripper_xy_delta_m", 0.0) or 0.0),
        "candidate_subgoal_path": str(candidate_ref.get("pred_subgoal_path", "") or ""),
        "candidate_subgoal_hash": str(candidate_ref.get("subgoal_hash", "") or ""),
        "trial_dir": str(trial_dir),
    }


def write_jsonl(path: Path, records: Sequence[Dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def main() -> None:
    args = with_recovery_defaults(parse_args())
    out_root = build_output_root(args)
    out_root.mkdir(parents=True, exist_ok=True)
    (out_root / "run_args.json").write_text(json.dumps(vars(args), indent=2), encoding="utf-8")

    task_ids = parse_int_list_required(args.task_ids)
    episode_indices = parse_int_list_required(args.episode_indices)
    failure_families = parse_str_list(args.failure_families)
    candidate_offsets = parse_int_list_required(args.candidate_offsets)

    available_cases = [(int(task_id), int(episode_idx)) for task_id in task_ids for episode_idx in episode_indices]
    if int(args.num_failures_per_family) > len(available_cases):
        raise ValueError(
            f"Requested {args.num_failures_per_family} failures per family, but only {len(available_cases)} task/episode cases are available."
        )

    task_models: Dict[int, object] = {}
    task_envs: Dict[int, object] = {}
    task_descriptions: Dict[int, str] = {}
    task_initial_states: Dict[int, object] = {}
    clean_banks: Dict[int, Dict[int, Dict[int, Dict[str, object]]]] = {}

    try:
        for task_id in task_ids:
            task, initial_states, env, task_description = build_task_context(args, task_id=int(task_id))
            _ = task
            task_envs[int(task_id)] = env
            task_descriptions[int(task_id)] = task_description
            task_initial_states[int(task_id)] = initial_states
            clean_results_path = ensure_clean_bank_for_task(args, task_id=int(task_id), episode_indices=episode_indices, out_root=out_root)
            model = base.build_model(args, out_root / "_bootstrap" / f"task{int(task_id):02d}")
            task_models[int(task_id)] = model
            clean_banks[int(task_id)] = load_clean_banks_by_episode(clean_results_path, model=model)

        summary: Dict[str, object] = {
            "task_suite_name": args.task_suite_name,
            "task_ids": task_ids,
            "episode_indices": episode_indices,
            "candidate_offsets": candidate_offsets,
            "failure_families": failure_families,
            "num_failures_per_family": int(args.num_failures_per_family),
            "families": {},
        }

        for failure_type in failure_families:
            family_dir = out_root / family_tag(failure_type)
            family_dir.mkdir(parents=True, exist_ok=True)
            records: List[Dict[str, object]] = []
            failures_built = 0
            skipped_cases: List[Dict[str, object]] = []

            for case_idx, (task_id, episode_idx) in enumerate(available_cases):
                if failures_built >= int(args.num_failures_per_family):
                    break
                clean_bank = clean_banks.get(int(task_id), {}).get(int(episode_idx), {})
                if not clean_bank:
                    skipped_cases.append(
                        {"task_id": int(task_id), "episode_idx": int(episode_idx), "reason": "missing_clean_bank"}
                    )
                    continue

                env = task_envs[int(task_id)]
                model = task_models[int(task_id)]
                task_description = task_descriptions[int(task_id)]
                initial_state = task_initial_states[int(task_id)][int(episode_idx)]

                failure_run_dir = family_dir / "failure_runs" / f"task{int(task_id):02d}" / f"ep{int(episode_idx):03d}"
                failure_state = run_until_failure_snapshot(
                    args=args,
                    env=env,
                    model=model,
                    task_description=task_description,
                    task_id=int(task_id),
                    episode_idx=int(episode_idx),
                    initial_state=initial_state,
                    failure_type=str(failure_type),
                    rollout_dir=failure_run_dir,
                )
                if failure_state is None:
                    skipped_cases.append(
                        {"task_id": int(task_id), "episode_idx": int(episode_idx), "reason": "failure_not_triggered"}
                    )
                    continue

                active_index = int(failure_state["active_index"])
                candidate_indices = [active_index + int(offset) for offset in candidate_offsets]
                if any(int(idx) not in clean_bank for idx in candidate_indices):
                    skipped_cases.append(
                        {
                            "task_id": int(task_id),
                            "episode_idx": int(episode_idx),
                            "reason": "candidate_index_missing",
                            "active_index": int(active_index),
                            "candidate_indices": candidate_indices,
                        }
                    )
                    continue

                failure_id = f"task{int(task_id):02d}_ep{int(episode_idx):03d}_{family_tag(failure_type)}_fail{int(failures_built):02d}"
                for offset, candidate_index in zip(candidate_offsets, candidate_indices):
                    candidate_ref = copy.deepcopy(clean_bank[int(candidate_index)])
                    trial_dir = family_dir / "trials" / failure_id / f"cand_{int(candidate_index):03d}"
                    record = run_counterfactual_trial(
                        args=args,
                        env=env,
                        model=model,
                        task_description=task_description,
                        task_id=int(task_id),
                        episode_idx=int(episode_idx),
                        failure_state=failure_state,
                        candidate_ref=candidate_ref,
                        candidate_index=int(candidate_index),
                        delta_index=int(offset),
                        trial_dir=trial_dir,
                    )
                    record["failure_id"] = failure_id
                    records.append(record)

                failures_built += 1

            write_jsonl(family_dir / "records.jsonl", records)
            family_summary = {
                "failure_type": str(failure_type),
                "failure_family": family_tag(str(failure_type)),
                "num_failure_cases": int(failures_built),
                "num_records": int(len(records)),
                "expected_records": int(failures_built * len(candidate_offsets)),
                "candidate_offsets": candidate_offsets,
                "skipped_cases": skipped_cases,
            }
            (family_dir / "summary.json").write_text(json.dumps(family_summary, indent=2), encoding="utf-8")
            summary["families"][family_tag(str(failure_type))] = family_summary

        (out_root / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(json.dumps(summary, indent=2))
    finally:
        for model in task_models.values():
            del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        for env in task_envs.values():
            try:
                env.close()
            except Exception:
                pass


if __name__ == "__main__":
    main()

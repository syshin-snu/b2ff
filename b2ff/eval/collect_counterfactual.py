#!/usr/bin/env python3
from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from collections import deque
from pathlib import Path
from typing import Deque, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import h5py
from PIL import Image, ImageDraw


REPO_ROOT = Path(__file__).resolve().parents[2]

from b2ff.bank import (  # noqa: E402
    DEFAULT_CANDIDATE_OFFSETS,
    MilestoneBankEntry,
    build_candidate_slots,
    build_imagination_bank,
    load_bank_from_results_json,
    save_bank_json,
    summarize_bank,
)
from b2ff.utils.output_roots import default_output_dir  # noqa: E402
from b2ff.utils.recovery_progress import compute_recovery_progress, write_recovery_progress_json  # noqa: E402
import b2ff.libero.failure_injection as existing_cf  # noqa: E402
import b2ff.libero.vla_runner as base  # noqa: E402
import b2ff.libero.recovery as recovery_mod  # noqa: E402


def parse_args() -> argparse.Namespace:
    argv_backup = list(sys.argv)
    try:
        sys.argv = [argv_backup[0]]
        recovery_defaults = recovery_mod.parse_args()
    finally:
        sys.argv = argv_backup

    parser = argparse.ArgumentParser(description="Run counterfactual fixed-milestone recovery trials and save selector training data.")
    parser.add_argument(
        "--task_suite_name",
        type=str,
        default="libero_object",
        choices=["libero_spatial", "libero_object", "libero_goal", "libero_10", "libero_90"],
    )
    parser.add_argument("--task_ids", type=str, default="0,1")
    parser.add_argument("--episode_indices", type=str, default="0,1,2,3,4,5,6,7,8,9")
    parser.add_argument("--num_failures_per_family", type=int, default=20)
    parser.add_argument("--failure_families", type=str, default="object_xy_shift,gripper_xy_offset")
    parser.add_argument("--candidate_offsets", type=str, default=",".join(str(x) for x in DEFAULT_CANDIDATE_OFFSETS))
    parser.add_argument("--bank_source", type=str, default="open_loop", choices=["open_loop", "clean_rollout"])
    parser.add_argument("--bank_horizon", type=int, default=12)
    parser.add_argument("--history_window", type=int, default=4)
    parser.add_argument("--failure_severity", type=str, default="medium", choices=["small", "medium"])
    parser.add_argument("--failure_t_fail_min", type=int, default=int(recovery_defaults.failure_t_fail_min))
    parser.add_argument("--failure_t_fail_max", type=int, default=int(recovery_defaults.failure_t_fail_max))
    parser.add_argument("--recovery_horizon", type=int, default=max(5, int(recovery_defaults.recovery_horizon)))
    parser.add_argument(
        "--recovery_granularity",
        type=str,
        default=str(recovery_defaults.recovery_granularity),
        choices=["env_step", "decision"],
    )
    parser.add_argument("--action_chunk", type=int, default=int(recovery_defaults.action_chunk))
    parser.add_argument("--replan_action_chunk", type=int, default=int(recovery_defaults.replan_action_chunk))
    parser.add_argument("--small_gripper_shift_min_cm", type=float, default=float(recovery_defaults.small_gripper_shift_min_cm))
    parser.add_argument("--small_gripper_shift_max_cm", type=float, default=float(recovery_defaults.small_gripper_shift_max_cm))
    parser.add_argument("--medium_gripper_shift_min_cm", type=float, default=float(recovery_defaults.medium_gripper_shift_min_cm))
    parser.add_argument("--medium_gripper_shift_max_cm", type=float, default=float(recovery_defaults.medium_gripper_shift_max_cm))
    parser.add_argument("--small_shift_min_cm", type=float, default=float(recovery_defaults.small_shift_min_cm))
    parser.add_argument("--small_shift_max_cm", type=float, default=float(recovery_defaults.small_shift_max_cm))
    parser.add_argument("--medium_shift_min_cm", type=float, default=float(recovery_defaults.medium_shift_min_cm))
    parser.add_argument("--medium_shift_max_cm", type=float, default=float(recovery_defaults.medium_shift_max_cm))
    parser.add_argument("--small_laydown_min_deg", type=float, default=float(recovery_defaults.small_laydown_min_deg))
    parser.add_argument("--small_laydown_max_deg", type=float, default=float(recovery_defaults.small_laydown_max_deg))
    parser.add_argument("--medium_laydown_min_deg", type=float, default=float(recovery_defaults.medium_laydown_min_deg))
    parser.add_argument("--medium_laydown_max_deg", type=float, default=float(recovery_defaults.medium_laydown_max_deg))
    parser.add_argument(
        "--laydown_axis",
        type=str,
        default=str(recovery_defaults.laydown_axis),
        choices=["auto", "x", "y"],
    )
    parser.add_argument("--laydown_yaw_min_deg", type=float, default=float(recovery_defaults.laydown_yaw_min_deg))
    parser.add_argument("--laydown_yaw_max_deg", type=float, default=float(recovery_defaults.laydown_yaw_max_deg))
    parser.add_argument("--failure_seed", type=int, default=int(recovery_defaults.failure_seed))
    parser.add_argument("--reward_final_success_weight", type=float, default=1.0)
    parser.add_argument("--reward_best_progress_weight", type=float, default=0.3)
    parser.add_argument("--reward_end_progress_weight", type=float, default=0.2)
    parser.add_argument("--reward_regression_weight", type=float, default=0.1)
    parser.add_argument("--model_variant", type=str, default=str(recovery_defaults.model_variant), choices=["1stage", "2stage"])
    parser.add_argument("--wrapper_module", type=str, default=str(recovery_defaults.wrapper_module))
    parser.add_argument("--emu_hub", type=str, default=str(getattr(recovery_defaults, "emu_hub", "")))
    parser.add_argument(
        "--recovery_emu_hub",
        type=str,
        default="",
        help=(
            "Optional checkpoint used only after the failure snapshot is collected. "
            "When set, pre-failure rollout/failure injection uses --emu_hub, while "
            "fixed/no-fix recovery uses this checkpoint."
        ),
    )
    parser.add_argument("--vq_hub", type=str, default=str(getattr(recovery_defaults, "vq_hub", "")))
    parser.add_argument("--vision_hub", type=str, default=str(getattr(recovery_defaults, "vision_hub", "")))
    parser.add_argument("--fast_path", type=str, default=str(getattr(recovery_defaults, "fast_path", "")))
    parser.add_argument("--include_nofix_redenoise_baseline", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--include_continue_chunk_baseline", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--save_continue_signal_npz", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--save_continue_signal_hdf5", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--skip_fixed_candidate_trials", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument(
        "--real_rewind_offsets",
        type=str,
        default="",
        help=(
            "Comma-separated offsets into the pre-failure real observation history to use as fixed milestones. "
            "0 means the latest stored pre-failure decision observation, -1 the previous one, etc. "
            "These are real observed frames, not imagined future frames."
        ),
    )
    parser.add_argument("--output_dir", type=str, default="")
    parser.add_argument("--clean_bank_dir", type=str, default="")
    parser.add_argument(
        "--reuse_open_loop_bank_dir",
        type=str,
        default="",
        help="Optional previous counterfactual run root whose open-loop imagination_bank should be reused.",
    )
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


def build_output_root(args: argparse.Namespace) -> Path:
    if str(args.output_dir).strip():
        return Path(args.output_dir).expanduser().resolve()
    return default_output_dir("milestone_counterfactual_eval")


def _save_history_sidecar(
    sidecar_dir: Path,
    *,
    obs_token_ids: np.ndarray,
    history_token_ids: Sequence[Sequence[int]],
    history_paths: Sequence[str],
    metadata: Dict[str, object],
) -> Tuple[str, str]:
    sidecar_dir.mkdir(parents=True, exist_ok=True)
    feature_path = sidecar_dir / "failure_context_tokens.npz"
    history_flat = np.concatenate(
        [np.asarray(tokens, dtype=np.int64).reshape(-1) for tokens in history_token_ids if len(tokens) > 0],
        axis=0,
    ) if any(len(tokens) > 0 for tokens in history_token_ids) else np.empty((0,), dtype=np.int64)
    history_lengths = np.asarray([len(tokens) for tokens in history_token_ids], dtype=np.int32)
    np.savez_compressed(
        feature_path,
        obs_token_ids=np.asarray(obs_token_ids, dtype=np.int64).reshape(-1),
        history_token_ids_flat=history_flat,
        history_token_lengths=history_lengths,
    )

    history_json_path = sidecar_dir / "history_refs.json"
    history_json_path.write_text(
        json.dumps(
            {
                "history_paths": [str(path) for path in history_paths],
                **metadata,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return str(feature_path), str(history_json_path)


def collect_failure_snapshot(
    args: argparse.Namespace,
    *,
    env,
    model,
    task_description: str,
    task_id: int,
    episode_idx: int,
    initial_state,
    failure_type: str,
    snapshot_dir: Path,
    history_window: int,
) -> Optional[Dict[str, object]]:
    snapshot_dir.mkdir(parents=True, exist_ok=True)
    pred_dir = snapshot_dir / "pred_subgoals"
    pred_dir.mkdir(parents=True, exist_ok=True)
    inputs_dir = snapshot_dir / "history_inputs"
    inputs_dir.mkdir(parents=True, exist_ok=True)
    failure_dir = snapshot_dir / "failure_context"
    failure_dir.mkdir(parents=True, exist_ok=True)

    obs = existing_cf.prepare_episode(env, initial_state=initial_state, num_steps_wait=int(args.num_steps_wait))
    model.reset()
    done = False
    t = int(args.num_steps_wait)
    decision_idx = 0
    action_counter = 0
    current_action = None
    active_subgoal_ref = None
    active_index = -1
    artifact_counter = 0
    history_tokens: Deque[List[int]] = deque(maxlen=max(0, int(history_window)))
    history_paths: Deque[str] = deque(maxlen=max(0, int(history_window)))

    failure_args = with_recovery_defaults(args, failure_type=str(failure_type))
    failure_plan = recovery_mod.build_failure_plan(
        failure_args,
        episode_idx=int(episode_idx),
        severity=str(args.failure_severity),
    )
    if str(failure_type) == "object_laydown":
        if hasattr(args, "exact_laydown_tilt_deg"):
            failure_plan["tilt_deg"] = float(getattr(args, "exact_laydown_tilt_deg"))
        exact_axis = str(getattr(args, "exact_laydown_axis", "") or "").strip()
        if exact_axis:
            failure_plan["tilt_axis"] = exact_axis
        if hasattr(args, "exact_laydown_yaw_deg"):
            failure_plan["laydown_yaw_deg"] = float(getattr(args, "exact_laydown_yaw_deg"))
    planned_failure_object_name = recovery_mod.pick_failure_object_name(env)
    planned_failure_object_initial_xyz = recovery_mod.get_object_body_xyz(env, planned_failure_object_name)
    episode_horizon = recovery_mod.resolve_max_env_steps(args.task_suite_name, args.max_env_steps)

    while t < episode_horizon + int(args.num_steps_wait):
        need_new_policy = action_counter == 0
        if need_new_policy:
            observation = base.build_observation(obs)
            obs_path = inputs_dir / f"task{int(task_id):02d}_ep{int(episode_idx):03d}_dec{int(decision_idx):03d}_t{int(t):03d}.png"
            base.save_rgb(observation["full_image"], obs_path)
            if int(history_window) > 0:
                encoded_obs = existing_cf.encode_observation_tokens(observation, model=model)
                history_tokens.append(np.asarray(encoded_obs, dtype=np.int64).reshape(-1).tolist())
                history_paths.append(str(obs_path))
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
            current_action = existing_cf.normalize_action_sequence(result["pred_action"])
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
            elif str(failure_type) == "object_laydown":
                perturb = recovery_mod.apply_object_laydown(
                    env=env,
                    object_name=failure_object_name,
                    tilt_deg=float(failure_plan["tilt_deg"]),
                    tilt_axis=str(failure_plan["tilt_axis"]),
                    yaw_deg=float(failure_plan["laydown_yaw_deg"]),
                    lift_m=float(failure_plan["lift_m"]),
                )
                obs = perturb["obs_after"]
                meta_extra = {
                    "actual_xy_delta_m": float(
                        np.linalg.norm(np.asarray(perturb["body_xy_after"]) - np.asarray(perturb["body_xy_before"]))
                    ),
                    "actual_gripper_xy_delta_m": 0.0,
                    "actual_laydown_tilt_deg": float(failure_plan.get("tilt_deg", 0.0) or 0.0),
                    "actual_laydown_axis": str(failure_plan.get("tilt_axis", "")),
                    "actual_laydown_yaw_deg": float(failure_plan.get("laydown_yaw_deg", 0.0) or 0.0),
                }
            else:
                raise ValueError(f"Unsupported failure_type: {failure_type}")

            failure_observation = base.build_observation(obs)
            failure_obs_path = failure_dir / "failure_obs.png"
            base.save_rgb(failure_observation["full_image"], failure_obs_path)
            failure_obs_tokens = existing_cf.encode_observation_tokens(failure_observation, model=model)
            failure_snapshot = recovery_mod.snapshot_env_runtime_state(env)
            recovery_start_t = int(t) + int(perturb_extra_steps) + 1
            feature_path, history_ref_path = _save_history_sidecar(
                failure_dir,
                obs_token_ids=np.asarray(failure_obs_tokens, dtype=np.int64).reshape(-1),
                history_token_ids=list(history_tokens),
                history_paths=list(history_paths),
                metadata={
                    "task_id": int(task_id),
                    "episode_idx": int(episode_idx),
                    "failure_type": str(failure_type),
                },
            )
            return {
                "snapshot": failure_snapshot,
                "failure_observation": failure_observation,
                "failure_obs_tokens": np.asarray(failure_obs_tokens, dtype=np.int64).reshape(-1),
                "history_token_ids": [list(tokens) for tokens in history_tokens],
                "history_paths": [str(path) for path in history_paths],
                "obs_path": str(failure_obs_path),
                "feature_path": str(feature_path),
                "history_ref_path": str(history_ref_path),
                "active_index": int(active_index),
                "active_subgoal_ref": copy.deepcopy(active_subgoal_ref),
                "decision_idx_next": int(decision_idx),
                "continuation_action": (
                    np.asarray(current_action, dtype=np.float32).copy()
                    if current_action is not None
                    else np.empty((0, 0), dtype=np.float32)
                ),
                "continuation_action_counter": int(max(0, int(action_counter) - 1)),
                "recovery_start_t": int(recovery_start_t),
                "failure_plan": copy.deepcopy(failure_plan),
                "failure_meta": {
                    "failure_type": str(failure_type),
                    "failure_family": existing_cf.family_tag(str(failure_type)),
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


def run_fixed_milestone_recovery(
    env_state: Dict[str, object],
    milestone: Optional[Dict[str, object]],
    *,
    args: argparse.Namespace,
    env,
    model,
    task_description: str,
    task_id: int,
    episode_idx: int,
    max_chunks: int,
    trial_dir: Path,
    use_fixed_milestone: bool = True,
) -> Dict[str, object]:
    local_args = copy.deepcopy(args)
    local_args.recovery_horizon = int(max_chunks)
    trial_dir.mkdir(parents=True, exist_ok=True)
    pred_dir = trial_dir / "pred_subgoals"
    pred_dir.mkdir(parents=True, exist_ok=True)

    def _annotate_rollout_frame(image_rgb: np.ndarray, caption: str) -> Image.Image:
        image = Image.fromarray(np.asarray(image_rgb, dtype=np.uint8), mode="RGB")
        draw = ImageDraw.Draw(image)
        draw.rectangle((0, 0, image.width, 26), fill=(0, 0, 0))
        draw.text((6, 5), str(caption), fill=(255, 255, 255))
        return image

    def _save_rollout_debug_artifacts(frames: List[Image.Image], final_rgb: np.ndarray) -> Tuple[str, str]:
        gif_path = trial_dir / "actual_obs.gif"
        final_obs_path = trial_dir / "final_obs.png"
        Image.fromarray(np.asarray(final_rgb, dtype=np.uint8), mode="RGB").save(final_obs_path)
        if frames:
            frames[0].save(
                gif_path,
                save_all=True,
                append_images=frames[1:],
                duration=220,
                loop=0,
            )
            return str(gif_path), str(final_obs_path)
        return "", str(final_obs_path)

    def _save_rollout_signal_buffers(buffers: Dict[str, object]) -> str:
        out_path = trial_dir / "recovery_rollout_signals.npz"
        actions = np.asarray(buffers.get("actions", []), dtype=np.float32)
        ee_pos = np.asarray(buffers.get("ee_pos", []), dtype=np.float32)
        gripper_states = np.asarray(buffers.get("gripper_states", []), dtype=np.float32)
        action_dim = int(buffers.get("action_dim", len(base.get_libero_dummy_action())) or len(base.get_libero_dummy_action()))
        if actions.size == 0:
            actions = np.zeros((0, action_dim), dtype=np.float32)
        else:
            actions = actions.reshape(-1, action_dim)
        if ee_pos.size == 0:
            ee_pos = np.zeros((0, 3), dtype=np.float32)
        else:
            ee_pos = ee_pos.reshape(-1, 3)
        if gripper_states.size == 0:
            gripper_states = np.zeros((0, 2), dtype=np.float32)
        else:
            gripper_states = gripper_states.reshape(-1, 2)
        np.savez_compressed(
            out_path,
            actions=actions,
            ee_pos=ee_pos,
            gripper_states=gripper_states,
        )
        return str(out_path)

    def _collect_terminal_debug() -> Dict[str, object]:
        wrapped = recovery_mod.get_wrapped_env(env)
        debug: Dict[str, object] = {
            "env_check_success": bool(env.check_success()),
            "goal_predicates": [],
            "object_positions": {},
            "site_positions": {},
        }
        parsed_problem = getattr(wrapped, "parsed_problem", {}) or {}
        goal_state = list(parsed_problem.get("goal_state", []) or [])
        object_states_dict = getattr(wrapped, "object_states_dict", {}) or {}
        obj_body_id = getattr(wrapped, "obj_body_id", {}) or {}
        object_sites_dict = getattr(wrapped, "object_sites_dict", {}) or {}
        for state in goal_state:
            state_list = list(state) if isinstance(state, (list, tuple)) else [state]
            predicate_debug: Dict[str, object] = {
                "state": state_list,
                "value": bool(wrapped._eval_predicate(state_list)),
            }
            if len(state_list) == 3:
                object_name = str(state_list[1])
                region_name = str(state_list[2])
                if object_name in obj_body_id:
                    predicate_debug["object_position_xyz"] = (
                        np.asarray(wrapped.sim.data.body_xpos[obj_body_id[object_name]], dtype=np.float64).tolist()
                    )
                    debug["object_positions"][object_name] = predicate_debug["object_position_xyz"]
                if region_name in object_sites_dict:
                    predicate_debug["site_position_xyz"] = (
                        np.asarray(wrapped.sim.data.get_site_xpos(region_name), dtype=np.float64).tolist()
                    )
                    debug["site_positions"][region_name] = predicate_debug["site_position_xyz"]
                if object_name in object_states_dict and region_name in object_states_dict:
                    region_state = object_states_dict[region_name]
                    object_state = object_states_dict[object_name]
                    predicate_debug["check_contact"] = bool(region_state.check_contact(object_state))
                    region_obj = wrapped.get_object(region_name)
                    if hasattr(region_obj, "in_box"):
                        predicate_debug["check_contain"] = bool(region_state.check_contain(object_state))
                    else:
                        predicate_debug["check_contain"] = None
                        predicate_debug["check_contain_skipped"] = "region_object_has_no_in_box"
            debug["goal_predicates"].append(predicate_debug)
        return debug

    recovery_mod.restore_env_runtime_state(env, env_state["snapshot"])
    model.reset()

    obs = base.render_current_observation(env)
    done = bool(env_state.get("done_after_failure", False))
    t = int(env_state["recovery_start_t"])
    decision_idx = int(env_state["decision_idx_next"])
    current_action = None
    action_counter = 0
    current_action_recovery = False
    recovery_remaining = int(local_args.recovery_horizon)
    recovery_chunks = 0
    steps_after_failure = 0
    first_success_step = None
    artifact_counter = 0
    episode_horizon = recovery_mod.resolve_max_env_steps(local_args.task_suite_name, local_args.max_env_steps)
    episode_replay = recovery_mod.init_episode_replay_buffers()

    rollout_frames: List[Image.Image] = []
    recovery_agent_frames: List[np.ndarray] = []
    recovery_wrist_frames: List[np.ndarray] = []
    failure_observation = env_state.get("failure_observation", None)
    if isinstance(failure_observation, dict) and "full_image" in failure_observation:
        rollout_frames.append(
            _annotate_rollout_frame(
                np.asarray(failure_observation["full_image"], dtype=np.uint8),
                "failure_obs",
            )
        )

    candidate_index = int(milestone.get("bank_index", milestone.get("candidate_index", -1))) if milestone is not None else -1
    delta_index = int(milestone.get("delta_index", 0)) if milestone is not None else 0
    start_agent_image = None
    start_wrist_image = None
    if isinstance(failure_observation, dict):
        if "full_image" in failure_observation and failure_observation["full_image"] is not None:
            start_agent_image = np.asarray(failure_observation["full_image"], dtype=np.uint8)
        if "wrist_image" in failure_observation and failure_observation["wrist_image"] is not None:
            start_wrist_image = np.asarray(failure_observation["wrist_image"], dtype=np.uint8)

    while t < episode_horizon + int(local_args.num_steps_wait):
        in_recovery = recovery_remaining > 0
        if in_recovery:
            need_new_policy = True if str(local_args.recovery_granularity) == "env_step" else action_counter == 0
        else:
            need_new_policy = action_counter == 0

        if need_new_policy:
            observation = base.build_observation(obs)
            stem = (
                f"task{int(task_id):02d}_ep{int(episode_idx):03d}_cand{int(candidate_index):03d}"
                f"_dec{int(decision_idx):03d}_t{int(t):03d}"
            )
            _is_milestone_guided = bool(in_recovery and use_fixed_milestone and milestone is not None)
            _timing_t0 = time.time()
            result = recovery_mod.run_policy_step(
                args=local_args,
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
                fixed_ref=(milestone if _is_milestone_guided else None),
                failure_object_name="",
                action_chunk_override=(
                    int(local_args.replan_action_chunk)
                    if (in_recovery and int(local_args.replan_action_chunk) > 0)
                    else None
                ),
                reset_model=False,
            )
            _timing_dt = time.time() - _timing_t0
            _timing_tag = "MILESTONE_GUIDED" if _is_milestone_guided else "BASE_POLICY"
            print(
                f"[TIMING] {_timing_tag} dt={_timing_dt:.4f} task={int(task_id)} ep={int(episode_idx)} "
                f"cand={int(candidate_index)} dec={int(decision_idx)} t={int(t)}",
                flush=True,
            )
            artifact_counter += 1
            pred_action = existing_cf.normalize_action_sequence(result["pred_action"])
            if in_recovery:
                recovery_chunks += 1
                if str(local_args.recovery_granularity) == "env_step":
                    applied_action = np.asarray(pred_action[0], dtype=np.float32)
                    current_action = None
                    action_counter = 0
                else:
                    current_action = pred_action
                    if (
                        int(local_args.replan_action_chunk) > 0
                        and int(local_args.action_chunk) > 0
                        and int(current_action.shape[0]) > int(local_args.action_chunk)
                    ):
                        current_action = np.asarray(current_action[: int(local_args.action_chunk)], dtype=np.float32)
                    action_counter = int(current_action.shape[0])
                    applied_action = np.asarray(current_action[-action_counter], dtype=np.float32)
                current_action_recovery = True
                recovery_remaining = max(0, int(recovery_remaining) - 1)
            else:
                current_action = pred_action
                action_counter = int(current_action.shape[0])
                applied_action = np.asarray(current_action[-action_counter], dtype=np.float32)
                current_action_recovery = False
            decision_idx += 1
        else:
            applied_action = np.asarray(current_action[-action_counter], dtype=np.float32)

        obs, _, done, _ = env.step(np.asarray(applied_action, dtype=np.float32).tolist())
        recovery_mod.append_episode_replay_step(episode_replay, env=env, obs=obs, action=applied_action)
        steps_after_failure += 1
        current_observation = base.build_observation(obs)
        step_is_recovery = bool(current_action_recovery)
        phase_name = "recovery" if step_is_recovery else "normal"
        rollout_frames.append(
            _annotate_rollout_frame(
                np.asarray(current_observation["full_image"], dtype=np.uint8),
                f"{phase_name} step={int(steps_after_failure)} t={int(t + 1)}",
            )
        )
        if step_is_recovery:
            recovery_agent_frames.append(np.asarray(current_observation["full_image"], dtype=np.uint8))
            wrist_image = current_observation.get("wrist_image", None)
            if wrist_image is not None:
                recovery_wrist_frames.append(np.asarray(wrist_image, dtype=np.uint8))
        if first_success_step is None and bool(env.check_success()):
            first_success_step = int(steps_after_failure)

        if current_action is not None and action_counter > 0 and ((not current_action_recovery) or str(local_args.recovery_granularity) == "decision"):
            action_counter -= 1
            if action_counter <= 0:
                current_action_recovery = False

        t += 1
        if done:
            break

    final_success = bool(env.check_success())
    if final_success and first_success_step is not None:
        recovery_steps = int(first_success_step)
    else:
        recovery_steps = int(steps_after_failure)

    final_observation = base.build_observation(obs)
    actual_obs_gif_path, final_obs_path = _save_rollout_debug_artifacts(
        rollout_frames,
        np.asarray(final_observation["full_image"], dtype=np.uint8),
    )
    recovery_signal_rollout_path = _save_rollout_signal_buffers(episode_replay)
    terminal_debug = _collect_terminal_debug()
    if use_fixed_milestone and milestone is not None:
        recovery_progress_summary = compute_recovery_progress(
            start_agent_image=start_agent_image,
            recovery_agent_images=recovery_agent_frames,
            fixed_agent_image_path=str(milestone.get("pred_subgoal_path", "") or ""),
            start_wrist_image=start_wrist_image,
            recovery_wrist_images=recovery_wrist_frames,
            fixed_wrist_image_path=str(milestone.get("pred_wrist_subgoal_path", "") or ""),
        )
    else:
        recovery_progress_summary = {
            "available": False,
            "reason": "no_fixed_milestone_reference",
            "combined_best_progress": 0.0,
            "combined_end_progress": 0.0,
            "combined_regression": 0.0,
        }
    recovery_progress_path = write_recovery_progress_json(trial_dir / "recovery_progress.json", recovery_progress_summary)
    best_progress = float(recovery_progress_summary.get("combined_best_progress", 0.0) or 0.0)
    end_progress = float(recovery_progress_summary.get("combined_end_progress", 0.0) or 0.0)
    regression = float(recovery_progress_summary.get("combined_regression", 0.0) or 0.0)
    final_success_reward = float(local_args.reward_final_success_weight) * float(final_success)
    best_progress_reward = float(local_args.reward_best_progress_weight) * best_progress
    end_progress_reward = float(local_args.reward_end_progress_weight) * end_progress
    regression_penalty = float(local_args.reward_regression_weight) * regression
    shaped_reward = final_success_reward + best_progress_reward + end_progress_reward - regression_penalty

    obs_tokens = np.asarray(env_state["failure_obs_tokens"], dtype=np.int64).reshape(-1)
    milestone_tokens = (
        np.asarray(milestone["fixed_subgoal_token_ids"], dtype=np.int64).reshape(-1)
        if (milestone is not None and milestone.get("fixed_subgoal_token_ids", None) is not None)
        else np.empty((0,), dtype=np.int64)
    )
    return {
        "task_id": f"libero_task{int(task_id):02d}",
        "episode_id": int(episode_idx),
        "failure_id": "",
        "failure_family": existing_cf.family_tag(str(env_state["failure_meta"]["failure_type"])),
        "failure_type": str(env_state["failure_meta"]["failure_type"]),
        "active_index": int(env_state["active_index"]),
        "candidate_index": int(candidate_index),
        "candidate_type": existing_cf.candidate_type_from_delta(int(delta_index)),
        "delta_index": int(delta_index),
        "used_fixed_milestone": int(bool(use_fixed_milestone and milestone is not None)),
        "baseline_policy": "" if (use_fixed_milestone and milestone is not None) else "nofix_redenoise",
        "obs_embed": obs_tokens.tolist(),
        "milestone_embed": milestone_tokens.tolist(),
        "final_success": int(final_success),
        "reward": float(shaped_reward),
        "final_success_reward": float(final_success_reward),
        "reward_components": {
            "final_success_reward": float(final_success_reward),
            "best_progress_reward": float(best_progress_reward),
            "end_progress_reward": float(end_progress_reward),
            "regression_penalty": float(regression_penalty),
        },
        "recovery_progress_score": float(best_progress),
        "best_progress": float(best_progress),
        "end_progress": float(end_progress),
        "regression": float(regression),
        "reward_weights": {
            "final_success_weight": float(local_args.reward_final_success_weight),
            "best_progress_weight": float(local_args.reward_best_progress_weight),
            "end_progress_weight": float(local_args.reward_end_progress_weight),
            "regression_weight": float(local_args.reward_regression_weight),
        },
        "recovery_progress_path": str(recovery_progress_path),
        "recovery_progress_summary": recovery_progress_summary,
        "recovery_chunks": int(recovery_chunks),
        "recovery_steps": int(recovery_steps),
        "actual_obs_gif_path": str(actual_obs_gif_path),
        "final_obs_path": str(final_obs_path),
        "recovery_signal_rollout_path": str(recovery_signal_rollout_path),
        "terminal_debug": terminal_debug,
    }


def run_continue_chunk_baseline(
    env_state: Dict[str, object],
    *,
    args: argparse.Namespace,
    env,
    model,
    task_description: str,
    task_id: int,
    episode_idx: int,
    trial_dir: Path,
    restore_snapshot: bool = True,
    reset_model: bool = True,
) -> Dict[str, object]:
    local_args = copy.deepcopy(args)
    trial_dir.mkdir(parents=True, exist_ok=True)
    pred_dir = trial_dir / "pred_subgoals"
    pred_dir.mkdir(parents=True, exist_ok=True)

    def _annotate_rollout_frame(image_rgb: np.ndarray, caption: str) -> Image.Image:
        image = Image.fromarray(np.asarray(image_rgb, dtype=np.uint8), mode="RGB")
        draw = ImageDraw.Draw(image)
        draw.rectangle((0, 0, image.width, 26), fill=(0, 0, 0))
        draw.text((6, 5), str(caption), fill=(255, 255, 255))
        return image

    def _save_rollout_debug_artifacts(frames: List[Image.Image], final_rgb: np.ndarray) -> Tuple[str, str]:
        gif_path = trial_dir / "actual_obs.gif"
        final_obs_path = trial_dir / "final_obs.png"
        Image.fromarray(np.asarray(final_rgb, dtype=np.uint8), mode="RGB").save(final_obs_path)
        if frames:
            frames[0].save(
                gif_path,
                save_all=True,
                append_images=frames[1:],
                duration=220,
                loop=0,
            )
            return str(gif_path), str(final_obs_path)
        return "", str(final_obs_path)

    def _collect_terminal_debug() -> Dict[str, object]:
        wrapped = recovery_mod.get_wrapped_env(env)
        debug: Dict[str, object] = {
            "env_check_success": bool(env.check_success()),
            "goal_predicates": [],
            "object_positions": {},
            "site_positions": {},
        }
        parsed_problem = getattr(wrapped, "parsed_problem", {}) or {}
        goal_state = list(parsed_problem.get("goal_state", []) or [])
        object_states_dict = getattr(wrapped, "object_states_dict", {}) or {}
        obj_body_id = getattr(wrapped, "obj_body_id", {}) or {}
        object_sites_dict = getattr(wrapped, "object_sites_dict", {}) or {}
        for state in goal_state:
            state_list = list(state) if isinstance(state, (list, tuple)) else [state]
            predicate_debug: Dict[str, object] = {
                "state": state_list,
                "value": bool(wrapped._eval_predicate(state_list)),
            }
            if len(state_list) == 3:
                object_name = str(state_list[1])
                region_name = str(state_list[2])
                if object_name in obj_body_id:
                    predicate_debug["object_position_xyz"] = (
                        np.asarray(wrapped.sim.data.body_xpos[obj_body_id[object_name]], dtype=np.float64).tolist()
                    )
                    debug["object_positions"][object_name] = predicate_debug["object_position_xyz"]
                if region_name in object_sites_dict:
                    predicate_debug["site_position_xyz"] = (
                        np.asarray(wrapped.sim.data.get_site_xpos(region_name), dtype=np.float64).tolist()
                    )
                    debug["site_positions"][region_name] = predicate_debug["site_position_xyz"]
                if object_name in object_states_dict and region_name in object_states_dict:
                    region_state = object_states_dict[region_name]
                    object_state = object_states_dict[object_name]
                    predicate_debug["check_contact"] = bool(region_state.check_contact(object_state))
                    region_obj = wrapped.get_object(region_name)
                    if hasattr(region_obj, "in_box"):
                        predicate_debug["check_contain"] = bool(region_state.check_contain(object_state))
                    else:
                        predicate_debug["check_contain"] = None
                        predicate_debug["check_contain_skipped"] = "region_object_has_no_in_box"
            debug["goal_predicates"].append(predicate_debug)
        return debug

    if restore_snapshot:
        recovery_mod.restore_env_runtime_state(env, env_state["snapshot"])
    if reset_model:
        model.reset()

    obs = base.render_current_observation(env)
    done = bool(env_state.get("done_after_failure", False))
    t = int(env_state["recovery_start_t"])
    decision_idx = int(env_state["decision_idx_next"])
    current_action = np.asarray(env_state.get("continuation_action", np.empty((0, 0))), dtype=np.float32)
    action_counter = int(env_state.get("continuation_action_counter", 0) or 0)
    if current_action.ndim != 2 or current_action.shape[0] <= 0:
        current_action = None
        action_counter = 0
    else:
        action_counter = min(max(0, action_counter), int(current_action.shape[0]))

    steps_after_failure = 0
    continued_chunk_steps = 0
    normal_policy_chunks = 0
    first_success_step = None
    artifact_counter = 0
    episode_horizon = recovery_mod.resolve_max_env_steps(local_args.task_suite_name, local_args.max_env_steps)
    episode_replay = recovery_mod.init_episode_replay_buffers()

    rollout_frames: List[Image.Image] = []
    failure_observation = env_state.get("failure_observation", None)
    if isinstance(failure_observation, dict) and "full_image" in failure_observation:
        rollout_frames.append(
            _annotate_rollout_frame(
                np.asarray(failure_observation["full_image"], dtype=np.uint8),
                "failure_obs",
            )
        )

    while t < episode_horizon + int(local_args.num_steps_wait):
        if action_counter > 0 and current_action is not None:
            applied_action = np.asarray(current_action[-action_counter], dtype=np.float32)
            phase_name = "continued_chunk"
            continued_chunk_steps += 1
        else:
            observation = base.build_observation(obs)
            stem = f"task{int(task_id):02d}_ep{int(episode_idx):03d}_continue_dec{int(decision_idx):03d}_t{int(t):03d}"
            result = recovery_mod.run_policy_step(
                args=local_args,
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
            pred_action = existing_cf.normalize_action_sequence(result["pred_action"])
            current_action = pred_action
            action_counter = int(current_action.shape[0])
            applied_action = np.asarray(current_action[-action_counter], dtype=np.float32)
            phase_name = "normal_after_chunk"
            normal_policy_chunks += 1
            decision_idx += 1

        obs, _, done, _ = env.step(np.asarray(applied_action, dtype=np.float32).tolist())
        recovery_mod.append_episode_replay_step(episode_replay, env=env, obs=obs, action=applied_action)
        steps_after_failure += 1
        current_observation = base.build_observation(obs)
        rollout_frames.append(
            _annotate_rollout_frame(
                np.asarray(current_observation["full_image"], dtype=np.uint8),
                f"{phase_name} t={int(t)} success={int(env.check_success())}",
            )
        )
        if bool(env.check_success()) and first_success_step is None:
            first_success_step = int(steps_after_failure)

        if current_action is not None and action_counter > 0:
            action_counter -= 1
        t += 1
        if done or bool(env.check_success()):
            break

    final_observation = base.build_observation(obs)
    final_rgb = np.asarray(final_observation["full_image"], dtype=np.uint8)
    final_success = bool(env.check_success())
    actual_obs_gif_path, final_obs_path = _save_rollout_debug_artifacts(rollout_frames, final_rgb)
    failure_meta = dict(env_state.get("failure_meta", {}) or {})
    signal_npz_path: Path | None = None
    signal_hdf5_path: Path | None = None
    actions = np.asarray(episode_replay.get("actions", []), dtype=np.float32)
    ee_pos = np.asarray(episode_replay.get("ee_pos", []), dtype=np.float32)
    gripper_states = np.asarray(episode_replay.get("gripper_states", []), dtype=np.float32)
    action_dim = int(episode_replay.get("action_dim", len(base.get_libero_dummy_action())))
    actions = actions.reshape(-1, action_dim)
    ee_pos = ee_pos.reshape(-1, 3)
    gripper_states = gripper_states.reshape(-1, 2)
    if bool(getattr(local_args, "save_continue_signal_npz", True)):
        signal_npz_path = trial_dir / "continue_rollout_signals.npz"
        np.savez_compressed(
            signal_npz_path,
            actions=actions,
            ee_pos=ee_pos,
            gripper_states=gripper_states,
            failure_meta_json=json.dumps(failure_meta, ensure_ascii=False),
            recovery_start_t=np.asarray([int(env_state.get("recovery_start_t", -1))], dtype=np.int32),
            base_active_index=np.asarray([int(env_state.get("active_index", -1))], dtype=np.int32),
            decision_idx_next=np.asarray([int(env_state.get("decision_idx_next", -1))], dtype=np.int32),
            final_success=np.asarray([int(final_success)], dtype=np.int32),
        )
    if bool(getattr(local_args, "save_continue_signal_hdf5", True)):
        signal_hdf5_path = trial_dir / "continue_rollout_signals.hdf5"
        recovery_mod.write_episode_replay_hdf5(
            signal_hdf5_path,
            episode_replay,
            task_suite_name=str(local_args.task_suite_name),
            task_id=int(task_id),
            episode_idx=int(episode_idx),
            mode="continue_chunk_then_vanilla",
            severity=str(getattr(local_args, "failure_severity", "")),
            failure_type=str(failure_meta.get("failure_type", "")),
            failure_t_fail=int(failure_meta.get("t_fail", local_args.failure_t_fail_min)),
            success=bool(final_success),
        )
        with h5py.File(signal_hdf5_path, "a") as h5:
            demo = h5["data"]["demo_0"]
            demo.attrs["failure_meta"] = json.dumps(failure_meta, ensure_ascii=False)
            demo.attrs["recovery_start_t"] = int(env_state.get("recovery_start_t", -1))
            demo.attrs["base_active_index"] = int(env_state.get("active_index", -1))
            demo.attrs["decision_idx_next"] = int(env_state.get("decision_idx_next", -1))
    terminal_debug = _collect_terminal_debug()

    return {
        "task_id": f"libero_task{int(task_id):02d}",
        "episode_id": int(episode_idx),
        "failure_id": "",
        "failure_family": existing_cf.family_tag(str(env_state["failure_meta"]["failure_type"])),
        "failure_type": str(env_state["failure_meta"]["failure_type"]),
        "active_index": int(env_state["active_index"]),
        "candidate_index": -2,
        "candidate_type": "continue_chunk",
        "delta_index": 0,
        "used_fixed_milestone": 0,
        "baseline_policy": "continue_chunk_then_vanilla",
        "obs_embed": np.asarray(env_state["failure_obs_tokens"], dtype=np.int64).reshape(-1).tolist(),
        "milestone_embed": [],
        "final_success": int(final_success),
        "reward": float(final_success),
        "final_success_reward": float(final_success),
        "reward_components": {
            "final_success_reward": float(final_success),
            "best_progress_reward": 0.0,
            "end_progress_reward": 0.0,
            "regression_penalty": 0.0,
        },
        "recovery_progress_score": 0.0,
        "best_progress": 0.0,
        "end_progress": 0.0,
        "regression": 0.0,
        "reward_weights": {
            "final_success_weight": 1.0,
            "best_progress_weight": 0.0,
            "end_progress_weight": 0.0,
            "regression_weight": 0.0,
        },
        "recovery_progress_path": "",
        "recovery_progress_summary": {
            "available": False,
            "reason": "continue_chunk_baseline_has_no_fixed_milestone_reference",
        },
        "recovery_chunks": int(normal_policy_chunks),
        "recovery_steps": int(steps_after_failure),
        "continued_chunk_steps": int(continued_chunk_steps),
        "normal_policy_chunks_after_continuation": int(normal_policy_chunks),
        "first_success_step": first_success_step,
        "actual_obs_gif_path": str(actual_obs_gif_path),
        "final_obs_path": str(final_obs_path),
        "continue_rollout_signal_path": str(signal_npz_path) if signal_npz_path is not None else "",
        "continue_rollout_hdf5_path": str(signal_hdf5_path) if signal_hdf5_path is not None else "",
        "terminal_debug": terminal_debug,
    }


def _build_open_loop_bank(
    args: argparse.Namespace,
    *,
    env,
    model,
    initial_state,
    task_id: int,
    episode_idx: int,
    task_description: str,
    bank_dir: Path,
) -> List[Dict[str, object]]:
    obs = existing_cf.prepare_episode(env, initial_state=initial_state, num_steps_wait=int(args.num_steps_wait))
    bank_entries = build_imagination_bank(
        obs=base.build_observation(obs),
        instruction=task_description,
        horizon=int(args.bank_horizon),
        model=model,
        task_id=int(task_id),
        episode_idx=int(episode_idx),
        start_env_step=int(args.num_steps_wait),
        use_gripper=(not bool(args.disable_gripper)),
        output_dir=bank_dir,
        artifact_prefix=f"task{int(task_id):02d}_ep{int(episode_idx):03d}_imag",
    )
    save_bank_json(bank_dir / "imagination_bank.json", bank_entries)
    converted: List[Dict[str, object]] = []
    for entry in bank_entries:
        ref = entry.to_fixed_ref()
        ref["bank_index"] = int(entry.index)
        converted.append(ref)
    return converted


def _load_open_loop_bank_from_dir(
    source_root: str | Path,
    *,
    family_tag: str,
    task_id: int,
    episode_idx: int,
    horizon: int,
    bank_dir: Path,
) -> List[Dict[str, object]]:
    source_path = (
        Path(source_root).expanduser().resolve()
        / str(family_tag)
        / "imagination_bank"
        / f"task{int(task_id):02d}"
        / f"ep{int(episode_idx):03d}"
        / "imagination_bank.json"
    )
    if not source_path.exists():
        raise FileNotFoundError(f"Missing reusable open-loop bank: {source_path}")
    rows = json.loads(source_path.read_text(encoding="utf-8"))
    entries: List[MilestoneBankEntry] = []
    for row in rows:
        if int(horizon) > 0 and len(entries) >= int(horizon):
            break
        entries.append(
            MilestoneBankEntry(
                index=int(row.get("index", len(entries))),
                image_path=str(row.get("image_path", "") or ""),
                wrist_image_path=str(row.get("wrist_image_path", "") or ""),
                token_ids_path=str(row.get("token_ids_path", "") or ""),
                feature_path=str(row.get("feature_path", "") or ""),
                visual_asset_path=str(row.get("visual_asset_path", "") or ""),
                token_ids=np.asarray(row.get("token_ids", []), dtype=np.int64).reshape(-1),
                metadata=dict(row.get("metadata", {}) or {}),
            )
        )
    save_bank_json(bank_dir / "imagination_bank.json", entries)
    converted: List[Dict[str, object]] = []
    for entry in entries:
        ref = entry.to_fixed_ref()
        ref["bank_index"] = int(entry.index)
        converted.append(ref)
    return converted


def _candidate_slot_names_for_offsets(offsets: Sequence[int]) -> List[str]:
    default_by_offset = {
        -3: "prev3",
        -2: "prev2",
        -1: "prev",
        0: "curr",
        1: "near",
        2: "mid",
        3: "far3",
        4: "far",
    }
    return [str(default_by_offset.get(int(offset), f"delta{int(offset):+d}")) for offset in offsets]


def _build_real_rewind_refs(
    failure_state: Dict[str, object],
    offsets: Sequence[int],
) -> List[Tuple[int, int, int, Dict[str, object]]]:
    history_tokens = [list(x) for x in failure_state.get("history_token_ids", [])]
    history_paths = [str(x) for x in failure_state.get("history_paths", [])]
    active_index = int(failure_state.get("active_index", -1))
    if not history_tokens or not history_paths:
        return []
    first_abs_index = active_index - len(history_tokens) + 1
    rows: List[Tuple[int, int, int, Dict[str, object]]] = []
    seen_abs: set[int] = set()
    for slot_id, offset in enumerate(offsets):
        abs_index = active_index + int(offset)
        pos = abs_index - first_abs_index
        if pos < 0 or pos >= len(history_tokens):
            continue
        if abs_index in seen_abs:
            continue
        seen_abs.add(abs_index)
        ref = {
            "bank_index": int(abs_index),
            "candidate_index": int(abs_index),
            "delta_index": int(offset),
            "pred_subgoal_path": str(history_paths[pos]),
            "pred_wrist_subgoal_path": "",
            "pred_token_ids_path": str(failure_state.get("feature_path", "") or ""),
            "fixed_subgoal_token_ids": np.asarray(history_tokens[pos], dtype=np.int64).reshape(-1),
            "metadata": {
                "candidate_source": "real_rewind_history",
                "history_position": int(pos),
                "history_abs_decision_index": int(abs_index),
                "offset_from_active_index": int(offset),
                "active_index": int(active_index),
            },
        }
        rows.append((int(slot_id), int(offset), int(abs_index), ref))
    return rows


def _build_clean_rollout_bank(
    args: argparse.Namespace,
    *,
    model,
    task_id: int,
    episode_indices: Sequence[int],
    episode_idx: int,
    out_root: Path,
) -> List[Dict[str, object]]:
    clean_results_path = existing_cf.ensure_clean_bank_for_task(
        args=args,
        task_id=int(task_id),
        episode_indices=episode_indices,
        out_root=out_root,
    )
    bank_entries = load_bank_from_results_json(
        clean_results_path,
        model=model,
        episode_idx=int(episode_idx),
        horizon=int(args.bank_horizon) if int(args.bank_horizon) > 0 else 0,
        index_field="decision_idx",
    )
    converted: List[Dict[str, object]] = []
    for entry in bank_entries:
        ref = entry.to_fixed_ref()
        ref["bank_index"] = int(entry.index)
        converted.append(ref)
    return converted


def collect_counterfactual_trials(args: argparse.Namespace) -> Tuple[List[Dict[str, object]], Dict[str, object]]:
    task_ids = existing_cf.parse_int_list_required(args.task_ids)
    episode_indices = existing_cf.parse_int_list_required(args.episode_indices)
    failure_families = existing_cf.parse_str_list(args.failure_families)
    candidate_offsets = existing_cf.parse_int_list_required(args.candidate_offsets)
    real_rewind_offsets = (
        existing_cf.parse_int_list_required(args.real_rewind_offsets)
        if str(args.real_rewind_offsets).strip()
        else []
    )
    out_root = build_output_root(args)
    out_root.mkdir(parents=True, exist_ok=True)
    (out_root / "run_args.json").write_text(json.dumps(vars(args), indent=2), encoding="utf-8")

    task_models: Dict[int, object] = {}
    task_recovery_models: Dict[int, object] = {}
    task_envs: Dict[int, object] = {}
    task_descriptions: Dict[int, str] = {}
    task_initial_states: Dict[int, object] = {}
    bank_cache: Dict[Tuple[int, int], List[Dict[str, object]]] = {}
    all_records: List[Dict[str, object]] = []
    summary: Dict[str, object] = {
        "task_suite_name": str(args.task_suite_name),
        "task_ids": task_ids,
        "episode_indices": episode_indices,
        "failure_families": failure_families,
        "candidate_offsets": candidate_offsets,
        "real_rewind_offsets": real_rewind_offsets,
        "bank_source": str(args.bank_source),
        "bank_horizon": int(args.bank_horizon),
        "families": {},
    }
    all_baseline_records: List[Dict[str, object]] = []

    try:
        for task_id in task_ids:
            task, initial_states, env, task_description = existing_cf.build_task_context(args, task_id=int(task_id))
            _ = task
            task_envs[int(task_id)] = env
            task_descriptions[int(task_id)] = task_description
            task_initial_states[int(task_id)] = initial_states
            task_models[int(task_id)] = base.build_model(args, out_root / "_bootstrap" / f"task{int(task_id):02d}")
            recovery_emu_hub = str(getattr(args, "recovery_emu_hub", "") or "").strip()
            if recovery_emu_hub:
                recovery_args = copy.deepcopy(args)
                recovery_args.emu_hub = recovery_emu_hub
                task_recovery_models[int(task_id)] = base.build_model(
                    recovery_args,
                    out_root / "_bootstrap_recovery" / f"task{int(task_id):02d}",
                )
            else:
                task_recovery_models[int(task_id)] = task_models[int(task_id)]

        available_cases = [(int(task_id), int(episode_idx)) for task_id in task_ids for episode_idx in episode_indices]
        if int(args.num_failures_per_family) > len(available_cases):
            raise ValueError(
                f"Requested {args.num_failures_per_family} failures per family, but only {len(available_cases)} task/episode cases are available."
            )

        for failure_type in failure_families:
            family_tag = existing_cf.family_tag(str(failure_type))
            family_dir = out_root / family_tag
            family_dir.mkdir(parents=True, exist_ok=True)
            family_records: List[Dict[str, object]] = []
            skipped_cases: List[Dict[str, object]] = []
            failures_built = 0
            family_records_path = family_dir / "records.jsonl"
            family_baseline_records_path = family_dir / "baseline_records.jsonl"
            if family_records_path.exists():
                family_records_path.unlink()
            if family_baseline_records_path.exists():
                family_baseline_records_path.unlink()

            for task_id, episode_idx in available_cases:
                if failures_built >= int(args.num_failures_per_family):
                    break
                env = task_envs[int(task_id)]
                model = task_models[int(task_id)]
                recovery_model = task_recovery_models[int(task_id)]
                task_description = task_descriptions[int(task_id)]
                initial_state = task_initial_states[int(task_id)][int(episode_idx)]

                needs_fixed_candidate_bank = (not bool(args.skip_fixed_candidate_trials)) and not bool(real_rewind_offsets)
                bank_refs: List[Dict[str, object]] = []
                if needs_fixed_candidate_bank:
                    bank_key = (int(task_id), int(episode_idx))
                    if bank_key not in bank_cache:
                        bank_dir = family_dir / "imagination_bank" / f"task{int(task_id):02d}" / f"ep{int(episode_idx):03d}"
                        if str(args.bank_source) == "open_loop":
                            if str(args.reuse_open_loop_bank_dir).strip():
                                bank_cache[bank_key] = _load_open_loop_bank_from_dir(
                                    args.reuse_open_loop_bank_dir,
                                    family_tag=family_tag,
                                    task_id=int(task_id),
                                    episode_idx=int(episode_idx),
                                    horizon=int(args.bank_horizon),
                                    bank_dir=bank_dir,
                                )
                            else:
                                bank_cache[bank_key] = _build_open_loop_bank(
                                    args,
                                    env=env,
                                    model=model,
                                    initial_state=initial_state,
                                    task_id=int(task_id),
                                    episode_idx=int(episode_idx),
                                    task_description=task_description,
                                    bank_dir=bank_dir,
                                )
                        else:
                            bank_cache[bank_key] = _build_clean_rollout_bank(
                                args,
                                model=model,
                                task_id=int(task_id),
                                episode_indices=episode_indices,
                                episode_idx=int(episode_idx),
                                out_root=out_root,
                            )
                            (bank_dir / "bank_summary.json").parent.mkdir(parents=True, exist_ok=True)
                            (bank_dir / "bank_summary.json").write_text(
                                json.dumps(
                                    summarize_bank(
                                        [
                                            type("Entry", (), {
                                                "index": ref["bank_index"],
                                                "token_ids": ref.get("fixed_subgoal_token_ids", None),
                                            })()
                                            for ref in bank_cache[bank_key]
                                        ]
                                    ),
                                    indent=2,
                                ),
                                encoding="utf-8",
                            )

                    bank_refs = bank_cache[bank_key]
                    if not bank_refs:
                        skipped_cases.append({"task_id": int(task_id), "episode_idx": int(episode_idx), "reason": "empty_bank"})
                        continue

                snapshot_dir = family_dir / "failure_snapshots" / f"task{int(task_id):02d}" / f"ep{int(episode_idx):03d}"
                failure_state = collect_failure_snapshot(
                    args,
                    env=env,
                    model=model,
                    task_description=task_description,
                    task_id=int(task_id),
                    episode_idx=int(episode_idx),
                    initial_state=initial_state,
                    failure_type=str(failure_type),
                    snapshot_dir=snapshot_dir,
                    history_window=int(args.history_window),
                )
                if failure_state is None:
                    skipped_cases.append({"task_id": int(task_id), "episode_idx": int(episode_idx), "reason": "failure_not_triggered"})
                    continue

                active_index = int(failure_state["active_index"])
                candidate_specs = []
                if not bool(args.skip_fixed_candidate_trials):
                    candidate_specs = build_candidate_slots(
                        active_index=active_index,
                        horizon=len(bank_refs),
                        offsets=candidate_offsets,
                        slot_names=_candidate_slot_names_for_offsets(candidate_offsets),
                        index_base=0,
                        dedupe=True,
                    )
                    if not candidate_specs:
                        skipped_cases.append(
                            {
                                "task_id": int(task_id),
                                "episode_idx": int(episode_idx),
                                "reason": "empty_candidate_set",
                                "active_index": int(active_index),
                            }
                        )
                        continue

                failure_id = f"task{int(task_id):02d}_ep{int(episode_idx):03d}_{family_tag}_fail{int(failures_built):02d}"
                for candidate_spec in candidate_specs:
                    candidate_ref = copy.deepcopy(bank_refs[int(candidate_spec.candidate_index)])
                    candidate_ref["candidate_index"] = int(candidate_spec.candidate_index)
                    candidate_ref["delta_index"] = int(candidate_spec.delta_index)
                    trial_dir = family_dir / "trials" / failure_id / f"cand_{int(candidate_spec.candidate_index):03d}"
                    record = run_fixed_milestone_recovery(
                        env_state=failure_state,
                        milestone=candidate_ref,
                        args=args,
                        env=env,
                        model=recovery_model,
                        task_description=task_description,
                        task_id=int(task_id),
                        episode_idx=int(episode_idx),
                        max_chunks=int(args.recovery_horizon),
                        trial_dir=trial_dir,
                        use_fixed_milestone=True,
                    )
                    record.update(
                        {
                            "failure_id": str(failure_id),
                            "task_index": int(task_id),
                            "candidate_slot": int(candidate_spec.slot_id),
                            "candidate_type": str(candidate_spec.slot_name),
                            "candidate_slot_name": str(candidate_spec.slot_name),
                            "candidate_index": int(candidate_spec.candidate_index),
                            "delta_index": int(candidate_spec.delta_index),
                            "candidate_indices": [int(spec.candidate_index) for spec in candidate_specs],
                            "obs_token_ids": np.asarray(failure_state["failure_obs_tokens"], dtype=np.int64).reshape(-1).tolist(),
                            "history_token_ids": [list(tokens) for tokens in failure_state["history_token_ids"]],
                            "candidate_token_ids": np.asarray(candidate_ref.get("fixed_subgoal_token_ids", np.empty((0,), dtype=np.int64)), dtype=np.int64).reshape(-1).tolist(),
                            "obs_path_or_key": str(failure_state["obs_path"]),
                            "history_path_or_key": str(failure_state["history_ref_path"]),
                            "candidate_milestone_path_or_key": str(candidate_ref.get("pred_subgoal_path", "") or ""),
                            "obs_feature_path_or_key": str(failure_state["feature_path"]),
                            "history_feature_path_or_key": str(failure_state["feature_path"]),
                            "candidate_feature_path_or_key": str(candidate_ref.get("pred_token_ids_path", "") or ""),
                            "failure_type": str(failure_state["failure_meta"]["failure_type"]),
                            "failure_family": str(failure_state["failure_meta"]["failure_family"]),
                        }
                    )
                    family_records.append(record)
                    all_records.append(record)
                    with family_records_path.open("a", encoding="utf-8") as handle:
                        handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                    with (out_root / "records.partial.jsonl").open("a", encoding="utf-8") as handle:
                        handle.write(json.dumps(record, ensure_ascii=False) + "\n")

                if real_rewind_offsets:
                    real_rewind_refs = _build_real_rewind_refs(failure_state, real_rewind_offsets)
                    if not real_rewind_refs:
                        skipped_cases.append(
                            {
                                "task_id": int(task_id),
                                "episode_idx": int(episode_idx),
                                "reason": "empty_real_rewind_candidate_set",
                                "active_index": int(active_index),
                                "history_len": int(len(failure_state.get("history_token_ids", []))),
                            }
                        )
                    for slot_id, offset, abs_index, candidate_ref in real_rewind_refs:
                        trial_dir = family_dir / "trials" / failure_id / f"real_rewind_{int(offset):+d}_dec{int(abs_index):03d}"
                        record = run_fixed_milestone_recovery(
                            env_state=failure_state,
                            milestone=copy.deepcopy(candidate_ref),
                            args=args,
                            env=env,
                            model=recovery_model,
                            task_description=task_description,
                            task_id=int(task_id),
                            episode_idx=int(episode_idx),
                            max_chunks=int(args.recovery_horizon),
                            trial_dir=trial_dir,
                            use_fixed_milestone=True,
                        )
                        record.update(
                            {
                                "failure_id": str(failure_id),
                                "task_index": int(task_id),
                                "candidate_slot": int(slot_id),
                                "candidate_type": f"real_rewind_{int(offset):+d}",
                                "candidate_slot_name": f"real_rewind_{int(offset):+d}",
                                "candidate_index": int(abs_index),
                                "delta_index": int(offset),
                                "candidate_indices": [int(x[2]) for x in real_rewind_refs],
                                "obs_token_ids": np.asarray(failure_state["failure_obs_tokens"], dtype=np.int64).reshape(-1).tolist(),
                                "history_token_ids": [list(tokens) for tokens in failure_state["history_token_ids"]],
                                "candidate_token_ids": np.asarray(candidate_ref.get("fixed_subgoal_token_ids", np.empty((0,), dtype=np.int64)), dtype=np.int64).reshape(-1).tolist(),
                                "obs_path_or_key": str(failure_state["obs_path"]),
                                "history_path_or_key": str(failure_state["history_ref_path"]),
                                "candidate_milestone_path_or_key": str(candidate_ref.get("pred_subgoal_path", "") or ""),
                                "obs_feature_path_or_key": str(failure_state["feature_path"]),
                                "history_feature_path_or_key": str(failure_state["feature_path"]),
                                "candidate_feature_path_or_key": str(candidate_ref.get("pred_token_ids_path", "") or ""),
                                "candidate_source": "real_rewind_history",
                                "failure_type": str(failure_state["failure_meta"]["failure_type"]),
                                "failure_family": str(failure_state["failure_meta"]["failure_family"]),
                            }
                        )
                        family_records.append(record)
                        all_records.append(record)
                        with family_records_path.open("a", encoding="utf-8") as handle:
                            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                        with (out_root / "records.partial.jsonl").open("a", encoding="utf-8") as handle:
                            handle.write(json.dumps(record, ensure_ascii=False) + "\n")

                if bool(args.include_continue_chunk_baseline):
                    baseline_trial_dir = family_dir / "trials" / failure_id / "continue_chunk"
                    can_preserve_runtime = bool(args.skip_fixed_candidate_trials)
                    baseline_record = run_continue_chunk_baseline(
                        env_state=failure_state,
                        args=args,
                        env=env,
                        model=recovery_model,
                        task_description=task_description,
                        task_id=int(task_id),
                        episode_idx=int(episode_idx),
                        trial_dir=baseline_trial_dir,
                        restore_snapshot=(not can_preserve_runtime),
                        reset_model=(not can_preserve_runtime),
                    )
                    baseline_record.update(
                        {
                            "failure_id": str(failure_id),
                            "task_index": int(task_id),
                            "candidate_slot": -2,
                            "candidate_type": "continue_chunk",
                            "candidate_slot_name": "continue_chunk",
                            "candidate_index": -2,
                            "delta_index": 0,
                            "candidate_indices": [int(spec.candidate_index) for spec in candidate_specs],
                            "obs_token_ids": np.asarray(failure_state["failure_obs_tokens"], dtype=np.int64).reshape(-1).tolist(),
                            "history_token_ids": [list(tokens) for tokens in failure_state["history_token_ids"]],
                            "candidate_token_ids": [],
                            "obs_path_or_key": str(failure_state["obs_path"]),
                            "history_path_or_key": str(failure_state["history_ref_path"]),
                            "candidate_milestone_path_or_key": "",
                            "obs_feature_path_or_key": str(failure_state["feature_path"]),
                            "history_feature_path_or_key": str(failure_state["feature_path"]),
                            "candidate_feature_path_or_key": "",
                            "failure_type": str(failure_state["failure_meta"]["failure_type"]),
                            "failure_family": str(failure_state["failure_meta"]["failure_family"]),
                        }
                    )
                    all_baseline_records.append(baseline_record)
                    with family_baseline_records_path.open("a", encoding="utf-8") as handle:
                        handle.write(json.dumps(baseline_record, ensure_ascii=False) + "\n")
                    with (out_root / "baseline_records.partial.jsonl").open("a", encoding="utf-8") as handle:
                        handle.write(json.dumps(baseline_record, ensure_ascii=False) + "\n")

                if bool(args.include_nofix_redenoise_baseline):
                    baseline_trial_dir = family_dir / "trials" / failure_id / "nofix_redenoise"
                    baseline_record = run_fixed_milestone_recovery(
                        env_state=failure_state,
                        milestone=None,
                        args=args,
                        env=env,
                        model=recovery_model,
                        task_description=task_description,
                        task_id=int(task_id),
                        episode_idx=int(episode_idx),
                        max_chunks=int(args.recovery_horizon),
                        trial_dir=baseline_trial_dir,
                        use_fixed_milestone=False,
                    )
                    baseline_record.update(
                        {
                            "failure_id": str(failure_id),
                            "task_index": int(task_id),
                            "candidate_slot": -1,
                            "candidate_type": "nofix_redenoise",
                            "candidate_slot_name": "nofix_redenoise",
                            "candidate_index": -1,
                            "delta_index": 0,
                            "candidate_indices": [int(spec.candidate_index) for spec in candidate_specs],
                            "obs_token_ids": np.asarray(failure_state["failure_obs_tokens"], dtype=np.int64).reshape(-1).tolist(),
                            "history_token_ids": [list(tokens) for tokens in failure_state["history_token_ids"]],
                            "candidate_token_ids": [],
                            "obs_path_or_key": str(failure_state["obs_path"]),
                            "history_path_or_key": str(failure_state["history_ref_path"]),
                            "candidate_milestone_path_or_key": "",
                            "obs_feature_path_or_key": str(failure_state["feature_path"]),
                            "history_feature_path_or_key": str(failure_state["feature_path"]),
                            "candidate_feature_path_or_key": "",
                            "failure_type": str(failure_state["failure_meta"]["failure_type"]),
                            "failure_family": str(failure_state["failure_meta"]["failure_family"]),
                        }
                    )
                    all_baseline_records.append(baseline_record)
                    with family_baseline_records_path.open("a", encoding="utf-8") as handle:
                        handle.write(json.dumps(baseline_record, ensure_ascii=False) + "\n")
                    with (out_root / "baseline_records.partial.jsonl").open("a", encoding="utf-8") as handle:
                        handle.write(json.dumps(baseline_record, ensure_ascii=False) + "\n")

                failures_built += 1

            family_summary = {
                "failure_type": str(failure_type),
                "failure_family": family_tag,
                "num_failure_cases": int(failures_built),
                "num_records": int(len(family_records)),
                "num_baseline_records": int(sum(1 for record in all_baseline_records if str(record.get("failure_family", "")) == family_tag)),
                "candidate_offsets": candidate_offsets,
                "skipped_cases": skipped_cases,
            }
            (family_dir / "summary.json").write_text(json.dumps(family_summary, indent=2), encoding="utf-8")
            summary["families"][family_tag] = family_summary

        existing_cf.write_jsonl(out_root / "records.jsonl", all_records)
        if all_baseline_records:
            existing_cf.write_jsonl(out_root / "baseline_records.jsonl", all_baseline_records)
        (out_root / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        return all_records, summary
    finally:
        for model in task_models.values():
            del model
        for model in task_recovery_models.values():
            del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        for env in task_envs.values():
            try:
                env.close()
            except Exception:
                pass


def main() -> None:
    args = with_recovery_defaults(parse_args())
    _, summary = collect_counterfactual_trials(args)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
Clean recovery experiment on LIBERO object tasks using the original model_wrapper_emu backend.

Compare:
- no_recovery: keep executing the remaining pre-failure action chunk
- replan: after failure, replan during the configured recovery window
- fixation: after failure, keep the pre-failure subgoal fixed and replan action only during the configured recovery window
"""

from b2ff import paths
import argparse
import csv
import hashlib
import h5py
import json
import math
import logging
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFilter
import torch


os.environ.setdefault("NUMBA_DISABLE_JIT", "1")
os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
os.environ.setdefault("MUJOCO_GL", "egl")
if "CUDA_VISIBLE_DEVICES" in os.environ and "," not in os.environ["CUDA_VISIBLE_DEVICES"]:
    os.environ.setdefault("EGL_VISIBLE_DEVICES", "0")



import b2ff.libero.vla_runner as base
import b2ff.libero.segmentation as seg_prior


logger = logging.getLogger(__name__)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Clean fixation vs replan recovery experiment on LIBERO tasks using the original model_wrapper_emu backend."
    )
    parser.add_argument(
        "--task_suite_name",
        type=str,
        default="libero_object",
        choices=["libero_spatial", "libero_object", "libero_goal", "libero_10", "libero_90"],
    )
    parser.add_argument("--task_id", type=int, default=0)
    parser.add_argument("--episode_indices", type=str, default="", help="Comma-separated episode indices. Empty uses [0, num_episodes).")
    parser.add_argument("--num_episodes", type=int, default=10)
    parser.add_argument("--num_steps_wait", type=int, default=10)
    parser.add_argument("--resolution", type=int, default=256)
    parser.add_argument("--panel_size", type=int, default=256)
    parser.add_argument(
        "--max_env_steps",
        type=int,
        default=0,
        help="Episode horizon. If <= 0, use the LIBERO suite default (e.g. libero_10 -> 520).",
    )
    parser.add_argument("--disable_gripper", action="store_true")
    parser.add_argument(
        "--modes",
        type=str,
        default="replan,fixation",
        help="Comma-separated: no_recovery,replan,fixation,clean",
    )
    parser.add_argument(
        "--clean_only",
        action="store_true",
        help="Run only the clean baseline without failure injection.",
    )
    parser.add_argument(
        "--include_clean_baseline",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Also run the same episodes without any failure injection.",
    )

    parser.add_argument(
        "--failure_type",
        type=str,
        default="object_xy_shift",
        choices=["object_xy_shift", "gripper_xy_offset", "object_laydown"],
    )
    parser.add_argument(
        "--failure_trigger",
        type=str,
        default="t_fail",
        choices=["t_fail", "pre_grasp"],
        help="Failure trigger mode. 't_fail' uses the sampled env step; 'pre_grasp' waits until the EEF is near the target object before grasp.",
    )
    parser.add_argument("--severity_levels", type=str, default="small,medium", help="Comma-separated severities: small,medium")
    parser.add_argument("--failure_t_fail_min", type=int, default=40)
    parser.add_argument("--failure_t_fail_max", type=int, default=50)
    parser.add_argument(
        "--pregrasp_eef_object_tol_cm",
        type=float,
        default=4.5,
        help="XY-distance threshold between the EEF and target object for the pre-grasp failure trigger.",
    )
    parser.add_argument(
        "--pregrasp_object_lift_tol_cm",
        type=float,
        default=1.5,
        help="Maximum allowed target-object lift above its initial height for the pre-grasp trigger, to avoid firing after grasp.",
    )
    parser.add_argument(
        "--recovery_horizon",
        type=int,
        default=5,
        help="Recovery window length. Interpreted in env steps for --recovery_granularity env_step, or decisions for --recovery_granularity decision.",
    )
    parser.add_argument(
        "--recovery_granularity",
        type=str,
        default="env_step",
        choices=["env_step", "decision"],
        help="Recovery update cadence. 'env_step' re-plans every env step; 'decision' re-plans once per action chunk.",
    )
    parser.add_argument("--small_shift_min_cm", type=float, default=1.0)
    parser.add_argument("--small_shift_max_cm", type=float, default=2.0)
    parser.add_argument("--medium_shift_min_cm", type=float, default=3.0)
    parser.add_argument("--medium_shift_max_cm", type=float, default=4.0)
    parser.add_argument("--small_gripper_shift_min_cm", type=float, default=4.0)
    parser.add_argument("--small_gripper_shift_max_cm", type=float, default=6.0)
    parser.add_argument("--medium_gripper_shift_min_cm", type=float, default=6.0)
    parser.add_argument("--medium_gripper_shift_max_cm", type=float, default=8.0)
    parser.add_argument("--gripper_shift_gain", type=float, default=40.0)
    parser.add_argument("--gripper_shift_max_steps", type=int, default=12)
    parser.add_argument("--gripper_shift_target_tol_cm", type=float, default=0.2)
    parser.add_argument("--small_laydown_min_deg", type=float, default=70.0)
    parser.add_argument("--small_laydown_max_deg", type=float, default=85.0)
    parser.add_argument("--medium_laydown_min_deg", type=float, default=85.0)
    parser.add_argument("--medium_laydown_max_deg", type=float, default=100.0)
    parser.add_argument("--laydown_axis", type=str, default="auto", choices=["auto", "x", "y"])
    parser.add_argument("--laydown_yaw_min_deg", type=float, default=0.0)
    parser.add_argument("--laydown_yaw_max_deg", type=float, default=0.0)
    parser.add_argument("--laydown_lift_cm", type=float, default=0.8)
    parser.add_argument("--failure_yaw_jitter_deg", type=float, default=0.0)
    parser.add_argument(
        "--failure_object_clearance_cm",
        type=float,
        default=0.0,
        help="If > 0, rotate object_xy_shift directions as needed so the shifted object stays at least this far from other movable objects in XY (body-center distance).",
    )
    parser.add_argument(
        "--failure_object_clearance_angle_trials",
        type=int,
        default=36,
        help="Number of candidate angles to test when enforcing --failure_object_clearance_cm for object_xy_shift.",
    )
    parser.add_argument(
        "--failure_object_clearance_max_angle_deg",
        type=float,
        default=30.0,
        help="Maximum angular deviation from the originally sampled shift direction when enforcing --failure_object_clearance_cm.",
    )
    parser.add_argument("--failure_seed", type=int, default=0)

    parser.add_argument(
        "--emu_hub",
        type=str,
        default=paths.EMU_HUB,
    )
    parser.add_argument("--vq_hub", type=str, default=paths.VQ_HUB)
    parser.add_argument("--vision_hub", type=str, default=paths.VISION_HUB)
    parser.add_argument("--fast_path", type=str, default=paths.FAST_PATH)
    parser.add_argument("--device", type=str, default="cuda", choices=["cuda"])
    parser.add_argument("--wrapper_module", type=str, default="model_wrapper_emu")
    parser.add_argument(
        "--fixation_wrapper_module",
        type=str,
        default="",
        help="Optional wrapper module to use only for fixation specs. Defaults to --wrapper_module.",
    )
    parser.add_argument("--model_variant", type=str, default="2stage", choices=["1stage", "2stage"])
    parser.add_argument(
        "--subgoal_extract_mode",
        type=str,
        default="boundary_repair",
        choices=["boundary_repair", "legacy_positional", "legacy_onestage_layout"],
    )
    parser.add_argument("--denoise_steps", type=int, default=72)
    parser.add_argument("--action_chunk", type=int, default=10)
    parser.add_argument(
        "--replan_action_chunk",
        type=int,
        default=0,
        help="If > 0, use this shorter action chunk only for replan recovery decisions while keeping --action_chunk elsewhere.",
    )
    parser.add_argument("--image_steps", type=int, default=32)
    parser.add_argument("--action_steps", type=int, default=12)
    parser.add_argument("--use_libero10_norm", action="store_true")
    parser.add_argument("--trace_unmask", action="store_true")
    parser.add_argument("--trace_unmask_no_gif", action="store_true")
    parser.add_argument(
        "--replan_keep_target_obs",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="During replan recovery, keep the failed target object's current observation tokens fixed and regenerate only the surrounding scene.",
    )
    parser.add_argument(
        "--replan_keep_target_obs_dilation_px",
        type=int,
        default=9,
        help="Odd-pixel max-filter size used to slightly expand the kept target-object region before resizing to token space.",
    )
    parser.add_argument(
        "--replan_keep_target_obs_token_threshold",
        type=float,
        default=0.05,
        help="Threshold after resizing the target-object keep mask to token space.",
    )
    parser.add_argument(
        "--replan_keep_target_obs_core_only",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Keep only the target object's core tokens fixed, leaving the upper interaction region editable for gripper approach.",
    )
    parser.add_argument(
        "--replan_keep_target_obs_core_erosion_px",
        type=int,
        default=5,
        help="Odd-pixel min-filter size used to shrink the target keep mask before tokenization when core-only mode is enabled.",
    )
    parser.add_argument(
        "--replan_keep_target_obs_clear_top_frac",
        type=float,
        default=0.35,
        help="Fraction of the target object's bbox height to clear from the top in core-only mode.",
    )
    parser.add_argument(
        "--subgoal_gripper_blur",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Blur the top-center gripper region in generated 2-stage subgoal images before action generation.",
    )
    parser.add_argument("--subgoal_gripper_blur_radius", type=float, default=4.0)
    parser.add_argument("--subgoal_gripper_blur_top_frac", type=float, default=0.22)
    parser.add_argument("--subgoal_gripper_blur_center_frac", type=float, default=0.16)
    parser.add_argument("--subgoal_gripper_blur_y_center_frac", type=float, default=0.28)
    parser.add_argument(
        "--subgoal_gripper_uncertainty_blend",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Blend current observation gripper appearance into the generated subgoal gripper region to make the pose more ambiguous before action generation.",
    )
    parser.add_argument("--subgoal_gripper_uncertainty_alpha", type=float, default=0.45)
    parser.add_argument("--subgoal_gripper_uncertainty_edge_blur", type=float, default=3.0)
    parser.add_argument(
        "--progressive_non_edit_remask",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="During image denoising, progressively remask some previously fixed target-object tokens in later steps.",
    )
    parser.add_argument("--progressive_non_edit_start_ratio", type=float, default=0.35)
    parser.add_argument("--progressive_non_edit_end_ratio", type=float, default=0.80)
    parser.add_argument("--progressive_non_edit_max_ratio", type=float, default=1.0)
    parser.add_argument(
        "--progressive_non_edit_structured_release",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Release the kept target object's upper interaction band first during late remasking instead of choosing a pseudo-random subset.",
    )
    parser.add_argument("--progressive_non_edit_release_top_frac", type=float, default=0.45)
    parser.add_argument(
        "--replan_draw_target_bbox_on_obs",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Draw a bbox around the failed target object on the replan input observation image instead of using any token masking.",
    )
    parser.add_argument("--replan_draw_target_bbox_color", type=str, default="255,64,64")
    parser.add_argument("--replan_draw_target_bbox_width", type=int, default=4)
    parser.add_argument("--replan_draw_target_bbox_padding_px", type=int, default=6)
    parser.add_argument(
        "--replan_clean_subgoal_dir",
        type=str,
        default="",
        help="Optional clean baseline output dir. If set, replan recovery reuses clean-run future subgoals at scheduled env steps instead of generating new ones.",
    )
    parser.add_argument(
        "--replan_clean_subgoal_env_steps",
        type=str,
        default="",
        help="Comma-separated clean env steps to reuse during recovery decisions, e.g. 80,90,100,110,120.",
    )
    parser.add_argument(
        "--replan_clean_subgoal_token_mode",
        type=str,
        default="combined",
        choices=["combined", "main", "wrist"],
        help="Which clean-run visual tokens to reuse during guided replan: combined main+wrist, main only, or wrist only.",
    )
    parser.add_argument(
        "--replan_use_oracle_laydown_subgoal",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="For object_laydown failures, replace replan-generated subgoals with a toy oracle-like fixed subgoal that shows the gripper lowered near the fallen target object.",
    )
    parser.add_argument("--oracle_laydown_gripper_src_width_frac", type=float, default=0.24)
    parser.add_argument("--oracle_laydown_gripper_src_height_frac", type=float, default=0.18)
    parser.add_argument("--oracle_laydown_gripper_src_y_center_frac", type=float, default=0.18)
    parser.add_argument("--oracle_laydown_gripper_dst_scale", type=float, default=1.0)
    parser.add_argument("--oracle_laydown_gripper_dst_above_frac", type=float, default=0.35)
    parser.add_argument("--oracle_laydown_gripper_edge_blur_px", type=float, default=5.0)
    parser.add_argument(
        "--oracle_laydown_use_sim_state",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Build the laydown oracle subgoal by temporarily moving the simulated gripper toward the fallen object and rendering that state.",
    )
    parser.add_argument("--oracle_laydown_sim_move_gain", type=float, default=30.0)
    parser.add_argument("--oracle_laydown_sim_max_steps", type=int, default=18)
    parser.add_argument("--oracle_laydown_sim_target_tol_cm", type=float, default=0.5)
    parser.add_argument("--oracle_laydown_sim_hover_z_cm", type=float, default=4.0)
    parser.add_argument("--oracle_laydown_sim_final_hover_z_cm", type=float, default=0.8)
    parser.add_argument("--oracle_laydown_sim_xy_align_tol_cm", type=float, default=1.0)
    parser.add_argument("--oracle_laydown_sim_probe_extra_drop_cm", type=float, default=2.0)
    parser.add_argument("--oracle_laydown_sim_probe_count", type=int, default=5)
    parser.add_argument("--oracle_laydown_sim_settle_policy_steps", type=int, default=12)
    parser.add_argument(
        "--instruction_override",
        type=str,
        default="",
        help="If set, use this text instead of the benchmark task instruction for all policy calls in this run.",
    )
    parser.add_argument(
        "--save_replay_hdf5",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Save per-episode replay HDF5 files with actions, ee_pos, gripper_states, and success for detector analysis.",
    )
    parser.add_argument(
        "--replay_hdf5_subdir",
        type=str,
        default="replay_hdf5",
        help="Per-spec output subdirectory used when --save_replay_hdf5 is enabled.",
    )
    parser.add_argument("--output_dir", type=str, default="")
    return parser


def parse_args(argv: Optional[Sequence[str]] = None):
    return build_arg_parser().parse_args(argv)


def parse_str_list(text: str) -> List[str]:
    return [x.strip() for x in text.split(",") if x.strip()]


def build_output_root(args) -> Path:
    if args.output_dir:
        return Path(args.output_dir).expanduser().resolve()
    stamp = time.strftime("%Y%m%d_%H%M%S")
    suite_name = str(getattr(args, "task_suite_name", "libero_object") or "libero_object").strip()
    return Path(__file__).resolve().parents[2] / "outputs" / f"{suite_name}_fixation_recovery_toy_{stamp}"


def get_episode_indices(args, total: int) -> List[int]:
    explicit = base.parse_int_list(args.episode_indices)
    if explicit is not None:
        return explicit
    return list(range(min(int(args.num_episodes), int(total))))


def resolve_max_env_steps(task_suite_name: str, requested: int) -> int:
    if int(requested) > 0:
        return int(requested)
    suite_name = str(task_suite_name or "").strip()
    if suite_name == "libero_spatial":
        return 220
    if suite_name == "libero_object":
        return 280
    if suite_name == "libero_goal":
        return 300
    if suite_name == "libero_10":
        return 520
    if suite_name == "libero_90":
        return 400
    return 300


def init_episode_replay_buffers() -> Dict[str, object]:
    return {
        "action_dim": int(len(base.get_libero_dummy_action())),
        "actions": [],
        "ee_pos": [],
        "gripper_states": [],
    }


def extract_gripper_state(obs) -> np.ndarray:
    if not isinstance(obs, dict):
        raise RuntimeError("Expected observation dict when saving replay HDF5 gripper states.")
    for key in ("robot0_gripper_qpos", "gripper_qpos", "gripper_states", "gripper"):
        if key not in obs:
            continue
        arr = np.asarray(obs[key], dtype=np.float32).reshape(-1)
        if arr.size >= 2:
            return arr[:2].copy()
        if arr.size == 1:
            return np.repeat(arr[:1], 2).astype(np.float32)
    raise RuntimeError(
        "Failed to read gripper qpos/state from observation; expected one of "
        "robot0_gripper_qpos, gripper_qpos, gripper_states, gripper."
    )


def append_episode_replay_step(
    buffers: Optional[Dict[str, object]],
    env,
    obs,
    action,
) -> None:
    if buffers is None:
        return
    buffers["actions"].append(np.asarray(action, dtype=np.float32).reshape(-1).tolist())
    buffers["ee_pos"].append(get_robot_eef_xyz(env, obs=obs).astype(np.float32).reshape(-1)[:3].tolist())
    buffers["gripper_states"].append(extract_gripper_state(obs).astype(np.float32).reshape(-1)[:2].tolist())


def write_episode_replay_hdf5(
    out_path: Path,
    buffers: Optional[Dict[str, object]],
    *,
    task_suite_name: str,
    task_id: int,
    episode_idx: int,
    mode: str,
    severity: str,
    failure_type: str,
    failure_t_fail: int,
    success: bool,
) -> None:
    if buffers is None:
        return

    action_dim = int(buffers.get("action_dim", len(base.get_libero_dummy_action())) or len(base.get_libero_dummy_action()))
    actions = np.asarray(buffers.get("actions", []), dtype=np.float32)
    ee_pos = np.asarray(buffers.get("ee_pos", []), dtype=np.float32)
    gripper_states = np.asarray(buffers.get("gripper_states", []), dtype=np.float32)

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

    if not (actions.shape[0] == ee_pos.shape[0] == gripper_states.shape[0]):
        raise RuntimeError(
            "Replay HDF5 buffers have mismatched lengths: "
            f"actions={actions.shape[0]} ee_pos={ee_pos.shape[0]} gripper_states={gripper_states.shape[0]}"
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(out_path, "w") as f:
        f.attrs["task_suite_name"] = str(task_suite_name)
        grp = f.create_group("data")
        demo = grp.create_group("demo_0")
        demo.create_dataset("actions", data=actions)
        obs_grp = demo.create_group("obs")
        obs_grp.create_dataset("ee_pos", data=ee_pos)
        obs_grp.create_dataset("gripper_states", data=gripper_states)
        demo.attrs["success"] = bool(success)
        demo.attrs["task_id"] = int(task_id)
        demo.attrs["episode_idx"] = int(episode_idx)
        demo.attrs["mode"] = str(mode)
        demo.attrs["severity"] = str(severity)
        demo.attrs["failure_type"] = str(failure_type)
        demo.attrs["failure_t_fail"] = int(failure_t_fail)
        demo.attrs["num_samples"] = int(actions.shape[0])


def parse_optional_int_list(text: str) -> List[int]:
    if not str(text or "").strip():
        return []
    return [int(x.strip()) for x in str(text).split(",") if x.strip()]


def validate_modes(args, modes: Sequence[str]) -> None:
    allowed = {"no_recovery", "replan", "fixation", "clean"}
    unknown = [mode for mode in modes if mode not in allowed]
    if unknown:
        raise ValueError(f"Unsupported modes: {unknown}")


def save_failure_before_after_panel(before_rgb: np.ndarray, after_rgb: np.ndarray, out_path: Path, tile_size: int) -> None:
    before = np.asarray(before_rgb, dtype=np.uint8)
    after = np.asarray(after_rgb, dtype=np.uint8)
    diff = np.abs(after.astype(np.int16) - before.astype(np.int16)).astype(np.float32)
    diff = np.asarray(np.clip(diff * 3.0, 0, 255), dtype=np.uint8)
    base.save_labeled_panel(
        [("before fail", before), ("after fail", after), ("abs diff x3", diff)],
        out_path,
        tile_size=tile_size,
    )


def best_visual_asset(result: Dict[str, object]) -> str:
    for key in ["unmask_progress_on_input_path", "unmask_progress_on_subgoal_path", "pred_subgoal_path"]:
        value = str(result.get(key, "") or "")
        if value:
            return value
    return ""


def save_transition_panel(
    observation_before: Dict[str, np.ndarray],
    result: Dict[str, object],
    observation_after: Dict[str, np.ndarray],
    out_path: Path,
    tile_size: int,
    phase: str,
    fixed_ref: Optional[Dict[str, object]] = None,
) -> None:
    if fixed_ref is not None:
        middle_label = "fixed subgoal"
        middle_source = str(fixed_ref.get("visual_asset_path", "") or fixed_ref.get("pred_subgoal_path", ""))
        wrist_middle_source = str(fixed_ref.get("pred_wrist_subgoal_path", "") or "")
    elif phase == "recovery":
        middle_label = "replanned subgoal"
        middle_source = best_visual_asset(result)
        wrist_middle_source = str(result.get("pred_wrist_subgoal_path", "") or "")
    else:
        middle_label = "subgoal"
        middle_source = best_visual_asset(result)
        wrist_middle_source = str(result.get("pred_wrist_subgoal_path", "") or "")
    items: List[Tuple[str, object]] = [
        ("obs@t", observation_before["full_image"]),
    ]
    wrist_before = observation_before.get("wrist_image")
    if wrist_before is not None:
        items.append(("wrist@t", wrist_before))
    items.append((middle_label, middle_source))
    if wrist_middle_source:
        items.append((f"{middle_label} wrist", wrist_middle_source))
    items.append(("obs@t+1", observation_after["full_image"]))
    wrist_after = observation_after.get("wrist_image")
    if wrist_after is not None:
        items.append(("wrist@t+1", wrist_after))
    base.save_labeled_panel(items, out_path, tile_size=tile_size)


def get_wrapped_env(env):
    return base.get_wrapped_sim_env(env)


def extract_goal_object_names(env) -> List[str]:
    wrapped = get_wrapped_env(env)
    parsed_problem = getattr(wrapped, "parsed_problem", {})
    obj_of_interest = set(getattr(wrapped, "obj_of_interest", []) or [])
    movable_names = set(getattr(wrapped, "objects_dict", {}).keys())
    goal_objects: List[str] = []
    for state in parsed_problem.get("goal_state", []):
        for token in state[1:]:
            if token in obj_of_interest and token in movable_names and token not in goal_objects:
                goal_objects.append(token)
    return goal_objects


def pick_failure_object_name(env) -> str:
    wrapped = get_wrapped_env(env)
    goal_objects = extract_goal_object_names(env)
    if goal_objects:
        return str(goal_objects[0])
    for name in getattr(wrapped, "obj_of_interest", []) or []:
        if name in getattr(wrapped, "objects_dict", {}):
            return str(name)
    movable = sorted(getattr(wrapped, "objects_dict", {}).keys())
    if not movable:
        raise RuntimeError("Failed to find a movable object for failure injection.")
    return str(movable[0])


def get_object_joint_and_pose(env, object_name: str) -> Tuple[str, np.ndarray]:
    wrapped = get_wrapped_env(env)
    obj = wrapped.get_object(object_name)
    if not getattr(obj, "joints", None):
        raise RuntimeError(f"Object {object_name} has no joints.")
    joint_name = obj.joints[-1]
    qpos = np.asarray(wrapped.sim.data.get_joint_qpos(joint_name), dtype=np.float64).copy()
    return joint_name, qpos


def get_object_body_xy(env, object_name: str) -> np.ndarray:
    wrapped = get_wrapped_env(env)
    body_id = wrapped.obj_body_id[object_name]
    return np.asarray(wrapped.sim.data.body_xpos[body_id][:2], dtype=np.float64).copy()


def get_object_body_xyz(env, object_name: str) -> np.ndarray:
    wrapped = get_wrapped_env(env)
    body_id = wrapped.obj_body_id[object_name]
    return np.asarray(wrapped.sim.data.body_xpos[body_id][:3], dtype=np.float64).copy()


def list_movable_object_names(env) -> List[str]:
    wrapped = get_wrapped_env(env)
    names = []
    for name in sorted((getattr(wrapped, "objects_dict", {}) or {}).keys()):
        if name in getattr(wrapped, "obj_body_id", {}):
            names.append(str(name))
    return names


def get_min_other_object_xy_clearance(
    env,
    object_name: str,
    target_xy: np.ndarray,
) -> float:
    target_xy = np.asarray(target_xy, dtype=np.float64).reshape(-1)[:2]
    clearances: List[float] = []
    for other_name in list_movable_object_names(env):
        if str(other_name) == str(object_name):
            continue
        other_xy = get_object_body_xy(env, str(other_name))
        clearances.append(float(np.linalg.norm(target_xy - other_xy)))
    if not clearances:
        return float("inf")
    return float(min(clearances))


def resolve_object_xy_shift_with_clearance(
    env,
    object_name: str,
    dx_m: float,
    dy_m: float,
    min_clearance_m: float,
    angle_trials: int,
    max_angle_deg: float,
) -> Dict[str, float]:
    mag_m = float(np.linalg.norm([dx_m, dy_m]))
    if mag_m <= 1e-9 or float(min_clearance_m) <= 0.0:
        target_xy = get_object_body_xy(env, object_name) + np.asarray([dx_m, dy_m], dtype=np.float64)
        return {
            "dx_m": float(dx_m),
            "dy_m": float(dy_m),
            "nearest_other_xy_m": float(get_min_other_object_xy_clearance(env, object_name, target_xy)),
            "clearance_satisfied": True,
            "candidate_rank": 0.0,
        }

    origin_xy = get_object_body_xy(env, object_name)
    base_angle = float(math.atan2(float(dy_m), float(dx_m)))
    trials = max(1, int(angle_trials))
    max_angle_rad = max(0.0, math.radians(float(max_angle_deg)))

    # Prefer the original direction first, then nearby rotations within a local cone.
    if trials == 1 or max_angle_rad <= 1e-9:
        offsets = [0.0]
    else:
        offsets = [0.0]
        max_idx = trials - 1
        for k in range(1, trials):
            frac = float((k + 1) // 2) / float(max_idx)
            signed = frac * max_angle_rad
            offsets.append(signed if (k % 2 == 1) else -signed)

    best: Optional[Dict[str, float]] = None
    for rank, offset in enumerate(offsets):
        angle = base_angle + float(offset)
        cand_dx = float(mag_m * math.cos(angle))
        cand_dy = float(mag_m * math.sin(angle))
        target_xy = origin_xy + np.asarray([cand_dx, cand_dy], dtype=np.float64)
        nearest_other = float(get_min_other_object_xy_clearance(env, object_name, target_xy))
        candidate = {
            "dx_m": cand_dx,
            "dy_m": cand_dy,
            "nearest_other_xy_m": nearest_other,
            "clearance_satisfied": bool(nearest_other >= float(min_clearance_m)),
            "candidate_rank": float(rank),
        }
        if candidate["clearance_satisfied"]:
            return candidate
        if best is None:
            best = candidate
            continue
        if candidate["nearest_other_xy_m"] > best["nearest_other_xy_m"] + 1e-9:
            best = candidate
            continue
        if abs(candidate["nearest_other_xy_m"] - best["nearest_other_xy_m"]) <= 1e-9 and candidate["candidate_rank"] < best["candidate_rank"]:
            best = candidate

    assert best is not None
    return best


def quat_mul_wxyz(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    w1, x1, y1, z1 = [float(x) for x in q1]
    w2, x2, y2, z2 = [float(x) for x in q2]
    return np.asarray(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        dtype=np.float64,
    )


def quat_normalize_wxyz(q: np.ndarray) -> np.ndarray:
    arr = np.asarray(q, dtype=np.float64).reshape(-1)
    if arr.size != 4:
        raise ValueError(f"Expected quaternion length 4, got {arr.size}")
    n = float(np.linalg.norm(arr))
    if n <= 1e-12:
        return np.asarray([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    return arr / n


def yaw_quat_wxyz(yaw_deg: float) -> np.ndarray:
    rad = math.radians(float(yaw_deg))
    half = 0.5 * rad
    return np.asarray([math.cos(half), 0.0, 0.0, math.sin(half)], dtype=np.float64)


def axis_angle_quat_wxyz(axis_xyz: Tuple[float, float, float], angle_deg: float) -> np.ndarray:
    axis = np.asarray(axis_xyz, dtype=np.float64).reshape(-1)
    axis_n = float(np.linalg.norm(axis))
    if axis_n <= 1e-12:
        raise ValueError("axis norm must be > 0")
    axis = axis / axis_n
    half = 0.5 * math.radians(float(angle_deg))
    s = math.sin(half)
    return np.asarray([math.cos(half), axis[0] * s, axis[1] * s, axis[2] * s], dtype=np.float64)


def get_robot_eef_xyz(env, obs=None) -> np.ndarray:
    if isinstance(obs, dict) and "robot0_eef_pos" in obs:
        eef = np.asarray(obs["robot0_eef_pos"], dtype=np.float64).reshape(-1)
        if eef.size >= 3:
            return eef[:3].copy()

    wrapped = get_wrapped_env(env)
    sim = wrapped.sim
    if hasattr(wrapped, "robots") and getattr(wrapped, "robots", None):
        robot = wrapped.robots[0]
        eef_site_id = getattr(robot, "eef_site_id", None)
        if eef_site_id is not None:
            try:
                if isinstance(eef_site_id, (list, tuple, np.ndarray)):
                    sid = int(np.asarray(eef_site_id).reshape(-1)[0])
                else:
                    sid = int(eef_site_id)
                if sid >= 0:
                    return np.asarray(sim.data.site_xpos[sid][:3], dtype=np.float64).copy()
            except Exception:
                pass

        prefix = str(getattr(getattr(robot, "robot_model", None), "naming_prefix", "robot0_"))
        for site_name in [f"{prefix}grip_site", f"{prefix}eef_site", "grip_site"]:
            try:
                sid = int(sim.model.site_name2id(site_name))
                if sid >= 0:
                    return np.asarray(sim.data.site_xpos[sid][:3], dtype=np.float64).copy()
            except Exception:
                continue
    raise RuntimeError("Failed to read robot EEF XY position for gripper_xy_offset failure injection.")


def get_robot_eef_xy(env, obs=None) -> np.ndarray:
    return get_robot_eef_xyz(env, obs=obs)[:2].copy()


def apply_object_xy_shift(
    env,
    object_name: str,
    dx_m: float,
    dy_m: float,
    yaw_deg: float,
    min_clearance_m: float = 0.0,
    angle_trials: int = 36,
    max_angle_deg: float = 30.0,
) -> Dict[str, object]:
    wrapped = get_wrapped_env(env)
    joint_name, qpos_before = get_object_joint_and_pose(env, object_name)
    body_xy_before = get_object_body_xy(env, object_name)
    chosen_shift = resolve_object_xy_shift_with_clearance(
        env=env,
        object_name=object_name,
        dx_m=float(dx_m),
        dy_m=float(dy_m),
        min_clearance_m=float(min_clearance_m),
        angle_trials=int(angle_trials),
        max_angle_deg=float(max_angle_deg),
    )
    dx_m = float(chosen_shift["dx_m"])
    dy_m = float(chosen_shift["dy_m"])

    qpos_after = qpos_before.copy()
    qpos_after[0] += float(dx_m)
    qpos_after[1] += float(dy_m)
    if qpos_after.shape[0] >= 7 and abs(float(yaw_deg)) > 1e-6:
        q_before = quat_normalize_wxyz(qpos_after[3:7])
        qpos_after[3:7] = quat_normalize_wxyz(quat_mul_wxyz(yaw_quat_wxyz(float(yaw_deg)), q_before))

    wrapped.sim.data.set_joint_qpos(joint_name, qpos_after)
    wrapped.sim.forward()
    obs_after = base.render_current_observation(env)
    body_xy_after = get_object_body_xy(env, object_name)
    return {
        "joint_name": joint_name,
        "qpos_before": qpos_before.tolist(),
        "qpos_after": qpos_after.tolist(),
        "body_xy_before": body_xy_before.tolist(),
        "body_xy_after": body_xy_after.tolist(),
        "applied_dx_m": float(dx_m),
        "applied_dy_m": float(dy_m),
        "nearest_other_xy_m": float(chosen_shift["nearest_other_xy_m"]),
        "clearance_satisfied": bool(chosen_shift["clearance_satisfied"]),
        "obs_after": obs_after,
    }


def apply_gripper_xy_offset(
    env,
    obs_before,
    dx_m: float,
    dy_m: float,
    gain: float,
    max_steps: int,
    target_tol_m: float,
    step_callback=None,
) -> Dict[str, object]:
    eef_xy_before = get_robot_eef_xy(env, obs=obs_before)
    target_xy = eef_xy_before + np.asarray([float(dx_m), float(dy_m)], dtype=np.float64)
    obs_after = obs_before
    done_after = False
    actions_applied: List[List[float]] = []
    steps = 0
    for _ in range(max(1, int(max_steps))):
        eef_xy_now = get_robot_eef_xy(env, obs=obs_after)
        err = target_xy - eef_xy_now
        if float(np.linalg.norm(err)) <= float(max(target_tol_m, 0.0)):
            break
        action = np.asarray(base.get_libero_dummy_action(), dtype=np.float32)
        if action.size < 2:
            raise RuntimeError(f"Unexpected action dim: {action.size}")
        cmd_xy = np.clip(np.asarray(err * float(gain), dtype=np.float32), -1.0, 1.0)
        action[0] = float(cmd_xy[0])
        action[1] = float(cmd_xy[1])
        obs_after, _, done_after, _ = env.step(action.tolist())
        if step_callback is not None:
            step_callback(action, obs_after)
        actions_applied.append(np.asarray(action, dtype=np.float32).tolist())
        steps += 1
        if bool(done_after):
            break

    eef_xy_after = get_robot_eef_xy(env, obs=obs_after)
    return {
        "obs_after": obs_after,
        "eef_xy_before": eef_xy_before.tolist(),
        "eef_xy_after": eef_xy_after.tolist(),
        "actual_dx_m": float(eef_xy_after[0] - eef_xy_before[0]),
        "actual_dy_m": float(eef_xy_after[1] - eef_xy_before[1]),
        "actual_xy_delta_m": float(np.linalg.norm(eef_xy_after - eef_xy_before)),
        "extra_env_steps": int(steps),
        "done_after": bool(done_after),
        "actions_applied": actions_applied,
    }


def snapshot_env_runtime_state(env) -> Dict[str, object]:
    wrapped = get_wrapped_env(env)
    sim = wrapped.sim
    return {
        "sim_state_flat": np.asarray(sim.get_state().flatten(), dtype=np.float64).copy(),
        "cur_time": getattr(wrapped, "cur_time", None),
        "timestep": getattr(wrapped, "timestep", None),
        "done": bool(getattr(wrapped, "done", False)),
        "obs_cache": dict(getattr(wrapped, "_obs_cache", {}) or {}),
    }


def reset_robot_controller_runtime_state(env) -> None:
    wrapped = get_wrapped_env(env)
    robots = getattr(wrapped, "robots", None) or []
    for robot in robots:
        try:
            robot.composite_controller.update_state()
            robot.composite_controller.reset()
        except Exception:
            continue


def restore_env_runtime_state(env, snapshot: Dict[str, object]) -> None:
    wrapped = get_wrapped_env(env)
    sim = wrapped.sim
    sim.set_state_from_flattened(np.asarray(snapshot["sim_state_flat"], dtype=np.float64))
    sim.forward()
    if snapshot.get("cur_time", None) is not None:
        wrapped.cur_time = snapshot["cur_time"]
    if snapshot.get("timestep", None) is not None:
        wrapped.timestep = snapshot["timestep"]
    wrapped.done = bool(snapshot.get("done", False))
    wrapped._obs_cache = dict(snapshot.get("obs_cache", {}) or {})
    reset_robot_controller_runtime_state(env)
    if hasattr(wrapped, "_post_process"):
        wrapped._post_process()
    if hasattr(wrapped, "_update_observables"):
        wrapped._update_observables(force=True)


def get_primary_robot_arm_controller(env):
    wrapped = get_wrapped_env(env)
    robots = getattr(wrapped, "robots", None) or []
    if not robots:
        raise RuntimeError("Failed to access robot for oracle laydown subgoal rendering.")
    robot = robots[0]
    arms = [str(x) for x in (getattr(robot, "arms", []) or []) if str(x) in robot.part_controllers]
    if not arms:
        for part_name, controller in robot.part_controllers.items():
            low_name = str(part_name).lower().strip()
            if "gripper" in low_name:
                continue
            if hasattr(controller, "goal_pos") and hasattr(controller, "reset_goal"):
                arms.append(str(part_name))
    if not arms:
        raise RuntimeError("Robot exposes no controllable arm-like controller for oracle laydown subgoal rendering.")
    arm_name = str(arms[0])
    controller = robot.part_controllers[arm_name]
    return wrapped, robot, arm_name, controller


def set_primary_arm_controller_world_goal(env, target_world_xyz: np.ndarray) -> None:
    _, robot, arm_name, controller = get_primary_robot_arm_controller(env)
    robot.composite_controller.update_state()
    controller.reset_goal(goal_update_mode="achieved")
    target_world_xyz = np.asarray(target_world_xyz, dtype=np.float64).reshape(-1)[:3]
    if getattr(controller, "input_ref_frame", "world") == "base":
        goal_pos = np.asarray(controller.world_to_origin_frame(target_world_xyz), dtype=np.float64)
    else:
        goal_pos = target_world_xyz.copy()
    controller.goal_pos = goal_pos
    if controller.interpolator_pos is not None:
        controller.interpolator_pos.set_goal(controller.goal_pos)


def settle_primary_robot_to_current_goal(env, policy_steps: int) -> None:
    wrapped, robot, _, _ = get_primary_robot_arm_controller(env)
    for part_name, controller in robot.part_controllers.items():
        if "gripper" in str(part_name):
            try:
                controller.set_goal(np.zeros(controller.control_dim, dtype=np.float32))
            except Exception:
                continue
    zero_action = np.zeros(int(robot.action_dim), dtype=np.float32)
    sim_steps_per_policy = max(1, int(round(float(wrapped.control_timestep) / float(wrapped.model_timestep))))
    for _ in range(max(1, int(policy_steps))):
        for _ in range(sim_steps_per_policy):
            if wrapped.lite_physics:
                wrapped.sim.step1()
            else:
                wrapped.sim.forward()
            robot.control(zero_action, policy_step=False)
            if wrapped.lite_physics:
                wrapped.sim.step2()
            else:
                wrapped.sim.step()
            if hasattr(wrapped, "_update_observables"):
                wrapped._update_observables()


def render_oracle_laydown_subgoal_observation_from_sim(
    args,
    env,
    obs_before,
    object_name: str,
) -> Dict[str, np.ndarray]:
    snapshot = snapshot_env_runtime_state(env)
    try:
        object_xyz = np.asarray(get_object_body_xyz(env, object_name), dtype=np.float64).copy()
        approach_target_xyz = object_xyz.copy()
        approach_target_xyz[2] += float(args.oracle_laydown_sim_hover_z_cm) / 100.0
        set_primary_arm_controller_world_goal(env, approach_target_xyz)
        settle_primary_robot_to_current_goal(env, policy_steps=int(args.oracle_laydown_sim_settle_policy_steps))

        xy_align_tol_m = float(max(0.0, float(getattr(args, "oracle_laydown_sim_xy_align_tol_cm", 1.0)) / 100.0))
        probe_count = max(1, int(getattr(args, "oracle_laydown_sim_probe_count", 5)))
        final_hover_cm = float(getattr(args, "oracle_laydown_sim_final_hover_z_cm", 0.8))
        extra_drop_cm = float(max(0.0, getattr(args, "oracle_laydown_sim_probe_extra_drop_cm", 2.0)))
        probe_offsets_cm = np.linspace(final_hover_cm, final_hover_cm - extra_drop_cm, probe_count)

        best_raw_obs = base.render_current_observation(env)
        best_eef_xyz = get_robot_eef_xyz(env, obs=best_raw_obs)
        best_xy_err = float(np.linalg.norm(object_xyz[:2] - best_eef_xyz[:2]))
        best_score = float(best_eef_xyz[2])
        for probe_offset_cm in probe_offsets_cm:
            probe_target_xyz = object_xyz.copy()
            probe_target_xyz[2] += float(probe_offset_cm) / 100.0
            set_primary_arm_controller_world_goal(env, probe_target_xyz)
            settle_primary_robot_to_current_goal(env, policy_steps=int(args.oracle_laydown_sim_settle_policy_steps))
            raw_obs_now = base.render_current_observation(env)
            eef_xyz_now = get_robot_eef_xyz(env, obs=raw_obs_now)
            xy_err_now = float(np.linalg.norm(object_xyz[:2] - eef_xyz_now[:2]))
            score_now = float(eef_xyz_now[2])
            if xy_err_now <= max(best_xy_err, xy_align_tol_m * 1.5) + 1e-6 and score_now < best_score:
                best_raw_obs = raw_obs_now
                best_eef_xyz = eef_xyz_now
                best_xy_err = xy_err_now
                best_score = score_now

        logger.info(
            "oracle laydown sim pose selected: object=%s eef_xyz=%s object_xyz=%s xy_err_cm=%.2f",
            object_name,
            np.asarray(best_eef_xyz, dtype=np.float64).round(4).tolist(),
            object_xyz.round(4).tolist(),
            100.0 * float(best_xy_err),
        )
        return base.build_observation(best_raw_obs)
    finally:
        restore_env_runtime_state(env, snapshot)


def apply_object_laydown(
    env,
    object_name: str,
    tilt_deg: float,
    tilt_axis: str,
    yaw_deg: float,
    lift_m: float,
) -> Dict[str, object]:
    wrapped = get_wrapped_env(env)
    joint_name, qpos_before = get_object_joint_and_pose(env, object_name)
    body_xy_before = get_object_body_xy(env, object_name)
    qpos_after = qpos_before.copy()
    if qpos_after.shape[0] < 7:
        raise RuntimeError(f"Object {object_name} does not expose 7D free-joint pose for laydown.")

    axis = str(tilt_axis).lower().strip()
    if axis not in {"x", "y"}:
        raise ValueError(f"Unsupported laydown axis: {tilt_axis}")
    axis_vec = (1.0, 0.0, 0.0) if axis == "x" else (0.0, 1.0, 0.0)
    q_before = quat_normalize_wxyz(qpos_after[3:7])
    q_tilt = axis_angle_quat_wxyz(axis_vec, float(tilt_deg))
    q_after = quat_mul_wxyz(q_tilt, q_before)
    if abs(float(yaw_deg)) > 1e-6:
        q_after = quat_mul_wxyz(yaw_quat_wxyz(float(yaw_deg)), q_after)
    q_after = quat_normalize_wxyz(q_after)
    qpos_after[3:7] = q_after
    if abs(float(lift_m)) > 0.0:
        qpos_after[2] += float(lift_m)

    wrapped.sim.data.set_joint_qpos(joint_name, qpos_after)
    wrapped.sim.forward()
    obs_after = base.render_current_observation(env)
    body_xy_after = get_object_body_xy(env, object_name)
    return {
        "joint_name": joint_name,
        "qpos_before": qpos_before.tolist(),
        "qpos_after": qpos_after.tolist(),
        "body_xy_before": body_xy_before.tolist(),
        "body_xy_after": body_xy_after.tolist(),
        "obs_after": obs_after,
    }


def severity_object_shift_bounds_cm(args, severity: str) -> Tuple[float, float]:
    if severity == "small":
        return float(args.small_shift_min_cm), float(args.small_shift_max_cm)
    if severity == "medium":
        return float(args.medium_shift_min_cm), float(args.medium_shift_max_cm)
    raise ValueError(f"Unsupported severity: {severity}")


def severity_gripper_shift_bounds_cm(args, severity: str) -> Tuple[float, float]:
    if severity == "small":
        return float(args.small_gripper_shift_min_cm), float(args.small_gripper_shift_max_cm)
    if severity == "medium":
        return float(args.medium_gripper_shift_min_cm), float(args.medium_gripper_shift_max_cm)
    raise ValueError(f"Unsupported severity: {severity}")


def severity_laydown_bounds_deg(args, severity: str) -> Tuple[float, float]:
    if severity == "small":
        return float(args.small_laydown_min_deg), float(args.small_laydown_max_deg)
    if severity == "medium":
        return float(args.medium_laydown_min_deg), float(args.medium_laydown_max_deg)
    raise ValueError(f"Unsupported severity: {severity}")


def evaluate_failure_trigger(
    args,
    env,
    obs,
    t: int,
    failure_plan: Dict[str, object],
    failure_object_name: str,
    failure_object_initial_xyz: Optional[np.ndarray],
) -> Tuple[bool, Dict[str, object]]:
    trigger_mode = str(args.failure_trigger).lower().strip()
    if trigger_mode == "t_fail":
        return int(t) == int(failure_plan["t_fail"]), {}

    if trigger_mode != "pre_grasp":
        raise ValueError(f"Unsupported failure_trigger: {args.failure_trigger}")

    if not failure_object_name or failure_object_initial_xyz is None:
        return False, {}

    eef_xy = get_robot_eef_xy(env, obs=obs)
    object_xy = get_object_body_xy(env, failure_object_name)
    object_xyz = get_object_body_xyz(env, failure_object_name)
    initial_xyz = np.asarray(failure_object_initial_xyz, dtype=np.float64).reshape(-1)
    xy_dist_m = float(np.linalg.norm(eef_xy - object_xy))
    object_lift_m = float(max(0.0, float(object_xyz[2] - initial_xyz[2])))
    tol_m = float(args.pregrasp_eef_object_tol_cm) / 100.0
    lift_tol_m = float(args.pregrasp_object_lift_tol_cm) / 100.0
    should_fire = xy_dist_m <= tol_m and object_lift_m <= lift_tol_m
    return should_fire, {
        "failure_trigger_mode": "pre_grasp",
        "pregrasp_eef_xy": eef_xy.tolist(),
        "pregrasp_object_xy": object_xy.tolist(),
        "pregrasp_object_xyz": object_xyz.tolist(),
        "pregrasp_object_initial_xyz": initial_xyz.tolist(),
        "pregrasp_eef_object_xy_dist_m": xy_dist_m,
        "pregrasp_object_lift_m": object_lift_m,
    }


def build_failure_plan(args, episode_idx: int, severity: str) -> Dict[str, object]:
    severity_offset = 0 if severity == "small" else 10_000
    rng = np.random.default_rng(int(args.failure_seed) + int(episode_idx) + severity_offset)
    trigger_mode = str(args.failure_trigger).lower().strip()
    t_fail = (
        int(rng.integers(int(args.failure_t_fail_min), int(args.failure_t_fail_max) + 1))
        if trigger_mode == "t_fail"
        else -1
    )
    failure_type = str(args.failure_type)
    if failure_type == "object_xy_shift":
        min_cm, max_cm = severity_object_shift_bounds_cm(args, severity)
        mag_m = float(rng.uniform(min_cm, max_cm)) / 100.0
        angle = float(rng.uniform(-math.pi, math.pi))
        dx_m = float(mag_m * math.cos(angle))
        dy_m = float(mag_m * math.sin(angle))
        yaw_deg = float(rng.uniform(-float(args.failure_yaw_jitter_deg), float(args.failure_yaw_jitter_deg)))
        return {
            "t_fail": t_fail,
            "failure_trigger": trigger_mode,
            "failure_type": failure_type,
            "dx_m": dx_m,
            "dy_m": dy_m,
            "yaw_deg": yaw_deg,
            "mag_m": mag_m,
            "gripper_dx_m": 0.0,
            "gripper_dy_m": 0.0,
            "tilt_deg": 0.0,
            "tilt_axis": "",
            "laydown_yaw_deg": 0.0,
            "lift_m": 0.0,
        }
    if failure_type == "gripper_xy_offset":
        min_cm, max_cm = severity_gripper_shift_bounds_cm(args, severity)
        mag_m = float(rng.uniform(min_cm, max_cm)) / 100.0
        angle = float(rng.uniform(-math.pi, math.pi))
        gripper_dx_m = float(mag_m * math.cos(angle))
        gripper_dy_m = float(mag_m * math.sin(angle))
        return {
            "t_fail": t_fail,
            "failure_type": failure_type,
            "dx_m": 0.0,
            "dy_m": 0.0,
            "yaw_deg": 0.0,
            "mag_m": mag_m,
            "gripper_dx_m": gripper_dx_m,
            "gripper_dy_m": gripper_dy_m,
            "tilt_deg": 0.0,
            "tilt_axis": "",
            "laydown_yaw_deg": 0.0,
            "lift_m": 0.0,
        }
    if failure_type == "object_laydown":
        min_deg, max_deg = severity_laydown_bounds_deg(args, severity)
        base_tilt_deg = float(rng.uniform(min_deg, max_deg))
        tilt_sign = -1.0 if bool(rng.integers(0, 2)) else 1.0
        axis = str(args.laydown_axis).lower().strip()
        if axis == "auto":
            axis = "x" if bool(rng.integers(0, 2)) else "y"
        yaw_min = float(args.laydown_yaw_min_deg)
        yaw_max = float(args.laydown_yaw_max_deg)
        if yaw_max < yaw_min:
            yaw_min, yaw_max = yaw_max, yaw_min
        yaw_abs = float(rng.uniform(yaw_min, yaw_max)) if yaw_max > yaw_min else float(yaw_min)
        yaw_sign = -1.0 if bool(rng.integers(0, 2)) else 1.0
        laydown_yaw_deg = float(yaw_abs * yaw_sign)
        return {
            "t_fail": t_fail,
            "failure_type": failure_type,
            "dx_m": 0.0,
            "dy_m": 0.0,
            "yaw_deg": 0.0,
            "mag_m": 0.0,
            "gripper_dx_m": 0.0,
            "gripper_dy_m": 0.0,
            "tilt_deg": float(base_tilt_deg * tilt_sign),
            "tilt_axis": str(axis),
            "laydown_yaw_deg": laydown_yaw_deg,
            "lift_m": float(args.laydown_lift_cm) / 100.0,
        }
    raise ValueError(f"Unsupported failure_type: {failure_type}")


def hash_subgoal_from_result(result: Dict[str, object]) -> str:
    token_ids_path = str(result.get("pred_token_ids_path", "") or "")
    if token_ids_path:
        path = Path(token_ids_path)
        if path.exists() and path.is_file():
            with np.load(path) as data:
                if "subgoal_token_ids" in data and np.asarray(data["subgoal_token_ids"]).size > 0:
                    raw = np.asarray(data["subgoal_token_ids"], dtype=np.int32)
                elif "visual_token_ids" in data and np.asarray(data["visual_token_ids"]).size > 0:
                    raw = np.asarray(data["visual_token_ids"], dtype=np.int32)
                else:
                    raw = np.asarray(data.get("image_token_ids", []), dtype=np.int32)
            if raw.size > 0:
                return hashlib.sha1(raw.tobytes()).hexdigest()[:16]
    pred_path = str(result.get("pred_subgoal_path", "") or "")
    if pred_path:
        path = Path(pred_path)
        if path.exists() and path.is_file():
            return hashlib.sha1(path.read_bytes()).hexdigest()[:16]
    return ""


def load_fixed_subgoal_token_ids(token_ids_path: str, model, token_mode: str = "combined") -> Optional[np.ndarray]:
    path = Path(str(token_ids_path))
    if not path.exists() or not path.is_file():
        return None
    with np.load(path) as data:
        combined = np.asarray(data.get("combined_visual_token_ids", []), dtype=np.int64).reshape(-1)
        subgoal = np.asarray(data.get("subgoal_token_ids", []), dtype=np.int64).reshape(-1)
        wrist = np.asarray(data.get("wrist_subgoal_token_ids", []), dtype=np.int64).reshape(-1)
        token_mode = str(token_mode).lower().strip()
        if token_mode == "wrist":
            if wrist.size > 0:
                return wrist
            return None
        if token_mode == "main":
            if subgoal.size > 0:
                return subgoal
            return None
        if combined.size > 0:
            return combined
        full_image_sequence = np.asarray(data.get("full_image_sequence_token_ids", []), dtype=np.int64).reshape(-1)
        use_full_image_sequence = (
            full_image_sequence.size > 0
            and "2stage" in model.__class__.__name__.lower()
        )
        if use_full_image_sequence:
            return full_image_sequence
        if subgoal.size > 0 and wrist.size > 0:
            return np.concatenate([subgoal, wrist], axis=0).astype(np.int64)
        if subgoal.size > 0:
            return subgoal
        visual = np.asarray(data.get("visual_token_ids", []), dtype=np.int64).reshape(-1)
        if visual.size <= 0:
            visual = np.asarray(data.get("image_token_ids", []), dtype=np.int64).reshape(-1)
    if visual.size <= 0:
        return None
    return (visual + int(model.bov_token_id)).astype(np.int64)


def build_subgoal_ref(result: Dict[str, object], model) -> Dict[str, object]:
    token_ids_path = str(result.get("pred_token_ids_path", "") or "")
    return {
        "pred_subgoal_path": str(result.get("pred_subgoal_path", "") or ""),
        "pred_wrist_subgoal_path": str(result.get("pred_wrist_subgoal_path", "") or ""),
        "pred_token_ids_path": token_ids_path,
        "visual_asset_path": best_visual_asset(result),
        "subgoal_hash": hash_subgoal_from_result(result),
        "fixed_subgoal_token_ids": load_fixed_subgoal_token_ids(token_ids_path, model, token_mode="combined"),
        "subgoal_token_count": int(result.get("subgoal_token_count", 0) or 0),
    }


def encode_subgoal_image_to_visual_tokens(image_path: str, model) -> Optional[np.ndarray]:
    path = Path(str(image_path))
    if not path.exists() or not path.is_file():
        return None
    image = Image.open(path).convert("RGB")
    img_size = tuple(getattr(model, "img_size", (200, 200)) or (200, 200))
    image = image.resize(img_size)
    image_x = model.image_processor(image, return_tensors="pt")["pixel_values"].to(model.device)
    with torch.no_grad():
        image_code = model.image_tokenizer.encode(image_x)
    return np.asarray(image_code.detach().cpu(), dtype=np.int64).reshape(-1)


def resolve_clean_results_path(clean_dir: str) -> Path:
    root = Path(str(clean_dir)).expanduser().resolve()
    direct = root / "results.json"
    if direct.exists():
        return direct
    nested = root / "clean_none" / "results.json"
    if nested.exists():
        return nested
    raise FileNotFoundError(f"Could not find clean results.json under: {root}")


def load_clean_guidance_refs(
    clean_dir: str,
    env_steps: Sequence[int],
    model,
    token_mode: str = "combined",
) -> Dict[int, Dict[int, Dict[str, object]]]:
    results_path = resolve_clean_results_path(clean_dir)
    rows = json.loads(results_path.read_text(encoding="utf-8"))
    wanted = {int(step) for step in env_steps}
    refs_by_episode: Dict[int, Dict[int, Dict[str, object]]] = {}
    encode_cache: Dict[str, Optional[np.ndarray]] = {}
    for row in rows:
        episode_idx = int(row.get("episode_idx", -1))
        env_step = int(row.get("env_step", -1))
        if episode_idx < 0 or env_step not in wanted:
            continue
        subgoal_path = str(row.get("subgoal_path", "") or row.get("pred_subgoal_path", "") or "")
        if not subgoal_path:
            continue
        token_ids_path = str(row.get("subgoal_token_ids_path", "") or "")
        token_ids = load_fixed_subgoal_token_ids(token_ids_path, model, token_mode=token_mode)
        if token_ids is None:
            if subgoal_path not in encode_cache:
                encode_cache[subgoal_path] = encode_subgoal_image_to_visual_tokens(subgoal_path, model)
            token_ids = encode_cache[subgoal_path]
        if token_ids is None or np.asarray(token_ids).size <= 0:
            continue
        fixed_subgoal_token_ids = None if str(token_mode).lower().strip() == "wrist" else np.asarray(token_ids, dtype=np.int64).reshape(-1)
        fixed_wrist_subgoal_token_ids = np.asarray(token_ids, dtype=np.int64).reshape(-1) if str(token_mode).lower().strip() == "wrist" else None
        refs_by_episode.setdefault(episode_idx, {})[env_step] = {
            "pred_subgoal_path": subgoal_path,
            "pred_wrist_subgoal_path": str(
                row.get("pred_wrist_subgoal_path", "")
                or row.get("wrist_subgoal_path", "")
                or ""
            ),
            "pred_token_ids_path": token_ids_path,
            "visual_asset_path": str(row.get("visual_asset_path", "") or subgoal_path),
            "subgoal_hash": hashlib.sha1(Path(subgoal_path).read_bytes()).hexdigest()[:16],
            "fixed_subgoal_token_ids": fixed_subgoal_token_ids,
            "fixed_wrist_subgoal_token_ids": fixed_wrist_subgoal_token_ids,
            "subgoal_token_count": int(np.asarray(token_ids).size),
            "clean_env_step": int(env_step),
        }
    return refs_by_episode


def build_target_bbox_info(
    env,
    obs,
    object_name: str,
) -> Optional[Dict[str, int]]:
    object_name = str(object_name or "").strip()
    if not object_name:
        return None

    wrapped = get_wrapped_env(env)
    instance_to_id = getattr(wrapped, "instance_to_id", None)
    if not instance_to_id:
        instance_to_id = getattr(env, "instance_to_id", {}) or {}
    instance_id = instance_to_id.get(object_name, None)
    if instance_id is None:
        return None

    try:
        instance_seg = seg_prior.get_camera_segmentation(obs, "agentview", "instance")
    except Exception:
        return None

    ys, xs = np.where(np.asarray(instance_seg) == int(instance_id))
    if ys.size <= 0 or xs.size <= 0:
        return None
    return {
        "x_min": int(xs.min()),
        "y_min": int(ys.min()),
        "x_max": int(xs.max()),
        "y_max": int(ys.max()),
        "object_name": object_name,
    }


def draw_target_bbox_on_observation(
    observation: Dict[str, np.ndarray],
    bbox_info: Optional[Dict[str, int]],
    color: Tuple[int, int, int],
    line_width: int,
    padding_px: int,
) -> Dict[str, np.ndarray]:
    if bbox_info is None:
        return observation
    out = {k: np.asarray(v).copy() for k, v in observation.items()}
    image = Image.fromarray(np.asarray(out["full_image"], dtype=np.uint8), mode="RGB")
    draw = ImageDraw.Draw(image)
    width, height = image.size
    pad = max(0, int(padding_px))
    x0 = max(0, int(bbox_info["x_min"]) - pad)
    y0 = max(0, int(bbox_info["y_min"]) - pad)
    x1 = min(width - 1, int(bbox_info["x_max"]) + pad)
    y1 = min(height - 1, int(bbox_info["y_max"]) + pad)
    draw.rectangle([x0, y0, x1, y1], outline=tuple(int(np.clip(c, 0, 255)) for c in color), width=max(1, int(line_width)))
    out["full_image"] = np.asarray(image, dtype=np.uint8)
    return out


def clip_xyxy_box(
    width: int,
    height: int,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
) -> Tuple[int, int, int, int]:
    left = int(np.clip(round(float(x0)), 0, max(0, width - 1)))
    top = int(np.clip(round(float(y0)), 0, max(0, height - 1)))
    right = int(np.clip(round(float(x1)), left + 1, max(left + 1, width)))
    bottom = int(np.clip(round(float(y1)), top + 1, max(top + 1, height)))
    return left, top, right, bottom


def build_soft_box_mask(size: Tuple[int, int], edge_blur_px: float) -> Image.Image:
    width = max(1, int(size[0]))
    height = max(1, int(size[1]))
    radius = max(2, int(round(min(width, height) * 0.18)))
    mask = Image.new("L", (width, height), 0)
    draw = ImageDraw.Draw(mask)
    draw.rounded_rectangle([0, 0, width - 1, height - 1], radius=radius, fill=255)
    blur_radius = max(0.0, float(edge_blur_px))
    if blur_radius > 0.0:
        mask = mask.filter(ImageFilter.GaussianBlur(radius=blur_radius))
    return mask


def build_oracle_laydown_subgoal_observation(
    observation: Dict[str, np.ndarray],
    bbox_info: Optional[Dict[str, int]],
    args,
) -> Dict[str, np.ndarray]:
    out = {k: np.asarray(v).copy() for k, v in observation.items()}
    if bbox_info is None:
        return out

    image = Image.fromarray(np.asarray(out["full_image"], dtype=np.uint8), mode="RGB")
    width, height = image.size
    src_w = max(12, int(round(width * float(args.oracle_laydown_gripper_src_width_frac))))
    src_h = max(12, int(round(height * float(args.oracle_laydown_gripper_src_height_frac))))
    src_cx = 0.5 * float(width)
    src_cy = float(args.oracle_laydown_gripper_src_y_center_frac) * float(height)
    src_box = clip_xyxy_box(
        width,
        height,
        src_cx - 0.5 * src_w,
        src_cy - 0.5 * src_h,
        src_cx + 0.5 * src_w,
        src_cy + 0.5 * src_h,
    )
    patch = image.crop(src_box)
    if patch.size[0] <= 1 or patch.size[1] <= 1:
        return out

    background = image.filter(ImageFilter.GaussianBlur(radius=max(4.0, 0.02 * float(min(width, height)))))
    canvas = image.copy()
    canvas.paste(background.crop(src_box), src_box)

    bbox_w = max(1.0, float(int(bbox_info["x_max"]) - int(bbox_info["x_min"]) + 1))
    bbox_h = max(1.0, float(int(bbox_info["y_max"]) - int(bbox_info["y_min"]) + 1))
    dst_w = int(round(max(float(patch.size[0]) * float(args.oracle_laydown_gripper_dst_scale), bbox_w * 1.05)))
    dst_w = int(np.clip(dst_w, 12, max(12, int(round(0.45 * float(width))))))
    dst_scale = float(dst_w) / max(1.0, float(patch.size[0]))
    dst_h = int(np.clip(round(float(patch.size[1]) * dst_scale), 12, max(12, int(round(0.35 * float(height))))))
    bbox_cx = 0.5 * (float(int(bbox_info["x_min"])) + float(int(bbox_info["x_max"])))
    bbox_cy = 0.5 * (float(int(bbox_info["y_min"])) + float(int(bbox_info["y_max"])))
    dst_cx = bbox_cx
    dst_cy = bbox_cy - (float(args.oracle_laydown_gripper_dst_above_frac) * bbox_h)
    dst_box = clip_xyxy_box(
        width,
        height,
        dst_cx - 0.5 * dst_w,
        dst_cy - 0.5 * dst_h,
        dst_cx + 0.5 * dst_w,
        dst_cy + 0.5 * dst_h,
    )
    dst_size = (max(1, dst_box[2] - dst_box[0]), max(1, dst_box[3] - dst_box[1]))
    patch = patch.resize(dst_size, resample=Image.BICUBIC)
    mask = build_soft_box_mask(dst_size, edge_blur_px=float(args.oracle_laydown_gripper_edge_blur_px))
    canvas.paste(patch, dst_box, mask)
    out["full_image"] = np.asarray(canvas, dtype=np.uint8)
    return out


def build_oracle_laydown_fixed_subgoal_ref(
    args,
    model,
    env,
    raw_obs,
    observation: Dict[str, np.ndarray],
    object_name: str,
    pred_dir: Path,
    artifact_index: int,
    task_id: int,
    episode_idx: int,
) -> Optional[Dict[str, object]]:
    bbox_info = build_target_bbox_info(env=env, obs=raw_obs, object_name=object_name)
    if bbox_info is None:
        logger.warning("oracle laydown subgoal skipped: failed to get bbox for object '%s'", object_name)
        return None

    oracle_obs = None
    used_sim_oracle = False
    if bool(getattr(args, "oracle_laydown_use_sim_state", True)):
        try:
            oracle_obs = render_oracle_laydown_subgoal_observation_from_sim(
                args=args,
                env=env,
                obs_before=raw_obs,
                object_name=object_name,
            )
            used_sim_oracle = oracle_obs is not None
        except Exception as e:
            logger.warning("sim oracle laydown subgoal failed for '%s': %s", object_name, e)
    if oracle_obs is None:
        oracle_obs = build_oracle_laydown_subgoal_observation(observation=observation, bbox_info=bbox_info, args=args)
    stem = f"task{int(task_id):02d}_ep{int(episode_idx):03d}_subgoal_oracle_{int(artifact_index):03d}"
    pred_path = pred_dir / f"{stem}.png"
    wrist_path = pred_dir / f"{stem}_wrist.png"
    token_ids_path = pred_dir / f"{stem}_token_ids.npz"
    base.save_rgb(oracle_obs["full_image"], pred_path)
    wrist_image = oracle_obs.get("wrist_image")
    if wrist_image is not None:
        base.save_rgb(np.asarray(wrist_image, dtype=np.uint8), wrist_path)

    img_size = tuple(getattr(model, "img_size", (200, 200)))
    with torch.no_grad():
        image_x = model._prepare_rgb_tensor(oracle_obs["full_image"], img_size=img_size)
        image_code = model.image_tokenizer.encode(image_x)
    visual_tokens = np.asarray(image_code.detach().cpu().numpy(), dtype=np.int32).reshape(-1)
    if visual_tokens.size <= 0:
        logger.warning("oracle laydown subgoal skipped: image tokenizer returned no tokens")
        return None

    np.savez_compressed(
        token_ids_path,
        full_image_sequence_token_ids=np.empty((0,), dtype=np.int32),
        subgoal_token_ids=np.empty((0,), dtype=np.int32),
        image_token_ids=visual_tokens,
        visual_token_ids=visual_tokens,
        visual_idx=np.arange(int(visual_tokens.size), dtype=np.int32),
        full_image_sequence_count=np.asarray([0], dtype=np.int32),
        subgoal_token_count=np.asarray([0], dtype=np.int32),
        image_token_count=np.asarray([int(visual_tokens.size)], dtype=np.int32),
        visual_token_count=np.asarray([int(visual_tokens.size)], dtype=np.int32),
    )
    ref = {
        "pred_subgoal_path": str(pred_path),
        "pred_wrist_subgoal_path": str(wrist_path) if wrist_image is not None else "",
        "pred_token_ids_path": str(token_ids_path),
        "visual_asset_path": str(pred_path),
        "subgoal_hash": hashlib.sha1(visual_tokens.tobytes()).hexdigest()[:16],
        "fixed_subgoal_token_ids": visual_tokens.astype(np.int64),
        "subgoal_token_count": int(visual_tokens.size),
    }
    logger.info(
        "oracle laydown subgoal created: object=%s path=%s token_count=%d sim_based=%s",
        object_name,
        ref["pred_subgoal_path"],
        int(ref["subgoal_token_count"]),
        bool(used_sim_oracle),
    )
    return ref


def build_target_keep_mask_info(
    env,
    obs,
    object_name: str,
    camera_name: str = "agentview",
    heatmap_size: int = 25,
    dilation_px: int = 9,
    token_threshold: float = 0.05,
    core_only: bool = False,
    core_erosion_px: int = 5,
    clear_top_frac: float = 0.35,
    progressive_release_top_frac: float = 0.45,
) -> Optional[Dict[str, object]]:
    object_name = str(object_name or "").strip()
    if not object_name:
        return None

    wrapped = get_wrapped_env(env)
    instance_to_id = getattr(wrapped, "instance_to_id", None)
    if not instance_to_id:
        instance_to_id = getattr(env, "instance_to_id", {}) or {}
    instance_id = instance_to_id.get(object_name, None)
    if instance_id is None:
        return None

    try:
        instance_seg = seg_prior.get_camera_segmentation(obs, str(camera_name), "instance")
    except Exception:
        return None

    object_mask = np.zeros_like(instance_seg, dtype=np.float32)
    object_mask[instance_seg == int(instance_id)] = 1.0
    if float(object_mask.sum()) <= 0.0:
        return None

    keep_mask = np.array(object_mask, copy=True)
    if bool(core_only):
        ys, xs = np.where(object_mask > 0.5)
        if ys.size > 0 and xs.size > 0:
            y_min = int(ys.min())
            y_max = int(ys.max())
            x_min = int(xs.min())
            x_max = int(xs.max())
            box_h = max(1, (y_max - y_min + 1))
            clear_rows = int(round(float(np.clip(clear_top_frac, 0.0, 0.95)) * float(box_h)))
            if clear_rows > 0:
                keep_mask[y_min : min(y_max + 1, y_min + clear_rows), x_min : x_max + 1] = 0.0
        erosion_size = max(1, int(core_erosion_px))
        if erosion_size % 2 == 0:
            erosion_size += 1
        if erosion_size > 1:
            keep_mask = 1.0 - seg_prior.dilate_binary_mask(
                1.0 - np.clip(keep_mask, 0.0, 1.0),
                filter_size=int(erosion_size),
            )
        keep_mask = np.clip(keep_mask * object_mask, 0.0, 1.0)
    else:
        keep_mask = seg_prior.dilate_binary_mask(
            keep_mask,
            filter_size=int(dilation_px),
        )
    keep_small = np.asarray(
        Image.fromarray(
            np.asarray(np.clip(keep_mask, 0.0, 1.0) * 255.0, dtype=np.uint8),
            mode="L",
        ).resize((int(heatmap_size), int(heatmap_size)), Image.BILINEAR),
        dtype=np.float32,
    ) / 255.0
    keep_mask_tokens = keep_small >= float(token_threshold)
    if not np.any(keep_mask_tokens):
        fallback_idx = int(np.argmax(keep_small.reshape(-1)))
        keep_mask_tokens.reshape(-1)[fallback_idx] = True

    release_priority_tokens = np.zeros_like(keep_small, dtype=np.float32)
    ys_tok, xs_tok = np.where(keep_mask_tokens)
    if ys_tok.size > 0 and xs_tok.size > 0:
        y_min_tok = int(ys_tok.min())
        y_max_tok = int(ys_tok.max())
        box_h_tok = max(1, y_max_tok - y_min_tok + 1)
        top_rows_tok = max(
            1,
            int(np.ceil(float(np.clip(progressive_release_top_frac, 0.0, 1.0)) * float(box_h_tok))),
        )
        top_cutoff_tok = min(y_max_tok, y_min_tok + top_rows_tok - 1)
        y_norm = (float(y_max_tok) - ys_tok.astype(np.float32)) / float(max(1, box_h_tok - 1))
        release_priority_tokens[ys_tok, xs_tok] = 1.0 + 0.25 * y_norm
        upper_band = ys_tok <= top_cutoff_tok
        if np.any(upper_band):
            release_priority_tokens[ys_tok[upper_band], xs_tok[upper_band]] += 2.0

    background_edit_mask_tokens = (~keep_mask_tokens).astype(np.float32)
    return {
        "object_mask": object_mask.astype(np.float32),
        "keep_mask": keep_mask.astype(np.float32),
        "keep_mask_tokens": keep_mask_tokens.astype(np.float32),
        "background_edit_mask_tokens": background_edit_mask_tokens,
        "progressive_release_priority_tokens": release_priority_tokens.astype(np.float32),
        "keep_pixels": int(keep_mask.sum()),
        "object_pixels": int(object_mask.sum()),
        "keep_token_count": int(keep_mask_tokens.sum()),
        "background_token_count": int(background_edit_mask_tokens.sum()),
        "object_name": object_name,
        "camera_name": str(camera_name),
    }


def run_policy_step(
    args,
    model,
    env,
    raw_obs,
    observation: Dict[str, np.ndarray],
    task_description: str,
    task_id: int,
    episode_idx: int,
    env_step: int,
    subgoal_dir: Path,
    fallback_stem: str,
    artifact_index: int,
    fixed_ref: Optional[Dict[str, object]] = None,
    failure_object_name: str = "",
    action_chunk_override: Optional[int] = None,
    reset_model: bool = True,
) -> Dict[str, object]:
    runtime_overrides: Dict[str, object] = {
        "predict_action_frames": int(action_chunk_override) if action_chunk_override is not None else int(args.action_chunk),
    }
    keep_info: Optional[Dict[str, object]] = None
    if fixed_ref is not None:
        fixed_subgoal_token_ids = fixed_ref.get("fixed_subgoal_token_ids", None)
        fixed_wrist_subgoal_token_ids = fixed_ref.get("fixed_wrist_subgoal_token_ids", None)
        if fixed_subgoal_token_ids is None and fixed_wrist_subgoal_token_ids is None:
            raise RuntimeError("Fixation requested but fixed subgoal token ids are missing.")
        runtime_overrides.update(
            {
                "current_fixed_subgoal_image_path": str(fixed_ref.get("pred_subgoal_path", "") or ""),
                "current_fixed_subgoal_wrist_image_path": str(fixed_ref.get("pred_wrist_subgoal_path", "") or ""),
                "current_fixed_subgoal_token_ids_path": str(fixed_ref.get("pred_token_ids_path", "") or ""),
                "current_fixed_subgoal_index": None,
                "current_fixed_subgoal_token_count": int(fixed_ref.get("subgoal_token_count", 0) or 0),
            }
        )
        if fixed_subgoal_token_ids is not None:
            runtime_overrides["current_fixed_subgoal_token_ids"] = np.asarray(fixed_subgoal_token_ids, dtype=np.int64)
        if fixed_wrist_subgoal_token_ids is not None:
            runtime_overrides["current_fixed_wrist_subgoal_token_ids"] = np.asarray(fixed_wrist_subgoal_token_ids, dtype=np.int64)
    elif bool(args.replan_keep_target_obs):
        main_heatmap_size = max(1, int(round(float(getattr(model, "img_size", (200, 200))[0]) / 8.0)))
        wrist_heatmap_size = max(1, int(round(float(getattr(model, "wrist_img_size", (80, 80))[0]) / 8.0)))
        keep_info = build_target_keep_mask_info(
            env=env,
            obs=raw_obs,
            object_name=str(failure_object_name or ""),
            camera_name="agentview",
            heatmap_size=main_heatmap_size,
            dilation_px=int(args.replan_keep_target_obs_dilation_px),
            token_threshold=float(args.replan_keep_target_obs_token_threshold),
            core_only=bool(args.replan_keep_target_obs_core_only),
            core_erosion_px=int(args.replan_keep_target_obs_core_erosion_px),
            clear_top_frac=float(args.replan_keep_target_obs_clear_top_frac),
            progressive_release_top_frac=float(args.progressive_non_edit_release_top_frac),
        )
        wrist_keep_info = build_target_keep_mask_info(
            env=env,
            obs=raw_obs,
            object_name=str(failure_object_name or ""),
            camera_name="robot0_eye_in_hand",
            heatmap_size=wrist_heatmap_size,
            dilation_px=int(args.replan_keep_target_obs_dilation_px),
            token_threshold=float(args.replan_keep_target_obs_token_threshold),
            core_only=bool(args.replan_keep_target_obs_core_only),
            core_erosion_px=int(args.replan_keep_target_obs_core_erosion_px),
            clear_top_frac=float(args.replan_keep_target_obs_clear_top_frac),
            progressive_release_top_frac=float(args.progressive_non_edit_release_top_frac),
        )
        if keep_info is not None:
            background_tokens = np.asarray(
                keep_info["background_edit_mask_tokens"],
                dtype=np.float32,
            )
            wrist_background_tokens = None
            if wrist_keep_info is not None:
                wrist_background_tokens = np.asarray(
                    wrist_keep_info["background_edit_mask_tokens"],
                    dtype=np.float32,
                )
            runtime_overrides.update(
                {
                    "current_heatmap_tokens": None,
                    "current_image_edit_mask_tokens": background_tokens,
                    "current_wrist_image_edit_mask_tokens": wrist_background_tokens,
                    "current_image_edit_priority_tokens": background_tokens,
                    "current_image_edit_mask_ratio": 1.0,
                    "current_image_non_edit_mask_ratio": 0.0,
                }
            )
    if bool(args.subgoal_gripper_blur):
        runtime_overrides.update(
            {
                "current_subgoal_gripper_blur": True,
                "current_subgoal_gripper_blur_radius": float(args.subgoal_gripper_blur_radius),
                "current_subgoal_gripper_blur_top_frac": float(args.subgoal_gripper_blur_top_frac),
                "current_subgoal_gripper_blur_center_frac": float(args.subgoal_gripper_blur_center_frac),
                "current_subgoal_gripper_blur_y_center_frac": float(args.subgoal_gripper_blur_y_center_frac),
            }
        )
    if bool(args.subgoal_gripper_uncertainty_blend):
        runtime_overrides.update(
            {
                "current_subgoal_gripper_uncertainty_blend": True,
                "current_subgoal_gripper_uncertainty_alpha": float(args.subgoal_gripper_uncertainty_alpha),
                "current_subgoal_gripper_uncertainty_edge_blur": float(args.subgoal_gripper_uncertainty_edge_blur),
            }
        )
    if bool(args.progressive_non_edit_remask):
        progressive_overrides = {
            "current_progressive_non_edit_remask": True,
            "current_progressive_non_edit_start_ratio": float(args.progressive_non_edit_start_ratio),
            "current_progressive_non_edit_end_ratio": float(args.progressive_non_edit_end_ratio),
            "current_progressive_non_edit_max_ratio": float(args.progressive_non_edit_max_ratio),
        }
        if bool(args.progressive_non_edit_structured_release) and keep_info is not None:
            progressive_overrides["current_progressive_non_edit_priority_tokens"] = np.asarray(
                keep_info["progressive_release_priority_tokens"],
                dtype=np.float32,
            )
        runtime_overrides.update(progressive_overrides)
    return base.run_one_step(
        model=model,
        observation=observation,
        task_description=task_description,
        task_id=task_id,
        episode_idx=episode_idx,
        env_step=env_step,
        use_gripper=(not args.disable_gripper),
        subgoal_dir=subgoal_dir,
        fallback_stem=fallback_stem,
        artifact_index=artifact_index,
        runtime_overrides=(runtime_overrides or None),
        reset_model=reset_model,
    )


def write_spec_outputs(spec_dir: Path, rows: List[Dict[str, object]], episode_summaries: List[Dict[str, object]], spec_summary: Dict[str, object]) -> None:
    with open(spec_dir / "results.json", "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=2)
    csv_fields = [
        "task_suite_name",
        "task_id",
        "task_name",
        "policy_instruction",
        "episode_idx",
        "seed",
        "mode",
        "severity",
        "decision_idx",
        "env_step",
        "phase",
        "recovery_step_idx",
        "failure_triggered",
        "failure_type",
        "failure_t_fail",
        "failure_object_name",
        "failure_dx_m",
        "failure_dy_m",
        "failure_yaw_deg",
        "failure_gripper_dx_m",
        "failure_gripper_dy_m",
        "failure_laydown_tilt_deg",
        "failure_laydown_axis",
        "failure_laydown_yaw_deg",
        "subgoal_source",
        "subgoal_hash",
        "subgoal_path",
        "wrist_subgoal_path",
        "subgoal_token_ids_path",
        "subgoal_save_status",
        "visual_asset_path",
        "obs_path",
        "wrist_obs_path",
        "after_obs_path",
        "after_wrist_obs_path",
        "fixed_ref_path",
        "fixed_ref_wrist_path",
        "panel_path",
        "success_before_action",
        "success_after_action",
        "executed_action",
    ]
    with open(spec_dir / "results.csv", "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=csv_fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in csv_fields})
    (spec_dir / "episode_summaries.json").write_text(json.dumps(episode_summaries, indent=2), encoding="utf-8")
    (spec_dir / "summary.json").write_text(json.dumps(spec_summary, indent=2), encoding="utf-8")


def build_spec_summary(args, mode: str, severity: str, episode_summaries: List[Dict[str, object]], spec_dir: Path) -> Dict[str, object]:
    num_successes = int(sum(int(ep.get("episode_success", False)) for ep in episode_summaries))
    fixation_valid = [bool(ep.get("fixation_subgoal_constant", False)) for ep in episode_summaries if ep.get("failure_triggered")]
    replan_generations = [int(ep.get("replan_subgoal_generations", 0) or 0) for ep in episode_summaries if ep.get("failure_triggered")]
    return {
        "task_suite_name": args.task_suite_name,
        "task_id": int(args.task_id),
        "task_name": str(episode_summaries[0].get("task_name", "")) if episode_summaries else "",
        "policy_instruction": str(episode_summaries[0].get("policy_instruction", "")) if episode_summaries else "",
        "mode": mode,
        "severity": severity,
        "failure_type": str(args.failure_type),
        "recovery_granularity": str(args.recovery_granularity),
        "num_episodes": int(len(episode_summaries)),
        "num_successes": num_successes,
        "success_rate": (float(num_successes) / float(len(episode_summaries))) if episode_summaries else 0.0,
        "num_failure_triggered": int(sum(int(ep.get("failure_triggered", False)) for ep in episode_summaries)),
        "fixation_constant_rate": (
            float(sum(int(x) for x in fixation_valid)) / float(len(fixation_valid))
            if fixation_valid
            else None
        ),
        "mean_replan_subgoal_generations": (
            float(np.mean(np.asarray(replan_generations, dtype=np.float32)))
            if replan_generations
            else None
        ),
        "episodes": episode_summaries,
        "output_dir": str(spec_dir),
    }


def run_spec(
    args,
    task,
    task_description: str,
    initial_states,
    episode_indices: Sequence[int],
    mode: str,
    severity: str,
    env,
    model,
    spec_dir: Path,
) -> Dict[str, object]:
    episode_horizon = int(resolve_max_env_steps(args.task_suite_name, int(args.max_env_steps)))
    clean_guidance_steps = parse_optional_int_list(getattr(args, "replan_clean_subgoal_env_steps", ""))
    clean_guidance_refs: Dict[int, Dict[int, Dict[str, object]]] = {}
    if mode == "replan" and str(getattr(args, "replan_clean_subgoal_dir", "") or "").strip():
        if not clean_guidance_steps:
            raise ValueError("--replan_clean_subgoal_env_steps is required when --replan_clean_subgoal_dir is set.")
        clean_guidance_refs = load_clean_guidance_refs(
            clean_dir=str(args.replan_clean_subgoal_dir),
            env_steps=clean_guidance_steps,
            model=model,
            token_mode=str(getattr(args, "replan_clean_subgoal_token_mode", "combined") or "combined"),
        )
    inputs_dir = spec_dir / "inputs"
    wrist_inputs_dir = spec_dir / "wrist_inputs"
    pred_dir = spec_dir / "pred_subgoals"
    failure_dir = spec_dir / "failure_injection"
    recovery_dir = spec_dir / "recovery_steps"
    panel_dir = spec_dir / "panels"
    after_obs_dir = spec_dir / "after_obs"
    wrist_after_obs_dir = spec_dir / "wrist_after_obs"
    replay_hdf5_dir = spec_dir / str(getattr(args, "replay_hdf5_subdir", "replay_hdf5") or "replay_hdf5")
    for path in [inputs_dir, wrist_inputs_dir, pred_dir, failure_dir, recovery_dir, panel_dir, after_obs_dir, wrist_after_obs_dir]:
        path.mkdir(parents=True, exist_ok=True)
    if bool(getattr(args, "save_replay_hdf5", False)):
        replay_hdf5_dir.mkdir(parents=True, exist_ok=True)

    rows: List[Dict[str, object]] = []
    episode_summaries: List[Dict[str, object]] = []
    artifact_counter = 0
    clean_baseline = severity == "none"

    for episode_idx in episode_indices:
        env.reset()
        model.reset()
        obs = env.set_init_state(initial_states[episode_idx])
        episode_replay = init_episode_replay_buffers() if bool(getattr(args, "save_replay_hdf5", False)) else None

        def record_replay_step(action, obs_after) -> None:
            append_episode_replay_step(episode_replay, env=env, obs=obs_after, action=action)

        t = 0
        done = False
        decision_idx = 0
        action_counter = 0
        current_action = None
        active_subgoal_ref = None
        fixed_subgoal_ref = None
        recovery_remaining = 0
        recovery_step_idx = 0
        recovery_hashes: List[str] = []
        force_policy_refresh = False
        planned_failure_object_name = ""
        planned_failure_object_initial_xyz = None
        pregrasp_debug: Dict[str, object] = {
            "closest_xy_dist_m": None,
            "closest_lift_m": None,
            "closest_t": -1,
            "object_name": "",
        }
        failure_meta: Dict[str, object] = {
            "triggered": False,
            "failure_type": str(args.failure_type),
            "failure_trigger_mode": str(args.failure_trigger),
            "t_fail": -1,
            "before_image_path": "",
            "after_image_path": "",
            "panel_path": "",
            "meta_path": "",
            "failure_dx_m": 0.0,
            "failure_dy_m": 0.0,
            "failure_yaw_deg": 0.0,
            "failure_gripper_dx_m": 0.0,
            "failure_gripper_dy_m": 0.0,
            "failure_laydown_tilt_deg": 0.0,
            "failure_laydown_axis": "",
            "failure_laydown_yaw_deg": 0.0,
            "failure_object_name": "",
            "actual_xy_delta_m": 0.0,
            "actual_gripper_xy_delta_m": 0.0,
            "actual_gripper_dx_m": 0.0,
            "actual_gripper_dy_m": 0.0,
            "extra_env_steps": 0,
        }

        failure_plan = None
        if not clean_baseline:
            failure_plan = build_failure_plan(args, episode_idx=episode_idx, severity=severity)
            planned_failure_object_name = pick_failure_object_name(env)
            planned_failure_object_initial_xyz = get_object_body_xyz(env, planned_failure_object_name)
            failure_meta["t_fail"] = int(failure_plan["t_fail"])

        while t < episode_horizon + int(args.num_steps_wait):
            if t < int(args.num_steps_wait):
                warmup_action = np.asarray(base.get_libero_dummy_action(), dtype=np.float32)
                obs, _, done, _ = env.step(warmup_action.tolist())
                record_replay_step(warmup_action, obs)
                t += 1
                if done:
                    break
                continue

            in_recovery = recovery_remaining > 0
            if in_recovery:
                if args.recovery_granularity == "env_step":
                    need_new_policy = True
                else:
                    need_new_policy = action_counter == 0
            else:
                need_new_policy = bool(force_policy_refresh) or action_counter == 0
            success_before_action = bool(env.check_success())
            pending_row: Optional[Dict[str, object]] = None
            pending_panel_path: Optional[Path] = None
            observation_before: Optional[Dict[str, np.ndarray]] = None
            fixed_ref_for_panel: Optional[Dict[str, object]] = None
            step_phase = "recovery" if in_recovery else "normal"
            if need_new_policy:
                if (not in_recovery) and bool(force_policy_refresh):
                    current_action = None
                    action_counter = 0
                    force_policy_refresh = False
                observation = base.build_observation(obs)
                if (
                    in_recovery
                    and mode == "replan"
                    and bool(args.replan_draw_target_bbox_on_obs)
                ):
                    bbox_info = build_target_bbox_info(
                        env=env,
                        obs=obs,
                        object_name=str(failure_meta.get("failure_object_name", "") or ""),
                    )
                    observation = draw_target_bbox_on_observation(
                        observation=observation,
                        bbox_info=bbox_info,
                        color=base.parse_rgb_triplet(str(args.replan_draw_target_bbox_color)),
                        line_width=int(args.replan_draw_target_bbox_width),
                        padding_px=int(args.replan_draw_target_bbox_padding_px),
                    )
                observation_before = observation
                stem = f"task{args.task_id:02d}_ep{episode_idx:03d}_dec{decision_idx:03d}_t{t:03d}"
                obs_path = inputs_dir / f"{stem}.png"
                base.save_rgb(observation["full_image"], obs_path)
                wrist_obs_path = wrist_inputs_dir / f"{stem}.png"
                if "wrist_image" in observation:
                    base.save_rgb(observation["wrist_image"], wrist_obs_path)

                scheduled_clean_ref = None
                if in_recovery and mode == "replan" and clean_guidance_steps:
                    step_idx = int(recovery_step_idx)
                    if 0 <= step_idx < len(clean_guidance_steps):
                        scheduled_step = int(clean_guidance_steps[step_idx])
                        scheduled_clean_ref = (
                            clean_guidance_refs.get(int(episode_idx), {}).get(scheduled_step, None)
                        )

                use_fixed_ref = in_recovery and (
                    scheduled_clean_ref is not None or (fixed_subgoal_ref is not None and (
                    mode == "fixation"
                    or (mode == "replan" and bool(args.replan_use_oracle_laydown_subgoal))
                    ))
                )
                fixed_ref = scheduled_clean_ref if scheduled_clean_ref is not None else (fixed_subgoal_ref if use_fixed_ref else None)
                fixed_ref_for_panel = fixed_ref
                result = run_policy_step(
                    args=args,
                    model=model,
                    env=env,
                    raw_obs=obs,
                    observation=observation,
                    task_description=task_description,
                    task_id=args.task_id,
                    episode_idx=episode_idx,
                    env_step=t,
                    subgoal_dir=pred_dir,
                    fallback_stem=stem,
                    artifact_index=artifact_counter,
                    fixed_ref=fixed_ref,
                    failure_object_name=(
                        str(failure_meta.get("failure_object_name", "") or "")
                        if (in_recovery and mode == "replan" and fixed_ref is None and bool(args.replan_keep_target_obs))
                        else ""
                    ),
                    action_chunk_override=(
                        int(args.replan_action_chunk)
                        if (in_recovery and mode == "replan" and int(args.replan_action_chunk) > 0)
                        else None
                    ),
                    reset_model=False,
                )
                artifact_counter += 1

                current_ref = build_subgoal_ref(result, model=model)
                if fixed_ref is None:
                    active_subgoal_ref = current_ref

                if in_recovery:
                    if fixed_ref is not None and mode == "fixation":
                        subgoal_source = "fixed"
                    elif scheduled_clean_ref is not None:
                        subgoal_source = "clean_guided"
                    elif fixed_ref is not None and mode == "replan":
                        subgoal_source = "oracle_fixed"
                    else:
                        subgoal_source = "replanned"
                    recovery_hashes.append(str(current_ref.get("subgoal_hash", "")))
                    recovery_panel_path = recovery_dir / f"{stem}_step{recovery_step_idx:02d}.png"
                    pred_action = np.asarray(result["pred_action"], dtype=np.float32)
                    if args.recovery_granularity == "env_step":
                        applied_action = np.asarray(pred_action[0], dtype=np.float32)
                        action_counter = 0
                        current_action = None
                    else:
                        current_action = pred_action
                        # Allow recovery to predict a longer chunk than the one we actually execute.
                        # Example: predict 50 actions, execute only the first 10, then replan again.
                        if (
                            mode == "replan"
                            and int(args.replan_action_chunk) > 0
                            and int(args.action_chunk) > 0
                            and int(pred_action.shape[0]) > int(args.action_chunk)
                        ):
                            current_action = np.asarray(pred_action[: int(args.action_chunk)], dtype=np.float32)
                        action_counter = int(current_action.shape[0])
                        applied_action = np.asarray(current_action[-action_counter], dtype=np.float32)
                    recovery_remaining = max(0, int(recovery_remaining) - 1)
                    if args.recovery_granularity == "decision" and recovery_remaining == 0:
                        force_policy_refresh = True
                    recovery_step_idx += 1
                    pending_panel_path = recovery_panel_path
                else:
                    subgoal_source = "normal"
                    current_action = np.asarray(result["pred_action"], dtype=np.float32)
                    action_counter = int(current_action.shape[0])
                    applied_action = np.asarray(current_action[-action_counter], dtype=np.float32)
                    panel_path = panel_dir / f"{stem}.png"
                    pending_panel_path = panel_path

                pending_row = {
                    "task_suite_name": args.task_suite_name,
                    "task_id": int(args.task_id),
                    "task_name": task.language,
                    "policy_instruction": str(task_description),
                    "episode_idx": int(episode_idx),
                    "seed": int(episode_idx),
                    "mode": mode,
                    "severity": severity,
                    "decision_idx": int(decision_idx),
                    "env_step": int(t),
                    "phase": step_phase,
                    "recovery_step_idx": int(recovery_step_idx - 1) if in_recovery else -1,
                    "failure_triggered": bool(failure_meta["triggered"]),
                    "failure_type": str(failure_meta.get("failure_type", args.failure_type)),
                    "failure_t_fail": int(failure_meta.get("t_fail", -1)),
                    "failure_object_name": str(failure_meta.get("failure_object_name", "")),
                    "failure_dx_m": float(failure_meta.get("failure_dx_m", 0.0) or 0.0),
                    "failure_dy_m": float(failure_meta.get("failure_dy_m", 0.0) or 0.0),
                    "failure_yaw_deg": float(failure_meta.get("failure_yaw_deg", 0.0) or 0.0),
                    "failure_gripper_dx_m": float(failure_meta.get("failure_gripper_dx_m", 0.0) or 0.0),
                    "failure_gripper_dy_m": float(failure_meta.get("failure_gripper_dy_m", 0.0) or 0.0),
                    "failure_laydown_tilt_deg": float(failure_meta.get("failure_laydown_tilt_deg", 0.0) or 0.0),
                    "failure_laydown_axis": str(failure_meta.get("failure_laydown_axis", "")),
                    "failure_laydown_yaw_deg": float(failure_meta.get("failure_laydown_yaw_deg", 0.0) or 0.0),
                    "subgoal_source": subgoal_source,
                    "subgoal_hash": str(current_ref.get("subgoal_hash", "")),
                    "subgoal_path": str(result.get("pred_subgoal_path", "")),
                    "wrist_subgoal_path": str(result.get("pred_wrist_subgoal_path", "")),
                    "subgoal_token_ids_path": str(result.get("pred_token_ids_path", "")),
                    "subgoal_save_status": str(result.get("subgoal_save_status", "")),
                    "visual_asset_path": str(best_visual_asset(result)),
                    "obs_path": str(obs_path),
                    "wrist_obs_path": str(wrist_obs_path) if wrist_obs_path.exists() else "",
                    "after_obs_path": "",
                    "after_wrist_obs_path": "",
                    "fixed_ref_path": "" if fixed_ref is None else str(fixed_ref.get("visual_asset_path", "") or fixed_ref.get("pred_subgoal_path", "")),
                    "fixed_ref_wrist_path": "" if fixed_ref is None else str(fixed_ref.get("pred_wrist_subgoal_path", "") or ""),
                    "panel_path": str(pending_panel_path),
                    "success_before_action": bool(success_before_action),
                    "success_after_action": False,
                    "executed_action": np.asarray(applied_action, dtype=np.float32).tolist(),
                }
                decision_idx += 1
            else:
                applied_action = np.asarray(current_action[-action_counter], dtype=np.float32)

            applied_action = np.asarray(applied_action, dtype=np.float32)
            obs, _, done, _ = env.step(applied_action.tolist())
            record_replay_step(applied_action, obs)

            trigger_failure = False
            trigger_meta: Dict[str, object] = {}
            if (not clean_baseline) and (not bool(failure_meta["triggered"])):
                trigger_failure, trigger_meta = evaluate_failure_trigger(
                    args=args,
                    env=env,
                    obs=obs,
                    t=int(t),
                    failure_plan=failure_plan,
                    failure_object_name=planned_failure_object_name,
                    failure_object_initial_xyz=planned_failure_object_initial_xyz,
                )
                xy_dist = trigger_meta.get("pregrasp_eef_object_xy_dist_m", None)
                if xy_dist is not None:
                    best_xy = pregrasp_debug.get("closest_xy_dist_m", None)
                    if best_xy is None or float(xy_dist) < float(best_xy):
                        pregrasp_debug["closest_xy_dist_m"] = float(xy_dist)
                        pregrasp_debug["closest_lift_m"] = float(trigger_meta.get("pregrasp_object_lift_m", 0.0) or 0.0)
                        pregrasp_debug["closest_t"] = int(t)
                        pregrasp_debug["object_name"] = str(planned_failure_object_name)

            if trigger_failure:
                failure_object_name = planned_failure_object_name or pick_failure_object_name(env)
                before_obs = base.build_observation(obs)
                before_rgb = np.asarray(before_obs["full_image"], dtype=np.uint8)
                before_path = failure_dir / f"task{args.task_id:02d}_ep{episode_idx:03d}_t{t:03d}_before.png"
                base.save_rgb(before_rgb, before_path)

                failure_type = str(failure_plan.get("failure_type", args.failure_type))
                perturb_extra_steps = 0
                meta_extra: Dict[str, object] = dict(trigger_meta)
                if failure_type == "object_xy_shift":
                    perturb = apply_object_xy_shift(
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
                    body_xy_before = np.asarray(perturb["body_xy_before"], dtype=np.float64)
                    body_xy_after = np.asarray(perturb["body_xy_after"], dtype=np.float64)
                    meta_extra = {
                        "object_joint_name": str(perturb["joint_name"]),
                        "object_qpos_before": perturb["qpos_before"],
                        "object_qpos_after": perturb["qpos_after"],
                        "object_body_xy_before": perturb["body_xy_before"],
                        "object_body_xy_after": perturb["body_xy_after"],
                        "actual_xy_delta_m": float(np.linalg.norm(body_xy_after - body_xy_before)),
                        "applied_dx_m": float(perturb.get("applied_dx_m", 0.0) or 0.0),
                        "applied_dy_m": float(perturb.get("applied_dy_m", 0.0) or 0.0),
                        "nearest_other_xy_m": float(perturb.get("nearest_other_xy_m", 0.0) or 0.0),
                        "clearance_satisfied": bool(perturb.get("clearance_satisfied", False)),
                    }
                elif failure_type == "gripper_xy_offset":
                    perturb = apply_gripper_xy_offset(
                        env=env,
                        obs_before=obs,
                        dx_m=float(failure_plan["gripper_dx_m"]),
                        dy_m=float(failure_plan["gripper_dy_m"]),
                        gain=float(args.gripper_shift_gain),
                        max_steps=int(args.gripper_shift_max_steps),
                        target_tol_m=float(args.gripper_shift_target_tol_cm) / 100.0,
                        step_callback=record_replay_step if episode_replay is not None else None,
                    )
                    obs = perturb["obs_after"]
                    perturb_extra_steps = int(perturb.get("extra_env_steps", 0) or 0)
                    done = bool(done or bool(perturb.get("done_after", False)))
                    meta_extra = {
                        "actual_gripper_xy_delta_m": float(perturb.get("actual_xy_delta_m", 0.0) or 0.0),
                        "actual_gripper_dx_m": float(perturb.get("actual_dx_m", 0.0) or 0.0),
                        "actual_gripper_dy_m": float(perturb.get("actual_dy_m", 0.0) or 0.0),
                        "gripper_eef_xy_before": perturb.get("eef_xy_before", []),
                        "gripper_eef_xy_after": perturb.get("eef_xy_after", []),
                        "gripper_actions_applied": perturb.get("actions_applied", []),
                    }
                elif failure_type == "object_laydown":
                    perturb = apply_object_laydown(
                        env=env,
                        object_name=failure_object_name,
                        tilt_deg=float(failure_plan["tilt_deg"]),
                        tilt_axis=str(failure_plan["tilt_axis"]),
                        yaw_deg=float(failure_plan.get("laydown_yaw_deg", 0.0) or 0.0),
                        lift_m=float(failure_plan["lift_m"]),
                    )
                    obs = perturb["obs_after"]
                    body_xy_before = np.asarray(perturb["body_xy_before"], dtype=np.float64)
                    body_xy_after = np.asarray(perturb["body_xy_after"], dtype=np.float64)
                    meta_extra = {
                        "object_joint_name": str(perturb["joint_name"]),
                        "object_qpos_before": perturb["qpos_before"],
                        "object_qpos_after": perturb["qpos_after"],
                        "object_body_xy_before": perturb["body_xy_before"],
                        "object_body_xy_after": perturb["body_xy_after"],
                        "actual_xy_delta_m": float(np.linalg.norm(body_xy_after - body_xy_before)),
                    }
                else:
                    raise ValueError(f"Unsupported failure_type: {failure_type}")

                after_obs = base.build_observation(obs)
                after_rgb = np.asarray(after_obs["full_image"], dtype=np.uint8)
                after_path = failure_dir / f"task{args.task_id:02d}_ep{episode_idx:03d}_t{t:03d}_after.png"
                panel_path = failure_dir / f"task{args.task_id:02d}_ep{episode_idx:03d}_t{t:03d}_panel.png"
                meta_path = failure_dir / f"task{args.task_id:02d}_ep{episode_idx:03d}_t{t:03d}_meta.json"
                base.save_rgb(after_rgb, after_path)
                save_failure_before_after_panel(before_rgb, after_rgb, panel_path, tile_size=int(args.panel_size))

                failure_meta = {
                    "triggered": True,
                    "failure_type": str(failure_type),
                    "failure_trigger_mode": str(failure_plan.get("failure_trigger", args.failure_trigger)),
                    "t_fail": int(t),
                    "before_image_path": str(before_path),
                    "after_image_path": str(after_path),
                    "panel_path": str(panel_path),
                    "meta_path": str(meta_path),
                    "failure_dx_m": float(failure_plan["dx_m"]),
                    "failure_dy_m": float(failure_plan["dy_m"]),
                    "failure_yaw_deg": float(failure_plan["yaw_deg"]),
                    "failure_gripper_dx_m": float(failure_plan.get("gripper_dx_m", 0.0) or 0.0),
                    "failure_gripper_dy_m": float(failure_plan.get("gripper_dy_m", 0.0) or 0.0),
                    "failure_laydown_tilt_deg": float(failure_plan.get("tilt_deg", 0.0) or 0.0),
                    "failure_laydown_axis": str(failure_plan.get("tilt_axis", "")),
                    "failure_laydown_yaw_deg": float(failure_plan.get("laydown_yaw_deg", 0.0) or 0.0),
                    "failure_object_name": failure_object_name,
                    "actual_xy_delta_m": 0.0,
                    "actual_gripper_xy_delta_m": 0.0,
                    "actual_gripper_dx_m": 0.0,
                    "actual_gripper_dy_m": 0.0,
                    "extra_env_steps": int(perturb_extra_steps),
                }
                failure_meta.update(meta_extra)
                Path(meta_path).write_text(json.dumps(failure_meta, indent=2), encoding="utf-8")

                if pending_row is not None:
                    pending_row.update(
                        {
                            "failure_triggered": True,
                            "failure_type": str(failure_meta.get("failure_type", args.failure_type)),
                            "failure_t_fail": int(failure_meta.get("t_fail", -1)),
                            "failure_object_name": str(failure_meta.get("failure_object_name", "")),
                            "failure_dx_m": float(failure_meta.get("failure_dx_m", 0.0) or 0.0),
                            "failure_dy_m": float(failure_meta.get("failure_dy_m", 0.0) or 0.0),
                            "failure_yaw_deg": float(failure_meta.get("failure_yaw_deg", 0.0) or 0.0),
                            "failure_gripper_dx_m": float(failure_meta.get("failure_gripper_dx_m", 0.0) or 0.0),
                            "failure_gripper_dy_m": float(failure_meta.get("failure_gripper_dy_m", 0.0) or 0.0),
                            "failure_laydown_tilt_deg": float(failure_meta.get("failure_laydown_tilt_deg", 0.0) or 0.0),
                            "failure_laydown_axis": str(failure_meta.get("failure_laydown_axis", "")),
                            "failure_laydown_yaw_deg": float(failure_meta.get("failure_laydown_yaw_deg", 0.0) or 0.0),
                        }
                    )

                if perturb_extra_steps > 0:
                    t += int(perturb_extra_steps)

                if mode == "fixation":
                    if active_subgoal_ref is None or active_subgoal_ref.get("fixed_subgoal_token_ids", None) is None:
                        raise RuntimeError("Failure triggered before a valid subgoal was available for fixation.")
                    fixed_subgoal_ref = dict(active_subgoal_ref)
                    recovery_remaining = int(args.recovery_horizon)
                    recovery_step_idx = 0
                    current_action = None
                    action_counter = 0
                    force_policy_refresh = False
                elif mode == "replan":
                    fixed_subgoal_ref = None
                    if bool(args.replan_use_oracle_laydown_subgoal) and str(failure_type) == "object_laydown":
                        oracle_ref = build_oracle_laydown_fixed_subgoal_ref(
                            args=args,
                            model=model,
                            env=env,
                            raw_obs=obs,
                            observation=after_obs,
                            object_name=failure_object_name,
                            pred_dir=pred_dir,
                            artifact_index=artifact_counter,
                            task_id=int(args.task_id),
                            episode_idx=int(episode_idx),
                        )
                        if oracle_ref is not None:
                            fixed_subgoal_ref = dict(oracle_ref)
                            artifact_counter += 1
                    recovery_remaining = int(args.recovery_horizon)
                    recovery_step_idx = 0
                    current_action = None
                    action_counter = 0

            if pending_row is not None and observation_before is not None and pending_panel_path is not None:
                # Re-render after the environment step so obs@t+1 panels do not
                # accidentally reuse a stale observation dict returned by env.step().
                obs_panel_after = base.render_current_observation(env)
                observation_after = base.build_observation(obs_panel_after)
                after_obs_path = after_obs_dir / f"{stem}_after.png"
                base.save_rgb(observation_after["full_image"], after_obs_path)
                after_wrist_obs_path = wrist_after_obs_dir / f"{stem}_after.png"
                if "wrist_image" in observation_after:
                    base.save_rgb(observation_after["wrist_image"], after_wrist_obs_path)
                save_transition_panel(
                    observation_before=observation_before,
                    result=result,
                    observation_after=observation_after,
                    out_path=pending_panel_path,
                    tile_size=int(args.panel_size),
                    phase=step_phase,
                    fixed_ref=fixed_ref_for_panel,
                )
                pending_row["after_obs_path"] = str(after_obs_path)
                pending_row["after_wrist_obs_path"] = str(after_wrist_obs_path) if after_wrist_obs_path.exists() else ""
                pending_row["panel_path"] = str(pending_panel_path)
                pending_row["success_after_action"] = bool(env.check_success())
                rows.append(pending_row)

            if current_action is not None and action_counter > 0 and ((not in_recovery) or args.recovery_granularity == "decision"):
                action_counter -= 1

            t += 1
            if done:
                break

        fixation_constant = None
        replan_generations = 0
        if recovery_hashes and mode == "fixation":
            fixation_constant = len(set(recovery_hashes)) == 1
        if recovery_hashes and mode == "replan":
            replan_generations = len(recovery_hashes)

        episode_success = bool(env.check_success())
        replay_hdf5_path = ""
        if episode_replay is not None:
            replay_hdf5_path = str(
                replay_hdf5_dir / f"task_{int(args.task_id):02d}_episode_{int(episode_idx):02d}.hdf5"
            )
            write_episode_replay_hdf5(
                Path(replay_hdf5_path),
                episode_replay,
                task_suite_name=str(args.task_suite_name),
                task_id=int(args.task_id),
                episode_idx=int(episode_idx),
                mode=str(mode),
                severity=str(severity),
                failure_type=str(args.failure_type),
                failure_t_fail=int(failure_meta.get("t_fail", -1)),
                success=episode_success,
            )

        episode_summaries.append(
            {
                "task_suite_name": args.task_suite_name,
                "task_id": int(args.task_id),
                "task_name": task.language,
                "policy_instruction": str(task_description),
                "episode_idx": int(episode_idx),
                "seed": int(episode_idx),
                "mode": mode,
                "severity": severity,
                "done": bool(done),
                "final_env_step": int(t),
                "episode_success": episode_success,
                "failure_triggered": bool(failure_meta["triggered"]),
                "failure_type": str(failure_meta.get("failure_type", args.failure_type)),
                "failure_t_fail": int(failure_meta.get("t_fail", -1)),
                "failure_object_name": str(failure_meta.get("failure_object_name", "")),
                "failure_actual_xy_delta_m": float(failure_meta.get("actual_xy_delta_m", 0.0) or 0.0),
                "failure_actual_gripper_xy_delta_m": float(failure_meta.get("actual_gripper_xy_delta_m", 0.0) or 0.0),
                "failure_laydown_tilt_deg": float(failure_meta.get("failure_laydown_tilt_deg", 0.0) or 0.0),
                "failure_laydown_axis": str(failure_meta.get("failure_laydown_axis", "")),
                "failure_laydown_yaw_deg": float(failure_meta.get("failure_laydown_yaw_deg", 0.0) or 0.0),
                "failure_before_image_path": str(failure_meta.get("before_image_path", "")),
                "failure_after_image_path": str(failure_meta.get("after_image_path", "")),
                "failure_panel_path": str(failure_meta.get("panel_path", "")),
                "failure_extra_env_steps": int(failure_meta.get("extra_env_steps", 0) or 0),
                "pregrasp_closest_xy_dist_m": pregrasp_debug.get("closest_xy_dist_m", None),
                "pregrasp_closest_lift_m": pregrasp_debug.get("closest_lift_m", None),
                "pregrasp_closest_t": int(pregrasp_debug.get("closest_t", -1) or -1),
                "pregrasp_object_name": str(pregrasp_debug.get("object_name", "")),
                "steps_after_failure": int(max(0, t - int(failure_meta.get("t_fail", t)) - 1)) if failure_meta["triggered"] else 0,
                "recovery_steps_executed": int(len(recovery_hashes)),
                "recovery_subgoal_hashes": recovery_hashes,
                "fixation_subgoal_constant": fixation_constant,
                "replan_subgoal_generations": int(replan_generations),
                "replay_hdf5_path": replay_hdf5_path,
            }
        )

        spec_summary = build_spec_summary(args, mode=mode, severity=severity, episode_summaries=episode_summaries, spec_dir=spec_dir)
        write_spec_outputs(spec_dir, rows, episode_summaries, spec_summary)

    return build_spec_summary(args, mode=mode, severity=severity, episode_summaries=episode_summaries, spec_dir=spec_dir)


def write_root_summary(out_root: Path, spec_summaries: List[Dict[str, object]], args) -> None:
    (out_root / "suite_summary.json").write_text(json.dumps(spec_summaries, indent=2), encoding="utf-8")
    with open(out_root / "suite_summary.csv", "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "mode",
                "severity",
                "failure_type",
                "recovery_granularity",
                "task_suite_name",
                "task_id",
                "task_name",
                "num_episodes",
                "num_successes",
                "success_rate",
                "num_failure_triggered",
                "fixation_constant_rate",
                "mean_replan_subgoal_generations",
                "output_dir",
            ],
        )
        writer.writeheader()
        for row in spec_summaries:
            writer.writerow(
                {
                    "mode": row.get("mode", ""),
                    "severity": row.get("severity", ""),
                    "failure_type": row.get("failure_type", ""),
                    "recovery_granularity": row.get("recovery_granularity", ""),
                    "task_suite_name": row.get("task_suite_name", ""),
                    "task_id": row.get("task_id", ""),
                    "task_name": row.get("task_name", ""),
                    "num_episodes": row.get("num_episodes", ""),
                    "num_successes": row.get("num_successes", ""),
                    "success_rate": row.get("success_rate", ""),
                    "num_failure_triggered": row.get("num_failure_triggered", ""),
                    "fixation_constant_rate": row.get("fixation_constant_rate", ""),
                    "mean_replan_subgoal_generations": row.get("mean_replan_subgoal_generations", ""),
                    "output_dir": row.get("output_dir", ""),
                }
            )
    (out_root / "run_args.json").write_text(json.dumps(vars(args), indent=2), encoding="utf-8")


def main() -> None:
    args = parse_args()
    out_root = build_output_root(args)
    out_root.mkdir(parents=True, exist_ok=True)

    modes = parse_str_list(args.modes)
    validate_modes(args, modes)
    severities = parse_str_list(args.severity_levels)
    if not args.clean_only:
        if not severities:
            raise ValueError("severity_levels must contain at least one value.")
        for severity in severities:
            if severity not in {"small", "medium"}:
                raise ValueError(f"Unsupported severity: {severity}")

    repo_root = base.get_repo_root()
    needs_segmentation_env = bool(args.replan_keep_target_obs) or bool(args.replan_draw_target_bbox_on_obs) or bool(args.replan_use_oracle_laydown_subgoal)
    if needs_segmentation_env:
        benchmark, get_libero_path, env_cls = seg_prior.ensure_segmentation_libero_imports(repo_root)
    else:
        benchmark, get_libero_path, env_cls = base.ensure_libero_imports(repo_root)
    benchmark_dict = benchmark.get_benchmark_dict()
    task_suite = benchmark_dict[args.task_suite_name]()
    if args.task_id < 0 or args.task_id >= task_suite.n_tasks:
        raise ValueError(f"task_id out of range: {args.task_id}")
    task = task_suite.get_task(args.task_id)
    initial_states = task_suite.get_task_init_states(args.task_id)
    episode_indices = get_episode_indices(args, total=len(initial_states))
    if not episode_indices:
        raise ValueError("No episode indices selected.")

    if needs_segmentation_env:
        env, task_description = seg_prior.get_segmentation_libero_env(
            task,
            args.resolution,
            get_libero_path,
            env_cls,
        )
    else:
        env, task_description = base.get_libero_env(task, args.resolution, get_libero_path, env_cls)
    task_description = str(args.instruction_override).strip() or str(task_description)

    spec_summaries: List[Dict[str, object]] = []
    specs: List[Tuple[str, str]] = []
    if args.clean_only:
        specs.append(("clean", "none"))
    else:
        for mode in modes:
            if mode == "clean":
                specs.append(("clean", "none"))
            else:
                for severity in severities:
                    specs.append((mode, severity))
    if bool(args.include_clean_baseline) and ("clean", "none") not in specs:
        specs.append(("clean", "none"))

    for mode, severity in specs:
        spec_dir = out_root / f"{mode}_{severity}"
        spec_dir.mkdir(parents=True, exist_ok=True)
        spec_args_dict = dict(vars(args))
        fixation_wrapper_module = str(args.fixation_wrapper_module).strip()
        if mode == "fixation" and fixation_wrapper_module:
            spec_args_dict["wrapper_module"] = fixation_wrapper_module
        if mode == "replan" and str(args.replan_clean_subgoal_dir).strip():
            spec_args_dict["wrapper_module"] = fixation_wrapper_module or "model_wrapper_emu_fixation"
        spec_args = argparse.Namespace(**spec_args_dict)
        model = base.build_model(spec_args, spec_dir / "_bootstrap_pred_subgoals")
        summary = run_spec(
            args=spec_args,
            task=task,
            task_description=task_description,
            initial_states=initial_states,
            episode_indices=episode_indices,
            mode=mode,
            severity=severity,
            env=env,
            model=model,
            spec_dir=spec_dir,
        )
        spec_summaries.append(summary)
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    env.close()
    write_root_summary(out_root, spec_summaries, args)
    print((out_root / "suite_summary.json").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()

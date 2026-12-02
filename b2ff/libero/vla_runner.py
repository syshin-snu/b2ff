#!/usr/bin/env python3
"""
Run one-step LIBERO-10 inference on recolored observations and save predicted subgoal images.

The script:
1. Loads a LIBERO-10 task/episode initial state.
2. Waits for the scene to settle with dummy actions.
3. Recolors the observation image before model input.
4. Runs one-step inference and saves the predicted subgoal image.
5. Optionally runs the same sample with the original observation for comparison.
"""

from b2ff import paths
import argparse
import csv
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageDraw
import torch

os.environ.setdefault("NUMBA_DISABLE_JIT", "1")
os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
os.environ.setdefault("MUJOCO_GL", "egl")
if "CUDA_VISIBLE_DEVICES" in os.environ and "," not in os.environ["CUDA_VISIBLE_DEVICES"]:
    os.environ.setdefault("EGL_VISIBLE_DEVICES", "0")


def parse_int_list(text: str) -> Optional[List[int]]:
    if text.strip() == "":
        return None
    return [int(x.strip()) for x in text.split(",") if x.strip()]


def parse_rgb_triplet(text: str) -> Tuple[int, int, int]:
    parts = [int(x.strip()) for x in text.split(",") if x.strip()]
    if len(parts) != 3:
        raise ValueError(f"Expected RGB triplet like '0,255,0', got: {text}")
    return tuple(int(np.clip(x, 0, 255)) for x in parts)


def get_repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def ensure_libero_imports(repo_root: Path):
    libero_root = repo_root / "reference" / "LIBERO"
    if libero_root.as_posix() not in sys.path:
        sys.path.insert(0, libero_root.as_posix())

    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv

    return benchmark, get_libero_path, OffScreenRenderEnv


def ensure_model_imports(repo_root: Path, module_name: str = "model_wrapper_emu"):
    emu3_dir = repo_root / "reference" / "Emu3"
    if emu3_dir.as_posix() not in sys.path:
        sys.path.insert(0, emu3_dir.as_posix())

    model_dir = repo_root / "reference" / "RoboVLMs" / "eval" / "libero"
    if model_dir.as_posix() not in sys.path:
        sys.path.insert(0, model_dir.as_posix())

    import importlib

    model_module = importlib.import_module(module_name)
    return model_module.EmuVLAModel_i_ia_dis, model_module.EmuVLAModel_i_ia_dis_2stage


def get_libero_env(task, resolution: int, get_libero_path, offscreen_env_cls):
    task_bddl_file = os.path.join(
        get_libero_path("bddl_files"), task.problem_folder, task.bddl_file
    )
    env = offscreen_env_cls(
        bddl_file_name=task_bddl_file,
        camera_heights=resolution,
        camera_widths=resolution,
    )
    env.seed(0)
    return env, task.language


def get_libero_dummy_action() -> List[float]:
    return [0, 0, 0, 0, 0, 0, -1]


def get_libero_image(obs) -> np.ndarray:
    img = obs["agentview_image"]
    return img[::-1, ::-1]


def get_libero_wrist_image(obs) -> np.ndarray:
    img = obs["robot0_eye_in_hand_image"]
    return img[::-1, ::-1]


def build_observation(obs) -> Dict[str, np.ndarray]:
    return {
        "full_image": get_libero_image(obs),
        "wrist_image": get_libero_wrist_image(obs),
    }


def get_wrapped_sim_env(env):
    return getattr(env, "env", env)


def iter_named_geoms(model):
    for geom_id in range(int(model.ngeom)):
        name = ""
        if hasattr(model, "geom_id2name"):
            name = model.geom_id2name(geom_id) or ""
        elif hasattr(model, "geom_names"):
            names = getattr(model, "geom_names")
            if geom_id < len(names):
                name = names[geom_id] or ""
        yield geom_id, name


def get_geom_body_name(model, geom_id: int) -> str:
    if not hasattr(model, "geom_bodyid"):
        return ""
    body_id = int(model.geom_bodyid[geom_id])
    if hasattr(model, "body_id2name"):
        return model.body_id2name(body_id) or ""
    if hasattr(model, "body_names"):
        names = getattr(model, "body_names")
        if body_id < len(names):
            return names[body_id] or ""
    return ""


def get_geom_mesh_name(model, geom_id: int) -> str:
    if not hasattr(model, "geom_dataid"):
        return ""
    mesh_id = int(model.geom_dataid[geom_id])
    if mesh_id < 0:
        return ""
    if hasattr(model, "mesh_id2name"):
        return model.mesh_id2name(mesh_id) or ""
    if hasattr(model, "mesh_names"):
        names = getattr(model, "mesh_names")
        if mesh_id < len(names):
            return names[mesh_id] or ""
    return ""


def get_geom_mat_id(model, geom_id: int) -> int:
    if not hasattr(model, "geom_matid"):
        return -1
    mat_id = int(model.geom_matid[geom_id])
    return mat_id if mat_id >= 0 else -1


def get_geom_visual_keys(model, geom_id: int) -> Tuple[str, str, str]:
    geom_name = ""
    if hasattr(model, "geom_id2name"):
        geom_name = model.geom_id2name(geom_id) or ""
    elif hasattr(model, "geom_names"):
        names = getattr(model, "geom_names")
        if geom_id < len(names):
            geom_name = names[geom_id] or ""
    body_name = get_geom_body_name(model, geom_id)
    mesh_name = get_geom_mesh_name(model, geom_id)
    return geom_name, body_name, mesh_name


def is_gripper_visual_geom(model, geom_id: int) -> bool:
    geom_name, body_name, mesh_name = get_geom_visual_keys(model, geom_id)
    fields = [geom_name, body_name, mesh_name]
    low_fields = [x.lower().strip() for x in fields if x]
    if not low_fields:
        return False
    if any("collision" in x for x in low_fields):
        return False
    if any(x in {"hand_visual", "finger1_visual", "finger2_visual"} for x in low_fields):
        return True
    if any("gripper" in x for x in low_fields):
        return True
    if any("hand" in x for x in low_fields):
        return True
    if any("finger" in x for x in low_fields):
        return True
    return False


_PANDA_ARM_BODY_RE = re.compile(r"(?:^|.*_)link[0-7]$")
_PANDA_ARM_MESH_RE = re.compile(r"(?:^|.*_)link[0-7]_vis(?:_\d+)?$")


def is_arm_visual_geom(model, geom_id: int) -> bool:
    geom_name, body_name, mesh_name = get_geom_visual_keys(model, geom_id)
    low_geom = geom_name.lower().strip()
    low_body = body_name.lower().strip()
    low_mesh = mesh_name.lower().strip()
    low_fields = [x for x in (low_geom, low_body, low_mesh) if x]
    if not low_fields:
        return False
    if any("collision" in x for x in low_fields):
        return False
    if _PANDA_ARM_BODY_RE.match(low_body):
        return True
    if _PANDA_ARM_MESH_RE.match(low_geom):
        return True
    if _PANDA_ARM_MESH_RE.match(low_mesh):
        return True
    return False


def apply_env_robot_color(
    env,
    target_rgb: Tuple[int, int, int],
    alpha: float,
    scope: str = "gripper",
) -> Dict[str, List[Tuple[int, np.ndarray]]]:
    sim_env = get_wrapped_sim_env(env)
    model = sim_env.sim.model
    scope = str(scope).lower().strip()
    include_gripper = scope in {"gripper", "robot"}
    include_arm = scope in {"arm", "robot"}
    if not (include_gripper or include_arm):
        raise ValueError(f"Unsupported env recolor scope: {scope}")
    target_rgba = np.array(
        [
            float(target_rgb[0]) / 255.0,
            float(target_rgb[1]) / 255.0,
            float(target_rgb[2]) / 255.0,
            float(np.clip(alpha, 0.0, 1.0)),
        ],
        dtype=np.float32,
    )

    geom_backups: List[Tuple[int, np.ndarray]] = []
    mat_backups: List[Tuple[int, np.ndarray]] = []
    seen_mat_ids = set()
    for geom_id, _ in iter_named_geoms(model):
        matches_gripper = include_gripper and is_gripper_visual_geom(model, geom_id)
        matches_arm = include_arm and is_arm_visual_geom(model, geom_id)
        if not (matches_gripper or matches_arm):
            continue
        geom_backups.append((geom_id, np.array(model.geom_rgba[geom_id], dtype=np.float32).copy()))
        model.geom_rgba[geom_id] = target_rgba

        mat_id = get_geom_mat_id(model, geom_id)
        if hasattr(model, "mat_rgba") and mat_id >= 0 and mat_id not in seen_mat_ids:
            mat_backups.append((mat_id, np.array(model.mat_rgba[mat_id], dtype=np.float32).copy()))
            model.mat_rgba[mat_id] = target_rgba
            seen_mat_ids.add(mat_id)
    return {"geom_rgba": geom_backups, "mat_rgba": mat_backups}


def apply_env_gripper_color(
    env,
    target_rgb: Tuple[int, int, int],
    alpha: float,
) -> Dict[str, List[Tuple[int, np.ndarray]]]:
    return apply_env_robot_color(env, target_rgb=target_rgb, alpha=alpha, scope="gripper")


def restore_env_geom_rgba(env, backups) -> None:
    if not backups:
        return
    sim_env = get_wrapped_sim_env(env)
    model = sim_env.sim.model
    if isinstance(backups, dict):
        for mat_id, rgba in backups.get("mat_rgba", []):
            model.mat_rgba[int(mat_id)] = np.asarray(rgba, dtype=np.float32)
        for geom_id, rgba in backups.get("geom_rgba", []):
            model.geom_rgba[int(geom_id)] = np.asarray(rgba, dtype=np.float32)
        return
    for geom_id, rgba in backups:
        model.geom_rgba[int(geom_id)] = np.asarray(rgba, dtype=np.float32)


def render_current_observation(env):
    sim_env = get_wrapped_sim_env(env)
    sim_env.sim.forward()
    if hasattr(sim_env, "_post_process"):
        sim_env._post_process()
    if hasattr(sim_env, "_update_observables"):
        sim_env._update_observables(force=True)
    try:
        return sim_env._get_observations(force_update=True)
    except TypeError:
        return sim_env._get_observations()


def render_observation_with_env_color(
    env,
    target_rgb: Tuple[int, int, int],
    alpha: float,
    scope: str = "gripper",
) -> Dict[str, np.ndarray]:
    backups = apply_env_robot_color(env, target_rgb=target_rgb, alpha=alpha, scope=scope)
    try:
        return build_observation(render_current_observation(env))
    finally:
        restore_env_geom_rgba(env, backups)


def render_observation_with_env_gripper_color(
    env,
    target_rgb: Tuple[int, int, int],
    alpha: float,
) -> Dict[str, np.ndarray]:
    return render_observation_with_env_color(env, target_rgb=target_rgb, alpha=alpha, scope="gripper")


def recolor_rgb(
    image: np.ndarray,
    mode: str,
    hue_shift_deg: float,
    saturation_boost: int,
    min_saturation: int,
    min_value: int,
    palette_mix: float,
    swap_white_pixels: bool,
    white_target_rgb: Tuple[int, int, int],
    white_min_value: int,
    white_max_chroma: int,
    white_mix: float,
) -> np.ndarray:
    arr = np.asarray(image, dtype=np.uint8)
    if mode == "channel_swap":
        out = arr[..., [2, 0, 1]].copy()
    else:
        hsv = np.asarray(Image.fromarray(arr, mode="RGB").convert("HSV"), dtype=np.uint8).copy()
        mask = (hsv[..., 1] >= int(min_saturation)) & (hsv[..., 2] >= int(min_value))

        if mode == "invert":
            out = arr.copy()
            out[mask] = 255 - out[mask]
        elif mode == "hue_shift":
            shift = int(round((float(hue_shift_deg) % 360.0) * 255.0 / 360.0)) % 256
            hue = hsv[..., 0].astype(np.uint16)
            hue[mask] = (hue[mask] + shift) % 256
            hsv[..., 0] = hue.astype(np.uint8)
            if saturation_boost != 0:
                sat = hsv[..., 1].astype(np.int16)
                sat[mask] = np.clip(sat[mask] + int(saturation_boost), 0, 255)
                hsv[..., 1] = sat.astype(np.uint8)
            out = np.asarray(Image.fromarray(hsv, mode="HSV").convert("RGB"), dtype=np.uint8)
        elif mode == "palette_swap":
            palette = np.array(
                [
                    [0, 255, 255],
                    [255, 0, 255],
                    [128, 255, 0],
                    [255, 208, 0],
                    [64, 96, 255],
                    [255, 64, 64],
                ],
                dtype=np.float32,
            )
            idx = ((hsv[..., 0].astype(np.int32) * len(palette)) // 256 + 2) % len(palette)
            out = arr.astype(np.float32).copy()
            value_scale = (hsv[..., 2].astype(np.float32) / 255.0)[..., None]
            target = palette[idx] * (0.45 + 0.55 * value_scale)
            mix = float(np.clip(palette_mix, 0.0, 1.0))
            out[mask] = ((1.0 - mix) * out[mask]) + (mix * target[mask])
            out = np.clip(out, 0, 255).astype(np.uint8)
        else:
            raise ValueError(f"Unsupported recolor mode: {mode}")

    if swap_white_pixels:
        out_f = out.astype(np.float32)
        base_arr = arr.astype(np.int16)
        chroma = base_arr.max(axis=-1) - base_arr.min(axis=-1)
        value = base_arr.mean(axis=-1)
        white_mask = (value >= int(white_min_value)) & (chroma <= int(white_max_chroma))
        white_color = np.asarray(white_target_rgb, dtype=np.float32)
        mix = float(np.clip(white_mix, 0.0, 1.0))
        out_f[white_mask] = ((1.0 - mix) * out_f[white_mask]) + (mix * white_color)
        out = np.clip(out_f, 0, 255).astype(np.uint8)

    return out


def recolor_observation(
    observation: Dict[str, np.ndarray],
    mode: str,
    hue_shift_deg: float,
    saturation_boost: int,
    min_saturation: int,
    min_value: int,
    palette_mix: float,
    swap_white_pixels: bool,
    white_target_rgb: Tuple[int, int, int],
    white_min_value: int,
    white_max_chroma: int,
    white_mix: float,
) -> Dict[str, np.ndarray]:
    recolored = {
        "full_image": recolor_rgb(
            observation["full_image"],
            mode=mode,
            hue_shift_deg=hue_shift_deg,
            saturation_boost=saturation_boost,
            min_saturation=min_saturation,
            min_value=min_value,
            palette_mix=palette_mix,
            swap_white_pixels=swap_white_pixels,
            white_target_rgb=white_target_rgb,
            white_min_value=white_min_value,
            white_max_chroma=white_max_chroma,
            white_mix=white_mix,
        )
    }
    if "wrist_image" in observation:
        recolored["wrist_image"] = recolor_rgb(
            observation["wrist_image"],
            mode=mode,
            hue_shift_deg=hue_shift_deg,
            saturation_boost=saturation_boost,
            min_saturation=min_saturation,
            min_value=min_value,
            palette_mix=palette_mix,
            swap_white_pixels=swap_white_pixels,
            white_target_rgb=white_target_rgb,
            white_min_value=white_min_value,
            white_max_chroma=white_max_chroma,
            white_mix=white_mix,
        )
    return recolored


def save_rgb(array: np.ndarray, path: Path) -> None:
    Image.fromarray(np.asarray(array, dtype=np.uint8), mode="RGB").save(path)


def save_missing_subgoal(obs_rgb: np.ndarray, out_path: Path) -> None:
    img = Image.fromarray(obs_rgb, mode="RGB")
    draw = ImageDraw.Draw(img)
    draw.rectangle([(0, 0), (img.width - 1, 22)], fill=(0, 0, 0))
    draw.text((4, 4), "NO_SUBGOAL", fill=(255, 96, 96))
    img.save(out_path)


def load_panel_image(source, size: int) -> Image.Image:
    if isinstance(source, np.ndarray):
        img = Image.fromarray(np.asarray(source, dtype=np.uint8), mode="RGB")
    else:
        source_path = Path(str(source))
        if str(source).strip() == "" or (not source_path.exists()) or source_path.is_dir():
            img = Image.new("RGB", (size, size), (0, 0, 0))
        else:
            img = Image.open(source_path).convert("RGB")
    return img.resize((size, size), Image.BILINEAR)


def save_labeled_panel(items: Sequence[Tuple[str, object]], out_path: Path, tile_size: int) -> None:
    label_h = 24
    panel = Image.new("RGB", (tile_size * len(items), tile_size + label_h), (12, 12, 12))
    draw = ImageDraw.Draw(panel)
    for idx, (label, source) in enumerate(items):
        x0 = idx * tile_size
        tile = load_panel_image(source, tile_size)
        panel.paste(tile, (x0, label_h))
        draw.rectangle([(x0, 0), (x0 + tile_size - 1, label_h - 1)], fill=(0, 0, 0))
        draw.text((x0 + 6, 5), label, fill=(240, 240, 240))
    panel.save(out_path)


def build_output_root(args) -> Path:
    if args.output_dir:
        return Path(args.output_dir).expanduser().resolve()
    stamp = time.strftime("%Y%m%d_%H%M%S")
    return Path(__file__).resolve().parent / "outputs" / f"libero10_onestep_color_swap_{stamp}"


def wait_for_image_queue(model) -> None:
    if hasattr(model, "image_save_queue") and model.image_save_queue is not None:
        try:
            model.image_save_queue.join()
        except Exception:
            pass


def derive_unmask_artifacts(pred_subgoal_path: Path) -> Dict[str, str]:
    if not pred_subgoal_path.exists():
        return {
            "unmask_order_path": "",
            "unmask_progress_path": "",
            "unmask_progress_on_input_path": "",
            "unmask_progress_on_subgoal_path": "",
            "unmask_gif_path": "",
            "unmask_summary_path": "",
        }

    stem = pred_subgoal_path.stem
    if "_subgoal_" not in stem:
        return {
            "unmask_order_path": "",
            "unmask_progress_path": "",
            "unmask_progress_on_input_path": "",
            "unmask_progress_on_subgoal_path": "",
            "unmask_gif_path": "",
            "unmask_summary_path": "",
        }

    unmask_stem = stem.replace("_subgoal_", "_subgoal_unmask_", 1)
    candidates = {
        "unmask_order_path": pred_subgoal_path.with_name(f"{unmask_stem}_order.png"),
        "unmask_progress_path": pred_subgoal_path.with_name(f"{unmask_stem}_progress.png"),
        "unmask_progress_on_input_path": pred_subgoal_path.with_name(f"{unmask_stem}_progress_on_input.png"),
        "unmask_progress_on_subgoal_path": pred_subgoal_path.with_name(f"{unmask_stem}_progress_on_subgoal.png"),
        "unmask_gif_path": pred_subgoal_path.with_name(f"{unmask_stem}_progress.gif"),
        "unmask_summary_path": pred_subgoal_path.with_name(f"{unmask_stem}_summary.json"),
    }
    return {
        key: str(path) if path.exists() else ""
        for key, path in candidates.items()
    }


def derive_unmask_artifacts_by_index(
    save_dir: Path,
    task_id: Optional[int],
    episode_idx: Optional[int],
    subgoal_index: Optional[int],
) -> Dict[str, str]:
    if subgoal_index is None:
        return {
            "unmask_order_path": "",
            "unmask_progress_path": "",
            "unmask_progress_on_input_path": "",
            "unmask_progress_on_subgoal_path": "",
            "unmask_gif_path": "",
            "unmask_summary_path": "",
        }

    if task_id is not None and episode_idx is not None:
        unmask_stem = f"task{int(task_id):02d}_ep{int(episode_idx):03d}_subgoal_unmask_{int(subgoal_index):03d}"
    elif episode_idx is not None:
        unmask_stem = f"ep{int(episode_idx):03d}_subgoal_unmask_{int(subgoal_index):03d}"
    else:
        unmask_stem = f"subgoal_unmask_{int(subgoal_index):03d}"

    candidates = {
        "unmask_order_path": save_dir / f"{unmask_stem}_order.png",
        "unmask_progress_path": save_dir / f"{unmask_stem}_progress.png",
        "unmask_progress_on_input_path": save_dir / f"{unmask_stem}_progress_on_input.png",
        "unmask_progress_on_subgoal_path": save_dir / f"{unmask_stem}_progress_on_subgoal.png",
        "unmask_gif_path": save_dir / f"{unmask_stem}_progress.gif",
        "unmask_summary_path": save_dir / f"{unmask_stem}_summary.json",
    }
    return {
        key: str(path) if path.exists() else ""
        for key, path in candidates.items()
    }


def run_one_step(
    model,
    observation: Dict[str, np.ndarray],
    task_description: str,
    task_id: int,
    episode_idx: int,
    env_step: int,
    use_gripper: bool,
    subgoal_dir: Path,
    fallback_stem: str,
    artifact_index: Optional[int] = None,
    runtime_overrides: Optional[Dict[str, object]] = None,
    reset_model: bool = True,
):
    if reset_model:
        model.reset()
    transient_override_fields = [
        "current_fixed_visual_token_ids",
        "current_fixed_subgoal_token_ids",
        "current_fixed_subgoal_image_path",
        "current_fixed_subgoal_wrist_image_path",
        "current_fixed_subgoal_token_ids_path",
        "current_fixed_subgoal_index",
        "current_fixed_subgoal_token_count",
        "current_image_edit_mask_tokens",
        "current_wrist_image_edit_mask_tokens",
        "current_background_edit_mask_tokens",
        "current_wrist_background_edit_mask_tokens",
        "current_non_edit_mask_tokens",
        "current_wrist_non_edit_mask_tokens",
        "current_progressive_non_edit_mask_tokens",
        "current_wrist_progressive_non_edit_mask_tokens",
    ]
    for field in transient_override_fields:
        if hasattr(model, field):
            current_value = getattr(model, field)
            if isinstance(current_value, str):
                setattr(model, field, "")
            elif isinstance(current_value, (int, np.integer)):
                setattr(model, field, 0)
            else:
                setattr(model, field, None)
    if runtime_overrides:
        for key, value in runtime_overrides.items():
            setattr(model, key, value)
    if artifact_index is not None:
        model.count = int(artifact_index)
    model.use_gripper = bool(use_gripper)
    model.current_task_id = int(task_id)
    model.current_episode = int(episode_idx)
    model.current_step = int(env_step)
    model.current_task_description = str(task_description)
    model.image_save_dir = str(subgoal_dir)
    if hasattr(model, "last_subgoal_index"):
        model.last_subgoal_index = None
    if hasattr(model, "last_subgoal_image_path"):
        model.last_subgoal_image_path = ""
    if hasattr(model, "last_subgoal_wrist_image_path"):
        model.last_subgoal_wrist_image_path = ""
    if hasattr(model, "last_subgoal_prob_path"):
        model.last_subgoal_prob_path = ""
    if hasattr(model, "last_subgoal_token_ids_path"):
        model.last_subgoal_token_ids_path = ""
    if hasattr(model, "last_subgoal_token_count"):
        model.last_subgoal_token_count = 0

    pred_action = np.asarray(model.step(observation, task_description), dtype=np.float32)
    wait_for_image_queue(model)

    pred_subgoal_raw = str(getattr(model, "last_subgoal_image_path", "") or "").strip()
    pred_subgoal_path = Path(pred_subgoal_raw) if pred_subgoal_raw else None
    if pred_subgoal_path is None or (not pred_subgoal_path.exists()) or pred_subgoal_path.is_dir():
        pred_subgoal_path = subgoal_dir / f"{fallback_stem}_fallback.png"
        save_missing_subgoal(observation["full_image"], pred_subgoal_path)

    pred_prob_path = str(getattr(model, "last_subgoal_prob_path", "") or "")
    if pred_prob_path and not Path(pred_prob_path).exists():
        pred_prob_path = ""
    pred_wrist_subgoal_path = str(getattr(model, "last_subgoal_wrist_image_path", "") or "")
    if pred_wrist_subgoal_path and not Path(pred_wrist_subgoal_path).exists():
        pred_wrist_subgoal_path = ""
    pred_token_ids_path = str(getattr(model, "last_subgoal_token_ids_path", "") or "")
    if pred_token_ids_path and not Path(pred_token_ids_path).exists():
        pred_token_ids_path = ""

    unmask_artifacts = derive_unmask_artifacts(pred_subgoal_path)
    if not any(unmask_artifacts.values()):
        unmask_artifacts = derive_unmask_artifacts_by_index(
            save_dir=subgoal_dir,
            task_id=getattr(model, "current_task_id", None),
            episode_idx=getattr(model, "current_episode", None),
            subgoal_index=getattr(model, "last_subgoal_index", None),
        )

    return {
        "pred_action": pred_action,
        "pred_subgoal_path": str(pred_subgoal_path),
        "pred_wrist_subgoal_path": pred_wrist_subgoal_path,
        "pred_prob_path": pred_prob_path,
        "pred_token_ids_path": pred_token_ids_path,
        "subgoal_token_count": int(getattr(model, "last_subgoal_token_count", 0) or 0),
        "subgoal_save_status": str(getattr(model, "last_subgoal_save_status", "") or ""),
        **unmask_artifacts,
    }


def build_model(args, recolor_subgoal_dir: Path):
    repo_root = get_repo_root()
    wrapper_module = str(getattr(args, "wrapper_module", "model_wrapper_emu") or "model_wrapper_emu")
    model_cls_1stage, model_cls_2stage = ensure_model_imports(repo_root, module_name=wrapper_module)

    if args.device != "cuda":
        raise RuntimeError("This script currently supports only --device cuda.")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required, but torch.cuda.is_available() returned False.")

    model_cls = model_cls_2stage if args.model_variant == "2stage" else model_cls_1stage
    model_kwargs = dict(
        emu_hub=args.emu_hub,
        vq_hub=args.vq_hub,
        vision_hub=args.vision_hub,
        device=args.device,
        window_size=1,
        fast_path=args.fast_path,
        debug_image=True,
        image_save_dir=str(recolor_subgoal_dir),
        denoise_steps=args.denoise_steps,
        action_chunk=args.action_chunk,
        max_action_len=70,
        use_norm_single=args.use_libero10_norm,
        subgoal_extract_mode=args.subgoal_extract_mode,
        trace_unmask=args.trace_unmask,
        trace_unmask_gif=(not args.trace_unmask_no_gif),
    )
    if args.model_variant == "2stage":
        model_kwargs["image_steps"] = args.image_steps
        model_kwargs["action_steps"] = args.action_steps
    return model_cls(**model_kwargs)


def parse_args():
    parser = argparse.ArgumentParser(
        description="LIBERO-10 one-step inference using the original model_wrapper_emu backend."
    )
    parser.add_argument(
        "--task_suite_name",
        type=str,
        default="libero_10",
        choices=["libero_spatial", "libero_object", "libero_goal", "libero_10", "libero_90"],
    )
    parser.add_argument("--task_ids", type=str, default="", help="Comma-separated task ids. Empty means start from 0.")
    parser.add_argument("--episode_indices", type=str, default="", help="Comma-separated episode indices.")
    parser.add_argument("--num_trials_per_task", type=int, default=1)
    parser.add_argument("--max_tasks", type=int, default=1)
    parser.add_argument("--max_samples", type=int, default=1)
    parser.add_argument("--num_steps_wait", type=int, default=10)
    parser.add_argument("--resolution", type=int, default=256)
    parser.add_argument("--panel_size", type=int, default=256)
    parser.add_argument("--disable_gripper", action="store_true")
    parser.add_argument("--also_run_original", action="store_true", help="Also run one-step inference on the original observation.")

    parser.add_argument("--recolor_mode", type=str, default="palette_swap", choices=["palette_swap", "hue_shift", "channel_swap", "invert"])
    parser.add_argument("--hue_shift_deg", type=float, default=180.0)
    parser.add_argument("--saturation_boost", type=int, default=64)
    parser.add_argument("--min_saturation", type=int, default=10)
    parser.add_argument("--min_value", type=int, default=20)
    parser.add_argument("--palette_mix", type=float, default=0.85)
    parser.add_argument("--swap_white_pixels", action="store_true", help="Also recolor bright low-chroma pixels such as white robot parts.")
    parser.add_argument("--white_target_rgb", type=str, default="0,255,0", help="Target RGB for white-pixel swap, e.g. 0,255,0.")
    parser.add_argument("--white_min_value", type=int, default=180, help="Minimum brightness for white-pixel swap.")
    parser.add_argument("--white_max_chroma", type=int, default=35, help="Maximum channel spread for white-pixel swap.")
    parser.add_argument("--white_mix", type=float, default=1.0, help="Blend ratio for white-pixel swap.")
    parser.add_argument(
        "--env_swap_parts",
        "--env_swap_gripper",
        dest="env_swap_parts",
        action="store_true",
        help="Temporarily recolor selected robot visual geoms in the simulator before rendering the recolored observation.",
    )
    parser.add_argument(
        "--env_swap_scope",
        type=str,
        default="robot",
        choices=["gripper", "arm", "robot"],
        help="Which robot visuals to recolor in the simulator. Default is robot=arm+gripper.",
    )
    parser.add_argument(
        "--env_swap_target_rgb",
        "--env_gripper_target_rgb",
        dest="env_swap_target_rgb",
        type=str,
        default="0,255,0",
        help="Target RGB for simulator-side robot-part recolor, e.g. 0,255,0.",
    )
    parser.add_argument(
        "--env_swap_alpha",
        "--env_gripper_alpha",
        dest="env_swap_alpha",
        type=float,
        default=1.0,
        help="Alpha for simulator-side robot-part recolor.",
    )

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
    parser.add_argument("--model_variant", type=str, default="1stage", choices=["1stage", "2stage"])
    parser.add_argument(
        "--subgoal_extract_mode",
        type=str,
        default="boundary_repair",
        choices=["boundary_repair", "legacy_positional", "legacy_onestage_layout"],
    )
    parser.add_argument("--denoise_steps", type=int, default=72)
    parser.add_argument("--action_chunk", type=int, default=10)
    parser.add_argument("--image_steps", type=int, default=32)
    parser.add_argument("--action_steps", type=int, default=12)
    parser.add_argument("--use_libero10_norm", action="store_true")
    parser.add_argument("--trace_unmask", action="store_true")
    parser.add_argument("--trace_unmask_no_gif", action="store_true")

    parser.add_argument("--output_dir", type=str, default="")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out_root = build_output_root(args)
    white_target_rgb = parse_rgb_triplet(args.white_target_rgb)
    env_swap_target_rgb = parse_rgb_triplet(args.env_swap_target_rgb)

    input_orig_dir = out_root / "inputs" / "original"
    input_recolor_dir = out_root / "inputs" / "recolored"
    wrist_orig_dir = out_root / "wrist_inputs" / "original"
    wrist_recolor_dir = out_root / "wrist_inputs" / "recolored"
    pred_orig_dir = out_root / "pred_subgoals" / "original"
    pred_recolor_dir = out_root / "pred_subgoals" / "recolored"
    panel_dir = out_root / "panels"
    for path in [
        input_orig_dir,
        input_recolor_dir,
        wrist_orig_dir,
        wrist_recolor_dir,
        pred_orig_dir,
        pred_recolor_dir,
        panel_dir,
    ]:
        path.mkdir(parents=True, exist_ok=True)

    repo_root = get_repo_root()
    benchmark, get_libero_path, offscreen_env_cls = ensure_libero_imports(repo_root)
    model = build_model(args, pred_recolor_dir)

    benchmark_dict = benchmark.get_benchmark_dict()
    task_suite = benchmark_dict[args.task_suite_name]()
    selected_task_ids = parse_int_list(args.task_ids)
    selected_episode_indices = parse_int_list(args.episode_indices)

    if selected_task_ids is None:
        selected_task_ids = list(range(min(task_suite.n_tasks, int(args.max_tasks))))

    rows = []
    sample_idx = 0

    for task_id in selected_task_ids:
        if sample_idx >= int(args.max_samples):
            break
        if task_id < 0 or task_id >= task_suite.n_tasks:
            raise ValueError(f"task_id out of range: {task_id}")

        task = task_suite.get_task(task_id)
        initial_states = task_suite.get_task_init_states(task_id)
        env, task_description = get_libero_env(task, args.resolution, get_libero_path, offscreen_env_cls)

        if selected_episode_indices is None:
            episode_indices = list(range(min(len(initial_states), int(args.num_trials_per_task))))
        else:
            episode_indices = selected_episode_indices

        for episode_idx in episode_indices:
            if sample_idx >= int(args.max_samples):
                break
            if episode_idx < 0 or episode_idx >= len(initial_states):
                raise ValueError(
                    f"episode_idx out of range for task {task_id}: {episode_idx} (num init states={len(initial_states)})"
                )

            env.reset()
            obs = env.set_init_state(initial_states[episode_idx])
            for _ in range(int(args.num_steps_wait)):
                obs, _, _, _ = env.step(get_libero_dummy_action())

            original_observation = build_observation(obs)
            recolor_source_observation = original_observation
            if args.env_swap_parts:
                recolor_source_observation = render_observation_with_env_color(
                    env=env,
                    target_rgb=env_swap_target_rgb,
                    alpha=args.env_swap_alpha,
                    scope=args.env_swap_scope,
                )
            recolored_observation = recolor_observation(
                recolor_source_observation,
                mode=args.recolor_mode,
                hue_shift_deg=args.hue_shift_deg,
                saturation_boost=args.saturation_boost,
                min_saturation=args.min_saturation,
                min_value=args.min_value,
                palette_mix=args.palette_mix,
                swap_white_pixels=args.swap_white_pixels,
                white_target_rgb=white_target_rgb,
                white_min_value=args.white_min_value,
                white_max_chroma=args.white_max_chroma,
                white_mix=args.white_mix,
            )

            stem = f"sample_{sample_idx:03d}_task{task_id:02d}_ep{episode_idx:03d}"
            original_obs_path = input_orig_dir / f"{stem}.png"
            recolored_obs_path = input_recolor_dir / f"{stem}.png"
            original_wrist_path = wrist_orig_dir / f"{stem}.png"
            recolored_wrist_path = wrist_recolor_dir / f"{stem}.png"
            save_rgb(original_observation["full_image"], original_obs_path)
            save_rgb(recolored_observation["full_image"], recolored_obs_path)
            if "wrist_image" in original_observation:
                save_rgb(original_observation["wrist_image"], original_wrist_path)
            if "wrist_image" in recolored_observation:
                save_rgb(recolored_observation["wrist_image"], recolored_wrist_path)

            orig_result = None
            if args.also_run_original:
                orig_result = run_one_step(
                    model=model,
                    observation=original_observation,
                    task_description=task_description,
                    task_id=task_id,
                    episode_idx=episode_idx,
                    env_step=args.num_steps_wait,
                    use_gripper=(not args.disable_gripper),
                    subgoal_dir=pred_orig_dir,
                    fallback_stem=f"{stem}_orig",
                )

            recolor_result = run_one_step(
                model=model,
                observation=recolored_observation,
                task_description=task_description,
                task_id=task_id,
                episode_idx=episode_idx,
                env_step=args.num_steps_wait,
                use_gripper=(not args.disable_gripper),
                subgoal_dir=pred_recolor_dir,
                fallback_stem=f"{stem}_recolor",
            )

            panel_items: List[Tuple[str, object]] = [
                ("orig obs", original_observation["full_image"]),
                ("recolor obs", recolored_observation["full_image"]),
            ]
            if orig_result is not None:
                panel_items.append(("orig subgoal", orig_result["pred_subgoal_path"]))
            panel_items.append(("recolor subgoal", recolor_result["pred_subgoal_path"]))

            panel_path = panel_dir / f"{stem}.png"
            save_labeled_panel(panel_items, panel_path, tile_size=args.panel_size)

            unmask_panel_path = ""
            if args.trace_unmask:
                unmask_items: List[Tuple[str, object]] = []
                if orig_result is not None and orig_result.get("unmask_order_path"):
                    unmask_items.append(("orig order", orig_result["unmask_order_path"]))
                if recolor_result.get("unmask_order_path"):
                    unmask_items.append(("recolor order", recolor_result["unmask_order_path"]))
                if unmask_items:
                    unmask_panel_path = str(panel_dir / f"{stem}_unmask_order.png")
                    save_labeled_panel(unmask_items, Path(unmask_panel_path), tile_size=args.panel_size)

            row = {
                "sample_idx": int(sample_idx),
                "task_id": int(task_id),
                "episode_idx": int(episode_idx),
                "env_step": int(args.num_steps_wait),
                "task_description": task_description,
                "recolor_mode": args.recolor_mode,
                "original_obs_path": str(original_obs_path),
                "recolored_obs_path": str(recolored_obs_path),
                "original_wrist_path": str(original_wrist_path) if original_wrist_path.exists() else "",
                "recolored_wrist_path": str(recolored_wrist_path) if recolored_wrist_path.exists() else "",
                "orig_pred_subgoal_path": "" if orig_result is None else str(orig_result["pred_subgoal_path"]),
                "orig_pred_prob_path": "" if orig_result is None else str(orig_result["pred_prob_path"]),
                "orig_subgoal_token_count": 0 if orig_result is None else int(orig_result["subgoal_token_count"]),
                "orig_subgoal_save_status": "" if orig_result is None else str(orig_result.get("subgoal_save_status", "")),
                "orig_unmask_order_path": "" if orig_result is None else str(orig_result.get("unmask_order_path", "")),
                "orig_unmask_progress_path": "" if orig_result is None else str(orig_result.get("unmask_progress_path", "")),
                "orig_unmask_progress_on_input_path": "" if orig_result is None else str(orig_result.get("unmask_progress_on_input_path", "")),
                "orig_unmask_progress_on_subgoal_path": "" if orig_result is None else str(orig_result.get("unmask_progress_on_subgoal_path", "")),
                "orig_unmask_gif_path": "" if orig_result is None else str(orig_result.get("unmask_gif_path", "")),
                "orig_unmask_summary_path": "" if orig_result is None else str(orig_result.get("unmask_summary_path", "")),
                "recolor_pred_subgoal_path": str(recolor_result["pred_subgoal_path"]),
                "recolor_pred_prob_path": str(recolor_result["pred_prob_path"]),
                "recolor_subgoal_token_count": int(recolor_result["subgoal_token_count"]),
                "recolor_subgoal_save_status": str(recolor_result.get("subgoal_save_status", "")),
                "recolor_unmask_order_path": str(recolor_result.get("unmask_order_path", "")),
                "recolor_unmask_progress_path": str(recolor_result.get("unmask_progress_path", "")),
                "recolor_unmask_progress_on_input_path": str(recolor_result.get("unmask_progress_on_input_path", "")),
                "recolor_unmask_progress_on_subgoal_path": str(recolor_result.get("unmask_progress_on_subgoal_path", "")),
                "recolor_unmask_gif_path": str(recolor_result.get("unmask_gif_path", "")),
                "recolor_unmask_summary_path": str(recolor_result.get("unmask_summary_path", "")),
                "panel_path": str(panel_path),
                "unmask_panel_path": unmask_panel_path,
                "orig_pred_action": None if orig_result is None else np.asarray(orig_result["pred_action"]).tolist(),
                "recolor_pred_action": np.asarray(recolor_result["pred_action"]).tolist(),
            }
            rows.append(row)
            sample_idx += 1

        env.close()

    with open(out_root / "results.json", "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=2)

    csv_fields = [
        "sample_idx",
        "task_id",
        "episode_idx",
        "env_step",
        "task_description",
        "recolor_mode",
        "original_obs_path",
        "recolored_obs_path",
        "original_wrist_path",
        "recolored_wrist_path",
        "orig_pred_subgoal_path",
        "orig_pred_prob_path",
        "orig_subgoal_token_count",
        "orig_subgoal_save_status",
        "orig_unmask_order_path",
        "orig_unmask_progress_path",
        "orig_unmask_progress_on_input_path",
        "orig_unmask_progress_on_subgoal_path",
        "orig_unmask_gif_path",
        "orig_unmask_summary_path",
        "recolor_pred_subgoal_path",
        "recolor_pred_prob_path",
        "recolor_subgoal_token_count",
        "recolor_subgoal_save_status",
        "recolor_unmask_order_path",
        "recolor_unmask_progress_path",
        "recolor_unmask_progress_on_input_path",
        "recolor_unmask_progress_on_subgoal_path",
        "recolor_unmask_gif_path",
        "recolor_unmask_summary_path",
        "panel_path",
        "unmask_panel_path",
    ]
    with open(out_root / "results.csv", "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=csv_fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in csv_fields})

    summary = {
        "task_suite_name": args.task_suite_name,
        "num_samples": int(len(rows)),
        "recolor_mode": args.recolor_mode,
        "also_run_original": bool(args.also_run_original),
        "output_dir": str(out_root),
    }
    (out_root / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (out_root / "run_args.json").write_text(json.dumps(vars(args), indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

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

import os
import re
import sys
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


_PANDA_ARM_BODY_RE = re.compile(r"(?:^|.*_)link[0-7]$")
_PANDA_ARM_MESH_RE = re.compile(r"(?:^|.*_)link[0-7]_vis(?:_\d+)?$")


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

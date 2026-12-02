"""LIBERO segmentation helpers used for object-level failure injection."""
import os
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

def ensure_segmentation_libero_imports(repo_root: Path):
    libero_root = repo_root / "reference" / "LIBERO"
    if libero_root.as_posix() not in sys.path:
        sys.path.insert(0, libero_root.as_posix())
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import SegmentationRenderEnv

    return benchmark, get_libero_path, SegmentationRenderEnv


def get_segmentation_libero_env(task, resolution: int, get_libero_path, seg_env_cls):
    task_bddl_file = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
    env = seg_env_cls(
        bddl_file_name=task_bddl_file,
        camera_heights=resolution,
        camera_widths=resolution,
        camera_segmentations=["instance", "element"],
    )
    env.seed(0)
    return env, task.language


def get_camera_segmentation(obs, camera: str, seg_type: str) -> np.ndarray:
    key = f"{camera}_segmentation_{seg_type}"
    seg = np.asarray(obs[key]).squeeze(-1)
    return seg[::-1, ::-1]


def dilate_binary_mask(mask: np.ndarray, filter_size: int) -> np.ndarray:
    filt = max(1, int(filter_size))
    if filt % 2 == 0:
        filt += 1
    if filt <= 1:
        return (np.asarray(mask) > 0).astype(np.float32)
    pil = Image.fromarray(np.asarray((np.asarray(mask) > 0).astype(np.uint8) * 255), mode="L")
    pil = pil.filter(ImageFilter.MaxFilter(size=filt))
    return (np.asarray(pil) > 0).astype(np.float32)

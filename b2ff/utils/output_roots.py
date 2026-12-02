from __future__ import annotations

import time
from pathlib import Path


from b2ff.paths import OUTPUT_ROOT as DEFAULT_MILESTONE_RUN_ROOT


def ensure_run_root(root: str | Path | None = None) -> Path:
    resolved = Path(root or DEFAULT_MILESTONE_RUN_ROOT).expanduser().resolve()
    resolved.mkdir(parents=True, exist_ok=True)
    return resolved


def default_output_dir(run_name: str, *, root: str | Path | None = None) -> Path:
    base_root = ensure_run_root(root)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    output_dir = base_root / f"{run_name}_{stamp}"
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir


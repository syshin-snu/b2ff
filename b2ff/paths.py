"""Default model/output locations. Override with environment variables (see README)."""
import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
_CKPT = REPO_ROOT / "checkpoints"

EMU_HUB = os.environ.get("B2FF_EMU_HUB", str(_CKPT / "UD-VLA_LIBERO"))  # hf: chenpyyy/UD-VLA_LIBERO
VQ_HUB = os.environ.get("B2FF_VQ_HUB", str(_CKPT / "WORLD_MODEL_POSTTRAIN"))  # hf: Yuqi1997/UniVLA
VISION_HUB = os.environ.get("B2FF_VISION_HUB", str(_CKPT / "Emu3-VisionTokenizer"))  # hf: BAAI/Emu3-VisionTokenizer
FAST_PATH = os.environ.get("B2FF_FAST_PATH", str(REPO_ROOT / "pretrain" / "fast_libero_all_t10_s50"))
OUTPUT_ROOT = Path(os.environ.get("B2FF_OUTPUT_ROOT", str(REPO_ROOT / "outputs")))

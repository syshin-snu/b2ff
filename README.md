# Back to the Familiar Future (B2FF)

Official code for **Back to the Familiar Future: Failure Recovery for VLA Policies via Pre-Imagined Milestone Selection** ([arXiv:2606.09258](https://arxiv.org/abs/2606.09258)).

B2FF is an inference-time recovery framework for a **frozen** foresight-driven VLA. Before execution it imagines a
*familiar future bank* of future-image milestones from the clean initial observation. When the robot leaves the
nominal trajectory, a recoverability-aware selector picks one milestone from a local candidate set, and the frozen VLA
denoises actions toward that fixed visual goal. The VLA weights are never updated.

This repository builds on [UD-VLA](https://github.com/OpenHelix-Team/UD-VLA) (MIT). The original UD-VLA README is kept at
[`docs/UD-VLA.md`](docs/UD-VLA.md). All B2FF code is in [`b2ff/`](b2ff).

## Code map

| Paper | Code |
|---|---|
| Eq. (1) joint / action-only denoising with a fixed subgoal | `reference/RoboVLMs/eval/libero/model_wrapper_emu_fixation.py`, `b2ff/libero/vla_runner.py` |
| Sec. 3.1 / App. A.1 familiar future bank (M = 12) | `b2ff/bank.py` |
| Sec. 3.2 candidate set, Δ = {-1, 0, +1, +2, +4} | `b2ff/bank.py` (`build_candidate_slots`) |
| Sec. 3.3 / App. C selector (projectors, Perceiver-style encoder, MLP head) | `b2ff/selector/` |
| App. D.2 stage 1: proxy temporal initialization (TCN + gap loss) | `b2ff/train/proxy.py` |
| App. D.3 counterfactual label collection | `b2ff/eval/collect_counterfactual.py`, `b2ff/libero/recovery.py` |
| App. E failure injection (gripper XY, object XY, object laydown) | `b2ff/libero/failure_injection.py`, `b2ff/libero/recovery.py` |
| App. D.4 stage 2: supervised warm start (BCE + grouped ranking) | `b2ff/train/supervised.py` |
| App. D.5 stage 3: one-step actor-critic fine-tuning (Huber critics, low-entropy actor, BC) | `b2ff/train/finetune.py`, `b2ff/rl/` |
| Selection-rule evaluation (B2FF, fixed prev/curr/near, heuristic, oracle) | `b2ff/eval/selector_eval.py` |

The online failure trigger (App. B.2), the real-robot code (App. I), and pretrained selector checkpoints are not
included in this release.

## Installation

Tested with Python 3.10, torch 2.4.0 (CUDA 12.1), transformers 4.44.0, robosuite 1.4.1, mujoco 3.3.7.

```bash
conda create -n b2ff python=3.10 -y && conda activate b2ff
git clone https://github.com/syshin-snu/b2ff.git && cd b2ff
pip install -r requirements.txt

# LIBERO: either clone it into reference/LIBERO (the code adds it to sys.path) or pip install it.
git clone https://github.com/Lifelong-Robot-Learning/LIBERO.git reference/LIBERO
pip install -e reference/LIBERO
export MUJOCO_GL=egl
```

### Models

B2FF uses the public UD-VLA LIBERO checkpoint and its tokenizers. Download them and point the environment variables at
them (or place them under `checkpoints/` with the names below).

| Variable | Default | Source |
|---|---|---|
| `B2FF_EMU_HUB` | `checkpoints/UD-VLA_LIBERO` | [chenpyyy/UD-VLA_LIBERO](https://huggingface.co/chenpyyy/UD-VLA_LIBERO) |
| `B2FF_VQ_HUB` | `checkpoints/WORLD_MODEL_POSTTRAIN` | [Yuqi1997/UniVLA `WORLD_MODEL_POSTTRAIN`](https://huggingface.co/Yuqi1997/UniVLA/tree/main/WORLD_MODEL_POSTTRAIN) |
| `B2FF_VISION_HUB` | `checkpoints/Emu3-VisionTokenizer` | [BAAI/Emu3-VisionTokenizer](https://huggingface.co/BAAI/Emu3-VisionTokenizer) |
| `B2FF_FAST_PATH` | `pretrain/fast_libero_all_t10_s50` | included (FAST action tokenizer fitted on LIBERO) |
| `B2FF_OUTPUT_ROOT` | `outputs/` | default output root |

## Pipeline

All commands run from the repository root.

### 1. Proxy temporal initialization (App. D.2)

Tokenize the LIBERO training demonstrations as in UD-VLA ([`docs/libero.md`](docs/libero.md)): 200x200 static view
(25x25 VQ tokens) and an **80x80 wrist view (10x10 tokens)**, then build the meta pickle with
`tools/pickle_gen/pickle_generation_libero.py` (point its `gripper_image` entries at the 80x80 wrist codes).

```bash
python -m b2ff.train.proxy --meta datasets/processed_data/meta/libero_all_wrist80.pkl --output_dir outputs/proxy
# -> outputs/proxy/best.pt (step/pair projectors), history.json (val/test gap and TCN ranking accuracy)
```

### 2. Counterfactual recovery labels (App. D.3, E)

For each injected failure, the frozen VLA builds the bank, then each candidate is clamped as the subgoal and rolled out
for five decision chunks. Run once per suite / failure family / severity:

```bash
python -m b2ff.eval.collect_counterfactual \
  --task_suite_name libero_object --task_ids 0,1,2,3,4,5,6,7,8,9 --episode_indices 0,1,2,3,4,5,6,7,8,9 \
  --failure_families gripper_xy_offset --num_failures_per_family 1 \
  --output_dir outputs/cf/object_gripper
# failure families: gripper_xy_offset, object_xy_shift, object_laydown; see --help for magnitude ranges

python -m b2ff.data.make_splits --collection_roots outputs/cf/* --output_dir outputs/splits
```

### 3. Selector training (App. D.4, D.5)

The scripts contain the hyper-parameters used for the paper checkpoint; extra flags are forwarded.

```bash
TRAIN=outputs/splits/train_paths_train.txt VAL=outputs/splits/train_paths_val.txt \
PROXY=outputs/proxy/best.pt OUT=outputs/selector_sup bash scripts/b2ff/2_train_supervised.sh

TRAIN=outputs/splits/train_paths_train.txt VAL=outputs/splits/train_paths_val.txt \
INIT=outputs/selector_sup/best.ckpt OUT=outputs/selector_ft bash scripts/b2ff/3_train_finetune.sh
```

### 4. Evaluation

Scores held-out recovery groups with the learned selector and with the fixed / heuristic rules and the candidate oracle,
using the recorded candidate-wise rollout outcomes:

```bash
python -m b2ff.eval.selector_eval --records_paths outputs/splits/train_paths_test.txt \
  --checkpoint outputs/selector_ft/best.ckpt --output_dir outputs/eval
# -> metrics.json: success_rate for learned / curr_only / prev_only / near_only / heuristic / oracle
```

## Citation

```bibtex
@article{shin2026b2ff,
  title   = {Back to the Familiar Future: Failure Recovery for VLA Policies via Pre-Imagined Milestone Selection},
  author  = {Shin, Suyeon and Kim, Juwon and Park, Hyeonbin and Kim, Hyunseo and Lee, Hyundo and Kim, Hyung-Sin and Zhang, Byoung-Tak},
  journal = {arXiv preprint arXiv:2606.09258},
  year    = {2026}
}
```

## License

MIT, following UD-VLA. See [LICENSE](LICENSE). We thank the authors of [UD-VLA](https://github.com/OpenHelix-Team/UD-VLA),
[Emu3](https://github.com/baaivision/Emu3), and [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO).

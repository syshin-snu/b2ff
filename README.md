<h1 align="center">
  Back to the Familiar Future: Failure Recovery for VLA Policies via Pre-Imagined Milestone Selection
</h1>
<p align="center">
  Suyeon Shin<sup>1</sup>, Juwon Kim<sup>2</sup>, Hyeonbin Park<sup>3</sup>, Hyunseo Kim<sup>1</sup>, Hyundo Lee<sup>1</sup>, Hyung-Sin Kim<sup>1,†</sup>, Byoung-Tak Zhang<sup>1,4,†</sup><br>
  <sub><sup>1</sup>Seoul National University &nbsp; <sup>2</sup>Yonsei University &nbsp; <sup>3</sup>Soongsil University &nbsp; <sup>4</sup>Tommoro Robotics</sub><br>
  <sub><sup>†</sup>Corresponding authors</sub>
</p>
<h3 align="center">
  Published in CoRL 2026
</h3>
<p align="center">
  Code for <a href="https://arxiv.org/abs/2606.09258">Back to the Familiar Future (B2FF)</a><br>
  <a href="https://syshin-snu.github.io/b2ff/">Project Page</a> · <a href="https://arxiv.org/abs/2606.09258">arXiv</a>
</p>

<br>

## Abstract
Vision-language-action (VLA) policies can deviate from nominal trajectories during manipulation, even when tasks remain physically feasible. Recovering from these deviations is challenging, as they push the policy into unfamiliar state spaces where direct re-planning frequently destabilizes action sequences. We propose Back to the Familiar Future (B2FF), a recovery framework for foresight-driven VLAs that leverages future visual conditioning as a recovery interface. Before execution, the VLA generates a milestone bank of familiar future states conditioned on the clean initial observation. At recovery time, a recoverability-aware selector selects a recovery milestone from this bank and enforces it as a fixed visual goal. This enables the VLA to robustly map off-trajectory observations back to a familiar future. On failure-injected LIBERO, under controlled recovery timing aligned with the injected failure, B2FF increases the average success rate of a baseline VLA from 56.3% to 74.0%, demonstrating that pre-imagined milestones can guide recovery without fine-tuning the low-level action generator.

## Architecture
<p align="center">
  <img src="figure_overview.png" width="1000">
</p>

## Installation & Setup

This code builds on [UD-VLA](https://github.com/OpenHelix-Team/UD-VLA). All B2FF code is in `b2ff/`; the original UD-VLA README is kept at `docs/UD-VLA.md`.

1. **Create Python Environment**
   Tested with Python 3.10, torch 2.4.0 (CUDA 12.1), transformers 4.44.0, robosuite 1.4.1, and mujoco 3.3.7.
   ```bash
   conda create -n b2ff python=3.10 -y
   conda activate b2ff
   git clone https://github.com/syshin-snu/b2ff.git && cd b2ff
   pip install -r requirements.txt
   ```

2. **Install LIBERO**
   Clone [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO) into `reference/LIBERO` and install it.
   ```bash
   git clone https://github.com/Lifelong-Robot-Learning/LIBERO.git reference/LIBERO
   pip install -e reference/LIBERO
   export MUJOCO_GL=egl
   ```

3. **Download Models**
   B2FF uses the frozen UD-VLA LIBERO policy and its tokenizers. Download [UD-VLA_LIBERO](https://huggingface.co/chenpyyy/UD-VLA_LIBERO), [WORLD_MODEL_POSTTRAIN](https://huggingface.co/Yuqi1997/UniVLA/tree/main/WORLD_MODEL_POSTTRAIN), and [Emu3-VisionTokenizer](https://huggingface.co/BAAI/Emu3-VisionTokenizer), then place them under `checkpoints/` or point the environment variables at them.
   ```bash
   export B2FF_EMU_HUB=checkpoints/UD-VLA_LIBERO
   export B2FF_VQ_HUB=checkpoints/WORLD_MODEL_POSTTRAIN
   export B2FF_VISION_HUB=checkpoints/Emu3-VisionTokenizer
   ```
   The FAST action tokenizer is included in `pretrain/fast_libero_all_t10_s50`. Outputs are written to `outputs/` by default (`B2FF_OUTPUT_ROOT`).

## Data Preparation

1. **Tokenize LIBERO Demonstrations**: Follow [`docs/libero.md`](docs/libero.md) to extract VQ tokens of the LIBERO training demonstrations (200x200 static view, **80x80 wrist view**) and build the meta pickle with `tools/pickle_gen/pickle_generation_libero.py`. This is used for proxy temporal initialization.

2. **Collect Counterfactual Recovery Labels**: Inject a failure, build the familiar future bank, and roll out the frozen VLA with each candidate milestone clamped as the subgoal. Run once per suite and failure family (`gripper_xy_offset`, `object_xy_shift`, `object_laydown`).
    ```bash
    python -m b2ff.eval.collect_counterfactual \
        --task_suite_name libero_object \
        --task_ids 0,1,2,3,4,5,6,7,8,9 --episode_indices 0,1,2,3,4,5,6,7,8,9 \
        --failure_families gripper_xy_offset --num_failures_per_family 1 \
        --output_dir outputs/cf/object_gripper
    ```

3. **Split Data**: Collect the recorded recovery groups into train/val/test lists.
    ```bash
    python -m b2ff.data.make_splits --collection_roots outputs/cf/* --output_dir outputs/splits
    ```

## Training

The milestone selector is trained in three stages while the VLA remains frozen. The scripts contain the hyper-parameters used in the paper.

1. **Proxy Temporal Initialization**
    ```bash
    python -m b2ff.train.proxy \
        --meta /path/to/your/libero_meta.pkl \
        --output_dir outputs/proxy
    ```

2. **Supervised Warm-Start**
    ```bash
    TRAIN=outputs/splits/train_paths_train.txt VAL=outputs/splits/train_paths_val.txt \
    PROXY=outputs/proxy/best.pt OUT=outputs/selector_sup \
    bash scripts/b2ff/2_train_supervised.sh
    ```

3. **Actor-Critic Fine-Tuning**
    ```bash
    TRAIN=outputs/splits/train_paths_train.txt VAL=outputs/splits/train_paths_val.txt \
    INIT=outputs/selector_sup/best.ckpt OUT=outputs/selector_ft \
    bash scripts/b2ff/3_train_finetune.sh
    ```

## Evaluation

Evaluate the trained selector on held-out recovery groups. `metrics.json` reports the recovery success rate of B2FF (`learned`) together with the fixed-milestone baselines (`prev_only`, `curr_only`, `near_only`), a heuristic rule, and the candidate oracle.
```bash
python -m b2ff.eval.selector_eval \
    --records_paths outputs/splits/train_paths_test.txt \
    --checkpoint outputs/selector_ft/best.ckpt \
    --output_dir outputs/eval
```

## Citation
If you find this work useful, please consider citing our paper:
```bibtex
@inproceedings{shin2026back,
  title={Back to the Familiar Future: Failure Recovery for VLA Policies via Pre-Imagined Milestone Selection},
  author={Shin, Suyeon and Kim, Juwon and Park, Hyeonbin and Kim, Hyunseo and Lee, Hyundo and Kim, Hyung-Sin and Zhang, Byoung-Tak},
  booktitle={Conference on Robot Learning (CoRL)},
  year={2026},
  eprint={2606.09258},
  archivePrefix={arXiv},
  url={https://arxiv.org/abs/2606.09258}
}
```

## License
This project is licensed under the MIT License. See the LICENSE file for details.

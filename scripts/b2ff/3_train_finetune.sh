#!/usr/bin/env bash
# Hyper-parameters of the paper checkpoint (only values that differ from the script defaults).
# Usage: TRAIN=train_paths.txt VAL=val_paths.txt INIT=outputs/selector_sup/best.ckpt OUT=outputs/selector_ft bash scripts/b2ff/3_train_finetune.sh
set -euo pipefail
python -m b2ff.train.finetune \
  --train_paths "$TRAIN" \
  --val_paths "$VAL" \
  --init_checkpoint "$INIT" \
  --output_dir "$OUT" \
  --freeze_step_projector \
  --pair_projector_lr_multiplier=0.3 \
  --epochs=8 \
  --lr=0.0001 \
  --reward_source=final_success \
  --critic_loss_type=huber \
  --target_entropy_scale=0.4 \
  --initial_temperature=0.05 \
  --behavior_cloning_weight=0.5 \
  --bc_target_mode=best_reward \
  --group_weight_baseline_mode=max_prev_curr_near \
  --hard_mixed_weight=1.5 \
  --all_success_weight=0.5 \
  --all_fail_weight=0.5 "$@"

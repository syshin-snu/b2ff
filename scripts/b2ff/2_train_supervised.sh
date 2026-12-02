#!/usr/bin/env bash
# Hyper-parameters of the paper checkpoint (only values that differ from the script defaults).
# Usage: TRAIN=train_paths.txt VAL=val_paths.txt PROXY=outputs/proxy/best.pt OUT=outputs/selector_sup bash scripts/b2ff/2_train_supervised.sh
set -euo pipefail
python -m b2ff.train.supervised \
  --train_paths "$TRAIN" \
  --val_paths "$VAL" \
  --init_projector_checkpoint "$PROXY" \
  --output_dir "$OUT" \
  --token_encoder_source=learned \
  --use_proxy_reconstructed_features \
  --proxy_feature_mode=vq_codebook \
  --grouped_softmax_weight=1.0 "$@"

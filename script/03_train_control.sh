#!/usr/bin/env bash
# Stage 2: control stream on a frozen backbone.
#
# Both ablation axes live here (the originals had forked them into two files):
#   --control-design    factorized | flat_local | global_token
#   --window-loss-decay hard | exp
#
#   bash script/03_train_control.sh                                 # proposed
#   bash script/03_train_control.sh --control-design flat_local     # ablation
#   bash script/03_train_control.sh --window-loss-decay exp         # was: _decay.py
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
source configs/paths.env
python train.py --stage control \
  --data "${DATA_DIR}" --out "${CKPT_DIR}/control_stream" \
  --pretrained "${UNCOND_CKPT}" \
  ${ARCH} ${CONTROL_ARCH} \
  --control-design factorized --window-loss-decay hard \
  --control-ratio 1.0 --window-loss-weight 2.0 \
  --freeze-mode unfreeze_last --unfreeze-last-layers 2 \
  --seed 0 "$@"

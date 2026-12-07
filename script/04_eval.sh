#!/usr/bin/env bash
# The five evaluation tables.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
source configs/paths.env
python eval.py \
  --data "${DATA_DIR}" --out "${OUT_DIR}/eval_five_tables" \
  --control-ckpt "${CONTROL_CKPT}" --unconditional-ckpt "${UNCOND_CKPT}" \
  --split test --batch-size 8 \
  ${ARCH} ${CONTROL_ARCH} \
  --seed 0 "$@"
echo
echo ">> tables in ${OUT_DIR}/eval_five_tables"
echo ">> CHECK the printed '[control] design = ...' line, and confirm metric_pos_bins"
echo "   matches the checkpoint's args.json. A silent mismatch produces wrong numbers."

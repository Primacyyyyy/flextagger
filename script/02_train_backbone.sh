#!/usr/bin/env bash
# Stage 1: unconditional CirRel backbone.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
source configs/paths.env
python train.py --stage backbone \
  --data "${DATA_DIR}" --out "${CKPT_DIR}/backbone" \
  ${ARCH} --seed 0 "$@"

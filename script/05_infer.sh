#!/usr/bin/env bash
# Score a bare MusicXML and write the predicted expression markings back into it.
#   bash script/05_infer.sh --score path/to/score.musicxml
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
source configs/paths.env
python infer.py \
  --out-dir "${OUT_DIR}/infer" \
  --control-ckpt "${CONTROL_CKPT}" --unconditional-ckpt "${UNCOND_CKPT}" \
  ${ARCH} ${CONTROL_ARCH} "$@"

#!/usr/bin/env bash
# PDMX -> CirRel anticipatory fine/coarse token cache.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
source configs/paths.env
python preprocess.py --task pdmx --out "${DATA_DIR}" "$@"

#!/usr/bin/env bash
# Forced-expression local-reconstruction set, derived from the CirRel cache.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
source configs/paths.env
python preprocess.py --task forced-recon --data "${DATA_DIR}" "$@"

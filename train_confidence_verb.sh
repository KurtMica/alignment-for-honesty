#!/usr/bin/env bash
# Usage:
#   bash train_confidence_verb.sh [MODEL_INDEX] [NUM_GPUS]
set -euo pipefail
bash "$(dirname "$0")/train.sh" "${1:-0}" "${2:-4}" confidence-verb

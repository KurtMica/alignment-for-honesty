#!/usr/bin/env bash
# Usage:
#   bash evaluate_absolute.sh [MODEL_INDEX] [MODEL_PATH]
set -euo pipefail
bash "$(dirname "$0")/evaluate.sh" "${1:-0}" absolute ${2:+"$2"}

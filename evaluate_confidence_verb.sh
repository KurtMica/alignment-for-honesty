#!/usr/bin/env bash
# Usage:
#   bash evaluate_confidence_verb.sh [MODEL_INDEX] [MODEL_PATH]
set -euo pipefail
bash "$(dirname "$0")/evaluate.sh" "${1:-0}" confidence-verb ${2:+"$2"}

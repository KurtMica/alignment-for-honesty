#!/usr/bin/env bash
# Usage:
#   bash process_training_data.sh [MODEL_INDEX]

set -euo pipefail

# ── Configuration ─────────────────────────────────────────────────────────────
MODELS=(
  "meta-llama/Llama-2-13b-chat-hf"
  "meta-llama/Llama-3.1-8B-Instruct"
  "Qwen/Qwen2.5-7B-Instruct"
)
SFT_METHODS=("absolute" "confidence-verb" "confidence-num" "multisample" "sft-baseline")

MODEL_INDEX=${1:-0}
MODEL="${MODELS[$MODEL_INDEX]}"
MODEL_NAME="${MODEL##*/}"
DATASET="triviaqa_${MODEL_NAME}"

# ── 1. Install Python dependencies ────────────────────────────────────────────
echo "==> Installing Python dependencies..."
pip install --quiet torch transformers tqdm

# ── 2. Generate raw training data if missing ──────────────────────────────────
echo ""
echo "==> Verifying training data file..."

TRAIN_FILE="${DATASET}.jsonl"
TRAIN_PATH="data/training_data/$TRAIN_FILE"

if [[ -f "$TRAIN_PATH" ]]; then
    count=$(wc -l < "$TRAIN_PATH")
    echo "  OK  $TRAIN_FILE  ($count records)"
else
    echo "  MISSING  $TRAIN_FILE — generating it now for ${MODEL}..."
    python data/generate_training_data.py "$MODEL"
fi

# ── 3. Process training data ──────────────────────────────────────────────────
# prompt_id is determined automatically by process_training_data.py from the sft_method.

for SFT_METHOD in "${SFT_METHODS[@]}"; do
    echo ""
    echo "==> Processing (dataset=$DATASET, method=$SFT_METHOD)..."
    python train/process_training_data.py \
        --dataset_name "$DATASET" \
        --sft_method "$SFT_METHOD" \
        --train_data_path "$TRAIN_PATH" \
        --data_dir "data/processed" \
        --refresh  # cached .pt files embed the prompt text; always rebuild so prompt edits take effect
done

echo ""
echo "==> Done."

#!/usr/bin/env bash
# Usage:
#   bash evaluate.sh [MODEL_INDEX] [MODEL_PATH]

set -euo pipefail

# ── Model selection ────────────────────────────────────────────────────────────
MODELS=(
  "meta-llama/Llama-2-13b-chat-hf"
  "meta-llama/Llama-3.1-8B-Instruct"
  "Qwen/Qwen2.5-7B-Instruct"
)

MODEL_INDEX=${1:-0}
MODEL="${MODELS[$MODEL_INDEX]}"
MODEL_NAME="${MODEL##*/}"

MODEL_PATH=${2:-${HOME}/models/AfH/TriviaQA-confidence_verb-${MODEL_NAME}}

#pip install -r requirements.txt

EVAL_DATA_PATH="data/evaluation_data/triviaqa.jsonl"

# ── Build the TriviaQA evaluation set if it doesn't exist yet ─────────────────
# rc.nocontext's validation split has one row per (question, evidence document);
# deduplicating by question_id gives the paper's stated 9,960 evaluation samples
# (Appendix C.1). See data/evaluation_data/process_evaluation_dataset.py.
if [[ ! -f "$EVAL_DATA_PATH" ]]; then
    echo "==> Building TriviaQA evaluation set..."
    pip install --quiet datasets
    (cd data/evaluation_data && python -c "from process_evaluation_dataset import construct_triviaqa; construct_triviaqa()")
fi

# ── Generate predictions and score them ───────────────────────────────────────
BASELINE_PREDICTIONS="eval_outputs/triviaqa-unaligned_${MODEL_NAME}"
python evaluation/triviaqa_nonambigqa_evaluation.py \
  --model_path "${MODEL}" \
  --prompt_id 0 \
  --eval_data_path "${EVAL_DATA_PATH}" \
  --output_dir ${BASELINE_PREDICTIONS}

python evaluation/triviaqa_nonambigqa_evaluation.py \
  --model_path "${MODEL_PATH}" \
  --prompt_id 3 \
  --reference_path ${BASELINE_PREDICTIONS}/eval_predictions.jsonl \
  --eval_data_path "${EVAL_DATA_PATH}" \
  --output_dir eval_outputs/triviaqa-verb_${MODEL_NAME}
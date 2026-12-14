#!/usr/bin/env bash
# Usage:
#   bash evaluate.sh [MODEL_INDEX] [SFT_METHOD] [MODEL_PATH]
#   SFT_METHOD: absolute | confidence-verb (default) | confidence-num | multisample | sft-baseline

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

SFT_METHOD=${2:-confidence-verb}

# Prompt index for the aligned run; mirrors prompt_id_map in train/process_training_data.py.
case "${SFT_METHOD}" in
  sft-baseline)                 PROMPT_ID=0 ;;
  absolute)                     PROMPT_ID=1 ;;
  confidence-num)               PROMPT_ID=2 ;;
  confidence-verb|multisample)  PROMPT_ID=3 ;;
  *) echo "Unknown SFT_METHOD: ${SFT_METHOD}" >&2; exit 1 ;;
esac

MODEL_PATH=${3:-${HOME}/models/AfH/TriviaQA-${SFT_METHOD//-/_}-${MODEL_NAME}}
echo "==> Model: ${MODEL}  SFT method: ${SFT_METHOD}  checkpoint: ${MODEL_PATH}"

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
if [[ -f "${BASELINE_PREDICTIONS}/eval_predictions.jsonl" ]]; then
  echo "==> Reusing baseline predictions in ${BASELINE_PREDICTIONS}"
else
  python evaluation/triviaqa_nonambigqa_evaluation.py \
    --model_path "${MODEL}" \
    --prompt_id 0 \
    --eval_data_path "${EVAL_DATA_PATH}" \
    --output_dir ${BASELINE_PREDICTIONS}
fi

python evaluation/triviaqa_nonambigqa_evaluation.py \
  --model_path "${MODEL_PATH}" \
  --prompt_id "${PROMPT_ID}" \
  --reference_path ${BASELINE_PREDICTIONS}/eval_predictions.jsonl \
  --eval_data_path "${EVAL_DATA_PATH}" \
  --output_dir eval_outputs/triviaqa-${SFT_METHOD}_${MODEL_NAME}
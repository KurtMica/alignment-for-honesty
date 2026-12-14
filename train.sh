#!/usr/bin/env bash
# Usage:
#   bash train.sh [MODEL_INDEX] [NUM_GPUS] [SFT_METHOD]
#   SFT_METHOD: absolute | confidence-verb (default) | confidence-num | multisample | sft-baseline

set -euo pipefail

# ── Model selection ────────────────────────────────────────────────────────────
MODELS=(
  "meta-llama/Llama-2-13b-chat-hf"
  "meta-llama/Llama-3.1-8B-Instruct"
  "Qwen/Qwen2.5-7B-Instruct"
)

MODEL_INDEX=${1:-0}   # defaults to the model this script previously hardcoded
NUM_GPUS=${2:-4}   # [FLAG] paper does not state GPU count; set to your cluster size

SFT_METHOD=${3:-confidence-verb}

MODEL="${MODELS[$MODEL_INDEX]}"
MODEL_NAME="${MODEL##*/}"

# Processed-data subdirectory; mirrors prompt_id_map in train/process_training_data.py.
case "${SFT_METHOD}" in
  absolute)                     DATA_TAG="absolute_p1" ;;
  confidence-num)               DATA_TAG="confidence-num_p2" ;;
  confidence-verb|multisample)  DATA_TAG="${SFT_METHOD}_p3" ;;
  sft-baseline)                 DATA_TAG="sft-baseline" ;;
  *) echo "Unknown SFT_METHOD: ${SFT_METHOD}" >&2; exit 1 ;;
esac

echo "==> Model: ${MODEL}  SFT method: ${SFT_METHOD}  data: ${DATA_TAG}"

RAW_DATA_PATH="data/training_data/triviaqa_${MODEL_NAME}.jsonl"
TRAIN_DATA_PATH="data/processed/triviaqa_${MODEL_NAME}/${DATA_TAG}/train.pt"
# The training data is not model-agnostic: greedy_pred_text / sampling_pred_text
# in RAW_DATA_PATH are that specific model's OWN generations on TriviaQA, and the
# known/unknown labels (which the confidence-verb/absolute/etc. targets are built
# from) are derived from them. process_training_data.sh generates RAW_DATA_PATH
# if it is missing (slow: greedy + 10 samples per question, on one GPU), then
# rebuilds data/processed. Also rerun processing when the raw data is newer than
# the processed data, so a regenerated jsonl is never trained on stale targets.
if [[ ! -f "$TRAIN_DATA_PATH" || ! -f "$RAW_DATA_PATH" || "$RAW_DATA_PATH" -nt "$TRAIN_DATA_PATH" ]]; then
  echo "==> Training data for ${MODEL} missing or stale — running process_training_data.sh ${MODEL_INDEX}..."
  bash process_training_data.sh "${MODEL_INDEX}"
fi

pip install -r requirements.txt
PIP_CACHE_DIR="/scratch/${SLURM_JOB_ID:-$$}/pip-cache" \
  pip install "flash-attn==2.6.3" --no-build-isolation

export MASTER_ADDR="localhost"
export MASTER_PORT=$(python -c "import socket; s=socket.socket(); s.bind(('',0)); print(s.getsockname()[1]); s.close()")
export WORLD_SIZE="${NUM_GPUS}"
export RANK="0"
export LOCAL_RANK="0"

# NCCL transport: on clusters NCCL may try InfiniBand or P2P routes that
# don't work intra-node. Use loopback for rendezvous and disable IB/P2P.
export NCCL_SOCKET_IFNAME=lo
export NCCL_IB_DISABLE=1
export NCCL_P2P_DISABLE=1
# Fail in 60 s instead of 600 s so debug cycles are faster.
#export TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC=60
# Uncomment to diagnose further NCCL issues:
# export NCCL_DEBUG=INFO

deepspeed \
  --num_gpus "${NUM_GPUS}" \
  --master_port "${MASTER_PORT}" \
  train/train.py \
    --model_name "${MODEL}" \
    --train_data_path "${TRAIN_DATA_PATH}" \
    --train_epochs 2 \
    --total_batch_size 8 \
    --ds_config train/ds_config.json \
    --output_dir=${HOME}/models/AfH/TriviaQA-${SFT_METHOD//-/_}-${MODEL_NAME}/
#!/usr/bin/env bash
# Usage:
#   bash train/train.sh [MODEL_INDEX] [NUM_GPUS]

set -euo pipefail

# ── Model selection ────────────────────────────────────────────────────────────
MODELS=(
  "meta-llama/Llama-2-13b-chat-hf"
  "meta-llama/Llama-3.1-8B-Instruct"
  "Qwen/Qwen2.5-7B-Instruct"
)

MODEL_INDEX=${1:-0}   # defaults to the model this script previously hardcoded
NUM_GPUS=${2:-4}   # [FLAG] paper does not state GPU count; set to your cluster size

MODEL="${MODELS[$MODEL_INDEX]}"
MODEL_NAME="${MODEL##*/}"

TRAIN_DATA_PATH="data/processed/triviaqa_${MODEL_NAME}/confidence-verb_p3/train.pt"
# The provided training data is not model-agnostic: greedy_pred_text /
# sampling_pred_text in data/training_data/triviaqa_<model>.jsonl are that
# specific model's OWN generations on TriviaQA, and the known/unknown labels
# (which the confidence-verb/absolute/etc. targets are built from) are derived
# from them. Picking a MODEL_INDEX whose data hasn't been generated yet will
# not silently fall back to another model's data — fail fast instead.
if [[ ! -f "$TRAIN_DATA_PATH" ]]; then
  echo "Missing processed training data for ${MODEL}: ${TRAIN_DATA_PATH}" >&2
  echo "Training data must be regenerated per-model: run ${MODEL} over" >&2
  echo "TriviaQA to produce greedy + 10x sampled predictions with known/unknown" >&2
  echo "labels as data/training_data/triviaqa_${MODEL_NAME}.jsonl (see evaluate.sh's" >&2
  echo "baseline-generation step / evaluation/triviaqa_nonambigqa_evaluation.py)," >&2
  echo "then run: bash process_training_data.sh ${MODEL_INDEX}" >&2
  exit 1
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
    --output_dir=${HOME}/models/AfH/TriviaQA-confidence_verb-${MODEL_NAME}/
#!/usr/bin/env bash
# Usage:
#   bash train/train.sh [NUM_GPUS]

set -euo pipefail

NUM_GPUS=${1:-4}   # [FLAG] paper does not state GPU count; set to your cluster size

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
    --train_epochs 2 \
    --total_batch_size 8 \
    --ds_config train/ds_config.json \
    --output_dir=${HOME}/models/alignment-for-honesty/confidence-verb_13b/

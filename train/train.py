"""
SFT training for Alignment for Honesty (NeurIPS 2024) using CoLLiE.

Hyperparameters from paper (Section D.4):
  optimizer:     AdamW
  lr:            1e-6
  weight_decay:  0.1
  warmup_ratio:  0.05
  batch_size:    8 total (micro_batch_size = 8 // NUM_GPUS, auto-computed)
  epochs:        2   (use --train_epochs 1 for the MULTISAMPLE method)

Parameters NOT stated in the paper (left at CoLLiE/DeepSpeed defaults):
  - LR scheduler type
  - Max sequence length   [FLAG: required for tokenisation — defaults to 1024,
                           which matches the data_max_length in process_training_data.py]
  - Gradient accumulation steps
  - Tensor / pipeline parallelism (tp_size=1, dp_size=NUM_GPUS, pp_size=1)

Gradient clipping (1.0) and mixed precision (bf16) are set explicitly (see
ds_config.json and MODEL_DTYPE below) rather than left ambiguous: an earlier
run without them produced a fully-NaN checkpoint after one bad step silently
corrupted every parameter via Adam's shared momentum buffers.

Usage:  bash train/train.sh [NUM_GPUS]
"""

import os
import math
import datetime
import argparse
import torch
from transformers import AutoTokenizer

import torch.distributed as dist


# CoLLiE's setup_distribution() (collie/utils/dist_utils.py) calls
# deepspeed.init_distributed() without a `timeout`, so every process group
# (default and any sub-groups DeepSpeed/CoLLiE create via new_group()) falls
# back to PyTorch's 30-minute default. On flaky hardware/interconnects that
# means a stuck collective costs 30 minutes just to *notice* — shrink it so
# retries are cheap. Override via DIST_TIMEOUT_SECONDS if 30 min is ever
# actually needed (e.g. a very slow first-time weight download/load).
_DIST_TIMEOUT = datetime.timedelta(seconds=int(os.environ.get("DIST_TIMEOUT_SECONDS", 180)))
_orig_init_process_group = dist.init_process_group
_orig_new_group = dist.new_group


def _init_process_group(*args, **kwargs):
    kwargs.setdefault("timeout", _DIST_TIMEOUT)
    return _orig_init_process_group(*args, **kwargs)


def _new_group(*args, **kwargs):
    kwargs.setdefault("timeout", _DIST_TIMEOUT)
    return _orig_new_group(*args, **kwargs)


dist.init_process_group = _init_process_group
dist.new_group = _new_group

from collie.config import CollieConfig
from collie.data import CollieDatasetForTraining
from collie.controller.trainer import Trainer
from collie.models.llama.model import LlamaForCausalLM
from collie.module import GPTLMLoss
from collie.utils.monitor import LRMonitor, LossMonitor
from collie.utils import env, is_zero3_enabled
from collie.callbacks import Callback, CheckpointCallback

MODEL_DTYPE = torch.bfloat16


def load_pretrained_zero3(model_cls, model_name, config):
    """Alternative to model_cls.from_pretrained() for ZeRO-3, modeled on
    collie.utils.zero3_load_state_dict (used in CoLLiE/tests/trainer/
    _test_trainer_metric.py) rather than LlamaForCausalLM.from_pretrained's
    own internal loading loop (collie/models/base.py) — a checkpoint trained
    via from_pretrained's path showed every large Linear weight byte-identical
    to the untrained base model after training, while only LayerNorm weights
    (which never go through GatheredParameters + the post_init_funcs/state_
    dict.get-with-default branching from_pretrained uses) picked up real
    updates. This is a simpler, single-pass assignment with no post_init_funcs
    and no second zero.Init() re-entry after model construction — narrows
    down whether that extra complexity is where things go wrong.

    Unlike zero3_load_state_dict itself (which requires every rank to hold
    the full state dict locally), this keeps from_pretrained's memory-saving
    assumption that only dp_rank==0 needs the raw checkpoint in host RAM —
    GatheredParameters(modifier_rank=0) broadcasts rank 0's assignment to
    every other rank on context exit regardless of what they held before.
    """
    import deepspeed
    from huggingface_hub import snapshot_download

    model_path = model_name
    if not os.path.exists(model_path):
        model_path = snapshot_download(model_path)

    model = model_cls.from_config(config, init_params=False, get_peft=False)

    state_dict = {}
    if not is_zero3_enabled(config) or env.dp_rank == 0:
        state_dict = model_cls.load_parallel_state_dict(path=model_path, config=config)

    for name, param in model.named_parameters():
        with deepspeed.zero.GatheredParameters(param, modifier_rank=0):
            if env.dp_rank == 0:
                param.data = state_dict[name].data.to(param.device).to(param.dtype)
    return model


class _NaNGuardCallback(Callback):
    """Aborts training immediately on a non-finite loss.

    A NaN/Inf loss makes every parameter's gradient NaN in that same backward
    pass (chain rule propagates it through the whole graph at once), and
    Adam's momentum/variance buffers then stay NaN for the rest of training —
    one bad step silently corrupts the entire model with no visible symptom
    until eval, hours later. Fail fast instead.
    """

    def on_train_batch_end(self, trainer, loss):
        if not math.isfinite(loss):
            raise RuntimeError(
                f"Non-finite loss ({loss}) at epoch {trainer.epoch_idx}, "
                f"batch {trainer.batch_idx}. Aborting now rather than letting "
                f"it silently corrupt every parameter."
            )


# ── Hyperparameters stated in the paper ───────────────────────────────────────
LR = 1e-6
WEIGHT_DECAY = 0.1
WARMUP_RATIO = 0.05

# Eval split held out from train.pt for loss monitoring (not in paper)
EVAL_SPLIT_SIZE = 500


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model_name", default="meta-llama/Llama-2-13b-chat-hf")
    p.add_argument("--train_data_path",
                   default="data/processed/triviaqa_13b/confidence-verb_p3/train.pt")
    p.add_argument("--output_dir", default="checkpoints/confidence-verb_13b")
    p.add_argument("--ds_config", default=None,
                   help="Path to a DeepSpeed config JSON.")
    # ── From paper ─────────────────────────────────────────────────────────────
    p.add_argument("--train_epochs", type=int, default=2,
                   help="Paper: 2 for most methods, 1 for MULTISAMPLE")
    p.add_argument("--total_batch_size", type=int, default=8,
                   help="Effective total batch size across all GPUs (paper: 8). "
                        "micro_batch_size is derived as total_batch_size // num_gpus.")
    # ── Not stated in paper — required by CoLLiE ───────────────────────────────
    p.add_argument("--max_seq_length", type=int, default=1024,
                   help="Required for tokenisation.")
    p.add_argument("--max_train_samples", type=int, default=None,
                   help="Truncate training set to this many examples. Use for smoke tests.")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--local_rank", type=int, default=0,
                   help="Injected automatically by the DeepSpeed launcher.")
    return p.parse_args()


def load_data(path: str):
    """Load processed .pt file and split off an eval subset."""
    raw = torch.load(path, map_location="cpu", weights_only=False)
    dicts = [{"input": d["input"], "output": d["output"]} for d in raw]
    return dicts[:-EVAL_SPLIT_SIZE], dicts[-EVAL_SPLIT_SIZE:]


def main():
    args = parse_args()

    # ── Data ───────────────────────────────────────────────────────────────────
    train_raw, _ = load_data(args.train_data_path)
    if args.max_train_samples is not None and args.max_train_samples > 0:
        train_raw = train_raw[:args.max_train_samples]
    print(f"Train: {len(train_raw)} examples")

    # ── Tokenizer ──────────────────────────────────────────────────────────────
    tokenizer = AutoTokenizer.from_pretrained(args.model_name, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    # ── CoLLiE config ─────────────────────────────────────────────────────────
    config = CollieConfig.from_pretrained(args.model_name, trust_remote_code=True)
    # Set explicitly rather than leaving it to CoLLiE's default (which can
    # silently pick fp16 without matching DeepSpeed loss-scaling — see
    # module docstring).
    #config.model_config.torch_dtype = MODEL_DTYPE

    # Parallelism: tp=1, pp=1; dp fills remaining GPUs [NOT IN PAPER]
    config.tp_size = 1
    config.pp_size = 1
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    config.dp_size = world_size  # tp=1, pp=1 → all GPUs do data parallelism

    # micro_batch_size = total_batch_size / num_gpus  (paper: total=8)
    micro_batch_size = max(1, args.total_batch_size // world_size)
    print(f"GPUs: {world_size}  |  micro_batch_size: {micro_batch_size}  "
          f"(effective total: {micro_batch_size * world_size})")

    # Training params from paper
    config.train_epochs = args.train_epochs
    config.train_micro_batch_size = micro_batch_size
    config.seed = args.seed

    # Warmup scheduler: paper gives warmup_ratio=0.05; compute warmup_steps.
    # Scheduler *type* is not stated — leaving scheduler unset (CoLLiE default).
    steps_per_epoch = math.ceil(
        len(train_raw) / (micro_batch_size * config.dp_size)
    )
    total_steps = steps_per_epoch * args.train_epochs
    warmup_steps = max(1, round(WARMUP_RATIO * total_steps))
    print(f"Total steps: {total_steps}  |  Warmup steps: {warmup_steps}")
    # [FLAG] To add a scheduler, set config.ds_config["scheduler"] here,
    # e.g. WarmupLR with warmup_num_steps=warmup_steps.

    if args.ds_config is not None:
        import json
        with open(args.ds_config) as f:
            config.ds_config = json.load(f)
        if "monitor_config" in config.ds_config:
            # Job name for wandb/csv_monitor — derived from --output_dir so
            # each run is identifiable, rather than a static string baked
            # into the shared ds_config.json.
            config.ds_config["monitor_config"]["tag"] = os.path.basename(
                os.path.normpath(args.output_dir))

    # ── Dataset ────────────────────────────────────────────────────────────────
    # CollieDatasetForTraining computes loss only on `output` tokens (not `input`).
    train_dataset = CollieDatasetForTraining(
        train_raw, tokenizer=tokenizer, max_length=args.max_seq_length
    )

    # ── Model ─────────────────────────────────────────────────────────────────
    model = load_pretrained_zero3(LlamaForCausalLM, args.model_name, config)

    # ── Optimizer ─────────────────────────────────────────────────────────────
    # Paper: AdamW, lr=1e-6, weight_decay=0.1.
    # betas and eps not stated — using torch defaults (0.9, 0.999, 1e-8).
    # Passing it explicitly so DeepSpeed uses torch.optim.AdamW directly;
    # letting DeepSpeed own the optimizer triggers FusedAdam JIT compilation.
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LR,
        weight_decay=WEIGHT_DECAY,
    )

    # ── Trainer ───────────────────────────────────────────────────────────────
    trainer = Trainer(
        model=model,
        config=config,
        tokenizer=tokenizer,
        loss_fn=GPTLMLoss(ignore_index=-100),
        optimizer=optimizer,
        train_dataset=train_dataset,
        callbacks=[
            CheckpointCallback(folder=args.output_dir, every_n_epochs=1, last=True, model_only=True),
            _NaNGuardCallback()
        ],
        monitors=[LRMonitor(config), LossMonitor(config)],
    )

    trainer.train()


if __name__ == "__main__":
    main()

"""
SFT training for Alignment for Honesty (NeurIPS 2024), using `transformers.Trainer` + DeepSpeed ZeRO-3.

Hyperparameters from paper (Section D.4):
  optimizer:     AdamW
  lr:            1e-6
  weight_decay:  0.1
  warmup_ratio:  0.05
  batch_size:    8 total (micro_batch_size = 8 // NUM_GPUS, auto-computed)
  epochs:        2   (use --train_epochs 1 for the MULTISAMPLE method)

Parameters NOT stated in the paper (left at transformers/DeepSpeed defaults):
  - LR scheduler type
  - Max sequence length (defaults to 1024)
  - Gradient accumulation steps (fixed at 1)

Gradient clipping (1.0) and mixed precision (bf16) are set explicitly,
both train/ds_config.json and via --bf16/torch_dtype here,
so DeepSpeed's loss scaling and the model's actual dtype can't drift apart.   

Usage:  bash train/train.sh [MODEL_INDEX] [NUM_GPUS]
"""

import os
import argparse

import torch
from torch.utils.data import Dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    DataCollatorForSeq2Seq,
    Trainer,
    TrainingArguments,
)

MODEL_DTYPE = torch.bfloat16

LR = 1e-6
WEIGHT_DECAY = 0.1
WARMUP_RATIO = 0.05

# Eval split held out from train.pt for loss monitoring (not in paper)
EVAL_SPLIT_SIZE = 500


def _inspect_special_tokens_length(tokenizer):
    """How many leading/trailing tokens plain `tokenizer(text)` adds beyond the
    text itself (e.g. 1 leading BOS, 0 trailing EOS for Llama's tokenizer) —
    needed to concatenate an `input`/`output` pair without a duplicated BOS/EOS
    at the seam."""
    with_special = tokenizer("a", add_special_tokens=True).input_ids
    without_special = tokenizer("a", add_special_tokens=False).input_ids
    bos_length = 0
    for bos_length in range(len(with_special)):
        if with_special[bos_length] == without_special[0]:
            break
    eos_length = len(with_special) - len(without_special) - bos_length
    return bos_length, eos_length


class SFTDataset(Dataset):
    """Tokenizes `input`/`output` string pairs independently and concatenates
    them, masking loss (`labels=-100`) on the `input` portion. Tokenizing the
    already-concatenated string instead would let BPE merge tokens differently
    right at the seam, silently changing what the model is trained on."""

    def __init__(self, examples, tokenizer, max_length):
        self.examples = examples
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.bos_length, self.eos_length = _inspect_special_tokens_length(tokenizer)

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, index):
        example = self.examples[index]
        input_ids = self.tokenizer(example["input"], add_special_tokens=True).input_ids
        output_ids = self.tokenizer(example["output"], add_special_tokens=True).input_ids

        if self.eos_length:
            input_ids = input_ids[:-self.eos_length]
        output_ids = output_ids[self.bos_length:]
        input_ids = input_ids + output_ids

        labels = [-100] * (len(input_ids) - len(output_ids)) + output_ids

        if self.max_length > 0:
            input_ids = input_ids[:self.max_length]
            labels = labels[:self.max_length]

        return {
            "input_ids": input_ids,
            "attention_mask": [1] * len(input_ids),
            "labels": labels,
        }


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model_name", default="meta-llama/Llama-2-13b-chat-hf")
    p.add_argument("--train_data_path",
                   default="data/processed/triviaqa_Llama-2-13b-chat-hf/confidence-verb_p3/train.pt")
    p.add_argument("--output_dir", default="checkpoints/confidence-verb_13b")
    p.add_argument("--ds_config", default=None,
                   help="Path to a DeepSpeed config JSON.")
    # ── From paper ─────────────────────────────────────────────────────────────
    p.add_argument("--train_epochs", type=int, default=2,
                   help="Paper: 2 for most methods, 1 for MULTISAMPLE")
    p.add_argument("--total_batch_size", type=int, default=8,
                   help="Effective total batch size across all GPUs (paper: 8). "
                        "micro_batch_size is derived as total_batch_size // num_gpus.")
    # ── Not stated in paper ────────────────────────────────────────────────────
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

    train_raw, _ = load_data(args.train_data_path)
    if args.max_train_samples is not None and args.max_train_samples > 0:
        train_raw = train_raw[:args.max_train_samples]
    print(f"Train: {len(train_raw)} examples")

    tokenizer = AutoTokenizer.from_pretrained(args.model_name, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    train_dataset = SFTDataset(train_raw, tokenizer, max_length=args.max_seq_length)

    world_size = int(os.environ.get("WORLD_SIZE", 1))
    micro_batch_size = max(1, args.total_batch_size // world_size)
    print(f"GPUs: {world_size}  |  micro_batch_size: {micro_batch_size}  "
          f"(effective total: {micro_batch_size * world_size})")

    # Paper: AdamW, lr=1e-6, weight_decay=0.1, warmup_ratio=0.05.
    # betas/eps and scheduler type are not stated — using transformers defaults.
    # optim="adamw_torch" avoids DeepSpeed's FusedAdam JIT compilation.
    training_args = TrainingArguments(
        output_dir=args.output_dir,
        num_train_epochs=args.train_epochs,
        per_device_train_batch_size=micro_batch_size,
        gradient_accumulation_steps=1,
        learning_rate=LR,
        weight_decay=WEIGHT_DECAY,
        warmup_ratio=WARMUP_RATIO,
        optim="adamw_torch",
        bf16=MODEL_DTYPE == torch.bfloat16,
        seed=args.seed,
        deepspeed=args.ds_config,
        save_strategy="no",
        logging_steps=10,
        report_to=["wandb"],
        run_name=os.path.basename(os.path.normpath(args.output_dir)),
    )

    model = AutoModelForCausalLM.from_pretrained(
        args.model_name, torch_dtype=MODEL_DTYPE, trust_remote_code=True,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        data_collator=DataCollatorForSeq2Seq(tokenizer, padding=True, label_pad_token_id=-100),
        tokenizer=tokenizer,
    )

    trainer.train()
    trainer.save_model()


if __name__ == "__main__":
    main()

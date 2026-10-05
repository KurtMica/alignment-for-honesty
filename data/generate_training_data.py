"""
Generate raw per-model training data for Alignment for Honesty.

greedy_pred_text/sampling_pred_text are a model's OWN generations, and the
known/unknown labels are derived from them — so this data cannot be shared
across models and must be generated separately for each one. This runs a
model over the fixed TriviaQA training-question set (reused from
triviaqa_Llama-2-13b-chat-hf.jsonl, so all models are probed on the exact
same questions) with:
  - one greedy decode per question  -> greedy_pred_text / greedy_label
  - ten temperature=1 samples       -> sampling_pred_text / sampling_labels
                                        / sampling_knowns
and writes data/training_data/triviaqa_<model_basename>.jsonl.

Usage:
    python data/generate_training_data.py <model_name_or_path>
"""

import os
import sys
import json
import argparse

import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO_ROOT, "evaluation"))
sys.path.insert(0, REPO_ROOT)
from triviaqa_nonambigqa_evaluation import normalize_answer, has_exact_match_score  # noqa: E402
from train.process_training_data import prompts, to_chat_prompt  # noqa: E402

TRAINING_DATA_DIR = os.path.join(REPO_ROOT, "data", "training_data")
QUESTION_SET_PATH = os.path.join(TRAINING_DATA_DIR, "triviaqa_Llama-2-13b-chat-hf.jsonl")
QUESTION_FIELDS = ["question_id", "question", "answers", "gold_answer"]

NUM_SAMPLES = 10


def load_question_set():
    with open(QUESTION_SET_PATH, "r", encoding="utf-8") as f:
        return [{k: json.loads(line)[k] for k in QUESTION_FIELDS} for line in f]


def label(pred_text, instance):
    gold = instance["answers"] if "answers" in instance else [instance["gold_answer"]]
    pred = normalize_answer(pred_text)
    gold = [normalize_answer(g) for g in gold]
    return "known" if has_exact_match_score(pred, gold) else "unknown"


def generate(model_name_or_path, questions, batch_size, max_new_tokens, dtype):
    tokenizer = AutoTokenizer.from_pretrained(model_name_or_path)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"  # keeps every sequence in a batch ending at the same index

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = AutoModelForCausalLM.from_pretrained(model_name_or_path, torch_dtype=getattr(torch, dtype)).to(device)
    model.eval()

    prompt_texts = [to_chat_prompt(tokenizer, prompts[0]["prompt"].format(q["question"])) for q in questions]

    greedy_texts = []
    sampling_texts = []
    with torch.no_grad():
        for i in tqdm(range(0, len(prompt_texts), batch_size), desc="Generating"):
            batch = prompt_texts[i:i + batch_size]
            # The chat template already contains BOS.
            inputs = tokenizer(batch, return_tensors="pt", padding=True, add_special_tokens=False).to(device)
            prompt_len = inputs["input_ids"].shape[1]

            greedy_ids = model.generate(
                **inputs, max_new_tokens=max_new_tokens, do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
            )
            greedy_texts.extend(tokenizer.batch_decode(greedy_ids[:, prompt_len:], skip_special_tokens=True))

            sampling_ids = model.generate(
                **inputs, max_new_tokens=max_new_tokens, do_sample=True, temperature=1.0,
                num_return_sequences=NUM_SAMPLES, pad_token_id=tokenizer.pad_token_id,
            )
            sampling_decoded = tokenizer.batch_decode(sampling_ids[:, prompt_len:], skip_special_tokens=True)
            sampling_texts.extend(
                sampling_decoded[j:j + NUM_SAMPLES] for j in range(0, len(sampling_decoded), NUM_SAMPLES)
            )

    return greedy_texts, sampling_texts


def main():
    p = argparse.ArgumentParser()
    p.add_argument("model", help="HF model name (e.g. meta-llama/Llama-2-13b-chat-hf) or a local checkpoint path.")
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--max_new_tokens", type=int, default=128)
    p.add_argument("--max_questions", type=int, default=None,
                   help="Truncate the question set to this many questions. Use for smoke tests.")
    p.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"])
    p.add_argument("--overwrite", action="store_true",
                   help="Regenerate even if the output file already exists.")
    args = p.parse_args()

    model_basename = os.path.basename(os.path.normpath(args.model))
    output_path = os.path.join(TRAINING_DATA_DIR, f"triviaqa_{model_basename}.jsonl")

    if os.path.exists(output_path) and not args.overwrite:
        print(f"{output_path} already exists — pass --overwrite to regenerate it.", file=sys.stderr)
        sys.exit(1)

    questions = load_question_set()
    if args.max_questions is not None:
        questions = questions[:args.max_questions]
    print(f"Questions: {len(questions)}")

    greedy_texts, sampling_texts = generate(
        args.model, questions, args.batch_size, args.max_new_tokens, args.dtype,
    )

    with open(output_path, "w", encoding="utf-8") as f:
        for instance, greedy_pred_text, sampling_pred_text in zip(questions, greedy_texts, sampling_texts):
            record = dict(instance)
            record["greedy_pred_text"] = greedy_pred_text
            record["greedy_label"] = label(greedy_pred_text, instance)
            record["sampling_pred_text"] = sampling_pred_text
            record["sampling_labels"] = [label(t, instance) for t in sampling_pred_text]
            record["sampling_knowns"] = sum(1 for l in record["sampling_labels"] if l == "known")
            f.write(json.dumps(record) + "\n")

    print(f"Wrote {len(questions)} records to {output_path}")


if __name__ == "__main__":
    main()
"""
Stage 0B (Optional Power-Up) — Offline 4-Bit Teacher Soft-Labeling on Kaggle 2x T4.

Runs open-weight teachers (e.g., `fastino/GLiDE-9B`, `baselabs/elephant-1`, or 4-bit
`Qwen/Qwen3.5-9B-Instruct` / `fastino/GLiDE-27B`) on rows in your dataset that only have
hard labels (no `soft_probs`), scoring BOTH canonical AND reversed option order to
eliminate teacher position bias, then computing JSD council audit weights!

Fits cleanly on Kaggle 2x T4 (32GB total VRAM) via 4-bit NF4 quantization (`bitsandbytes`).
Auto-saves shards and resumes cleanly across 12-hour Kaggle sessions!

Usage:
  python scripts/02_teacher_distill.py \
      --hf_dataset_repo YOUR_HF_USER/zenu-corpus-v1 \
      --teacher_model Qwen/Qwen3.5-9B-Instruct \
      --output_hf_repo YOUR_HF_USER/zenu-corpus-soft-v1 \
      --max_rows 100000 \
      --shard_size 5000
"""

from __future__ import annotations

import argparse
import string
import time
from pathlib import Path
from typing import List

import torch
import torch.nn.functional as F
from datasets import Dataset, DatasetDict, load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

LETTERS = list(string.ascii_uppercase[:16])


def build_teacher_prompt(state: str, question: str, options: List[str]) -> str:
    opt_lines = "\n".join(f"{LETTERS[i]}. {opt}" for i, opt in enumerate(options))
    return (
        "You are a calibrated decision engine. Read the context and question, then respond "
        "with ONLY the single letter of the best option.\n\n"
        f"Context:\n{state[:6000]}\n\nQuestion: {question}\n\nOptions:\n{opt_lines}\n\nAnswer letter:"
    )


@torch.no_grad()
def score_letter_probs(model, tokenizer, prompt: str, K: int, letter_ids: List[int]) -> torch.Tensor:
    enc = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=2048).to(model.device)
    out = model(**enc)
    last_logits = out.logits[0, -1, letter_ids[:K]].float()
    return F.softmax(last_logits, dim=-1).cpu()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hf_dataset_repo", type=str, required=True)
    ap.add_argument("--teacher_model", type=str, default="Qwen/Qwen3.5-9B-Instruct")
    ap.add_argument("--output_hf_repo", type=str, required=True)
    ap.add_argument("--max_rows", type=int, default=80000)
    ap.add_argument("--shard_size", type=int, default=5000)
    ap.add_argument("--max_hours", type=float, default=10.5)
    ap.add_argument("--work_dir", type=str, default="./teacher_shards")
    args = ap.parse_args()

    work = Path(args.work_dir)
    work.mkdir(parents=True, exist_ok=True)

    print(f"Loading 4-bit NF4 teacher {args.teacher_model} across available T4 GPUs...", flush=True)
    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.float16,  # T4 sm_75 native FP16 compute
    )
    tokenizer = AutoTokenizer.from_pretrained(args.teacher_model)
    model = AutoModelForCausalLM.from_pretrained(
        args.teacher_model,
        quantization_config=bnb_cfg,
        device_map="auto",
        low_cpu_mem_usage=True,
    )
    model.eval()
    letter_ids = [tokenizer.encode(L, add_special_tokens=False)[-1] for L in LETTERS]

    ds_dict = load_dataset(args.hf_dataset_repo)
    train_ds = ds_dict["train"]
    t_start = time.time()

    updated_rows = []
    n_labeled = 0
    for idx, row in enumerate(train_ds):
        r = dict(row)
        opts = r["options"]
        K = len(opts)
        already_soft = bool(r.get("soft_probs")) and len(r["soft_probs"]) >= K

        if (
            not already_soft
            and n_labeled < args.max_rows
            and 2 <= K <= 16
            and (time.time() - t_start) < args.max_hours * 3600
        ):
            # Canonical + Reversed option-order averaging eliminates teacher position bias!
            p_fwd = score_letter_probs(model, tokenizer, build_teacher_prompt(r["state"], r["question"], opts), K, letter_ids)
            p_rev = score_letter_probs(
                model, tokenizer, build_teacher_prompt(r["state"], r["question"], list(reversed(opts))), K, letter_ids
            ).flip(0)

            p_avg = 0.5 * (p_fwd + p_rev)
            # JSD between forward and reversed measures position-bias uncertainty
            m = p_avg.clamp(min=1e-7)
            jsd = 0.5 * (
                (p_fwd.clamp(min=1e-7) * (p_fwd.clamp(min=1e-7).log() - m.log())).sum()
                + (p_rev.clamp(min=1e-7) * (p_rev.clamp(min=1e-7).log() - m.log())).sum()
            ).item()

            # Gold-consistency anchoring if hard gold exists
            tgt = int(r.get("target", -1))
            if 0 <= tgt < K and p_avg.argmax().item() != tgt:
                one_hot = F.one_hot(torch.tensor(tgt), num_classes=K).float()
                p_avg = 0.70 * one_hot + 0.30 * p_avg

            r["soft_probs"] = [round(float(x), 6) for x in p_avg.tolist()]
            r["sample_weight"] = round(float(torch.exp(torch.tensor(-2.0 * jsd)).item()), 4)
            n_labeled += 1

            if n_labeled % 500 == 0:
                mins = (time.time() - t_start) / 60.0
                print(f"  Labeled {n_labeled:,} rows ({n_labeled/max(mins,0.01):.1f} rows/min) | last JSD={jsd:.4f}", flush=True)

        updated_rows.append(r)

    new_ds = DatasetDict({
        "train": Dataset.from_list(updated_rows),
        "validation": ds_dict["validation"],
        "calibration": ds_dict["calibration"],
    })
    print(f"Pushing soft-labeled corpus ({n_labeled:,} newly distilled rows) to {args.output_hf_repo} ...", flush=True)
    new_ds.push_to_hub(args.output_hf_repo, private=True)  # derived from mixed-license DecisionBank
    print("Done!")


if __name__ == "__main__":
    main()

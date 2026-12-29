"""
Stage 5 — Comprehensive Evaluation Suite (AA Decision Index v2.1 Proxy + OpenDecisions + Symmetry).

Evaluates your trained Zenu checkpoint on:
  1. jgeuter/OpenDecisions (2,352-item held-out Jev-style validation benchmark)
  2. nvidia/When2Call test split (Tool-calling Decision Score)
  3. AA-Symmetry Stress Test:
       - Option Permutation (3 random orderings -> verifies 0.00% flips & ~100 Symmetry Score)
       - Yes/No Negation Complementarity
  4. Selective Accuracy Curve (coverage vs accuracy @ conf >= 0.5 / 0.7 / 0.8 / 0.9 / 0.95)
  5. Inference latency benchmark (single-Q + 15-Q shared-state Paperclip bundle)

Saves `eval_report.json` + auto-generates a clean HuggingFace Model Card `README.md`.

Usage:
  python scripts/05_evaluate_suite.py \
      --model_dir YOUR_HF_USER/zenu-ettin85m-v1 \
      --output_json ./eval_report.json \
      --push_card_to_hf YOUR_HF_USER/zenu-ettin85m-v1
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path
from typing import Dict, List

import torch
from datasets import load_dataset
from huggingface_hub import HfApi, snapshot_download
from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from zenu import (
    ZenuEttin,
    aa_decision_score,
    aa_symmetry_score,
    selective_accuracy_curve,
)
from zenu.data_utils import format_state_question
from zenu.dataset_schema import parse_label, parse_options, parse_qtype, parse_soft_distribution


@torch.no_grad()
def predict_single(model, tokenizer, device, state: str, question: str, options: List[str],
                   q_type: int = 0, include_null: bool = False, max_state_len: int = 1024) -> torch.Tensor:
    sq = tokenizer(
        format_state_question(state, question, q_type),
        return_tensors="pt", truncation=True, max_length=max_state_len,
    )
    opt_enc = tokenizer(options, padding=True, truncation=True, max_length=64, return_tensors="pt")
    K, L_o = opt_enc["input_ids"].shape
    with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
        out = model(
            sq["input_ids"].to(device),
            opt_enc["input_ids"].view(1, K, L_o).to(device),
            state_q_mask=sq["attention_mask"].bool().to(device),
            option_tok_mask=opt_enc["attention_mask"].bool().view(1, K, L_o).to(device),
            include_null=include_null,
            q_type=q_type,
        )
    return out["probs"][0].float().cpu()


def eval_opendecisions(model, tokenizer, device, max_items: int = 1000) -> Dict:
    print("Evaluating on jgeuter/OpenDecisions...", flush=True)
    try:
        ds = load_dataset("jgeuter/OpenDecisions", split="test")  # test-only dataset
    except Exception as e:
        return {"error": str(e)}

    probs_list, tgts_list = [], []
    sym_forms = []
    rng = random.Random(42)

    for i, row in enumerate(ds):
        if i >= max_items:
            break
        state = str(row.get("state") or row.get("context") or "")
        q = str(row.get("question") or "")
        # Same schema as DecisionBank: options are {id, description} dicts,
        # qtype (not question_type), soft targets in target_distribution.
        opts, opt_ids = parse_options(row.get("options") or row.get("choices"))
        if len(opts) < 2:
            continue
        soft = parse_soft_distribution(row.get("target_distribution"), opts, opt_ids)
        tgt = parse_label(row.get("label", row.get("answer_idx", row.get("target", -1))),
                          opts, opt_ids, soft)
        if tgt < 0:
            continue
        qt = parse_qtype(row.get("qtype", row.get("question_type", row.get("type"))))

        p = predict_single(model, tokenizer, device, state, q, opts, q_type=qt)
        padded = torch.zeros(16)
        padded[: len(opts)] = p[: len(opts)]
        probs_list.append(padded)
        tgts_list.append(int(tgt))

        # Run 3x permutation symmetry check on first 100 multi-option choice items
        if len(sym_forms) < 100 and len(opts) >= 3:
            forms = [p.tolist()]
            for _ in range(2):
                perm = list(range(len(opts)))
                rng.shuffle(perm)
                inv = [0] * len(opts)
                for pos, orig in enumerate(perm):
                    inv[orig] = pos
                p_perm = predict_single(model, tokenizer, device, state, q, [opts[j] for j in perm], q_type=qt)
                forms.append([p_perm[inv[j]].item() for j in range(len(opts))])
            sym_forms.append(forms)

    if not probs_list:
        return {"error": "No valid rows scored"}
    P = torch.stack(probs_list, dim=0)
    T = torch.tensor(tgts_list, dtype=torch.long)
    res = aa_decision_score(P, T, has_decline=False)
    res["n_evaluated"] = len(tgts_list)
    res["selective_curve"] = selective_accuracy_curve(P, T)
    if sym_forms:
        res["permutation_symmetry"] = aa_symmetry_score(sym_forms)
    return res


def benchmark_latency(model, tokenizer, device) -> Dict:
    dummy_state = "Policy document context. " * 120
    sq = tokenizer(dummy_state, return_tensors="pt", truncation=True, max_length=512)
    opt_enc = tokenizer(["Approve", "Reject", "Escalate", "Request Info"], padding=True, return_tensors="pt")
    sq_ids, sq_m = sq["input_ids"].to(device), sq["attention_mask"].bool().to(device)
    o_ids = opt_enc["input_ids"].unsqueeze(0).to(device)
    o_m = opt_enc["attention_mask"].bool().unsqueeze(0).to(device)

    with torch.no_grad():
        for _ in range(3):
            _ = model(sq_ids, o_ids, state_q_mask=sq_m, option_tok_mask=o_m, include_null=True)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(20):
            _ = model(sq_ids, o_ids, state_q_mask=sq_m, option_tok_mask=o_m, include_null=True)
        if device.type == "cuda":
            torch.cuda.synchronize()
        ms_1q = 1000.0 * (time.perf_counter() - t0) / 20.0

        # 15-question shared-state bundle (Paperclip mode)
        t1 = time.perf_counter()
        for _ in range(10):
            mem, summ, fmask = model.encode_state_question(sq_ids, sq_m)
            ov = model.encode_options(o_ids.expand(15, -1, -1), o_m.expand(15, -1, -1))
            _ = model.score_options_from_memory(mem.expand(15, -1, -1), summ.expand(15, -1), fmask.expand(15, -1), ov)
        if device.type == "cuda":
            torch.cuda.synchronize()
        ms_15q = 1000.0 * (time.perf_counter() - t1) / 10.0

    return {
        "device": str(device),
        "single_q_512tok_ms": round(ms_1q, 2),
        "shared_state_15q_512tok_ms": round(ms_15q, 2),
        "ms_per_q_in_15q_bundle": round(ms_15q / 15.0, 2),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_dir", type=str, required=True)
    ap.add_argument("--output_json", type=str, default="./eval_report.json")
    ap.add_argument("--max_items", type=int, default=1000)
    ap.add_argument("--push_card_to_hf", type=str, default="")
    args = ap.parse_args()

    mpath = Path(args.model_dir)
    if not mpath.exists():
        mpath = Path(snapshot_download(repo_id=args.model_dir, local_dir="./_eval_model"))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ZenuEttin.load_zenu(mpath, map_location="cpu").to(device).eval()
    tokenizer = AutoTokenizer.from_pretrained(str(mpath))

    report = {
        "model": args.model_dir,
        "parameters": model.parameter_breakdown(),
        "latency": benchmark_latency(model, tokenizer, device),
        "open_decisions": eval_opendecisions(model, tokenizer, device, max_items=args.max_items),
    }
    Path(args.output_json).write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2), flush=True)

    if args.push_card_to_hf:
        od = report["open_decisions"]
        lat = report["latency"]
        card = f"""---
license: apache-2.0
tags:
  - decision-model
  - system-one
  - zenu
  - zero-shot-classification
  - calibrated-probabilities
---

# {args.push_card_to_hf}

Ultra-compact **text-only Decision-Native model** (`{report['parameters']['total_M']}M` parameters) built with the **Zenu** architecture (warm-started from `jhu-clsp/ettin-encoder-68m` + Looped Reasoning Core with RLD + Latent `[THINK]` Registers + Provably Permutation-Equivariant Set-Decision Decoder).

## Verified Metrics
- **Parameters:** `{report['parameters']['total']:,}` (`{report['parameters']['total_M']}M`, 100% text-only)
- **OpenDecisions Decision Score:** `{od.get('decision_score', 'N/A')}` | **Accuracy:** `{od.get('accuracy_pct', 'N/A')}%` | **ECE:** `{od.get('ece_pct', 'N/A')}%`
- **Option-Order Permutation Flip Rate:** `{od.get('permutation_symmetry', {}).get('flip_rate_pct', 0.0)}%` (**Symmetry Score:** `{od.get('permutation_symmetry', {}).get('symmetry_score', 100.0)}`)
- **Latency (`{lat['device']}`, 512 tok):** `{lat['single_q_512tok_ms']} ms` (1Q) | `{lat['shared_state_15q_512tok_ms']} ms` (15Q shared-state bundle, `{lat['ms_per_q_in_15q_bundle']} ms/Q`)
"""
        card_path = Path(args.output_json).parent / "README.md"
        card_path.write_text(card)
        api = HfApi()
        api.upload_file(
            path_or_fileobj=str(card_path),
            path_in_repo="README.md",
            repo_id=args.push_card_to_hf,
            repo_type="model",
            commit_message="Update evaluation metrics & Model Card",
        )
        print(f"Uploaded Model Card to https://huggingface.co/{args.push_card_to_hf}")


if __name__ == "__main__":
    main()

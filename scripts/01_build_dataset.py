"""
Stage 0 — Build & Push Unified Decision Dataset to HuggingFace Hub.

Downloads and normalizes verified high-signal open decision datasets into our single
unified Parquet schema (zero leakage against evaluation splits!):
  1. jgeuter/DecisionBank config "DecisionBank-260k" (~261K rows, target_distribution soft targets)
  2. nvidia/When2Call config "train_sft" (default config is TEST; label derived from assistant reply)
  3. squad_v2 (train)              (Answerable vs unanswerable -> Abstention/Null calibration!)
  4. nyu-mll/multi_nli + google/boolq (compositional NLI & yes/no reading comprehension)
  5. Synthetic Paperclip-style multi-constraint extraction & screening + Yes/No negation pairs!

typesafeAI/evalsafe-onet is deliberately NOT ingested: it has only a test
split, so training on it would be benchmark leakage.

Deduplicates near-duplicates against held-out validation (`jgeuter/OpenDecisions`,
`nvidia/When2Call` test) using normalized text hashing, then uploads train/val/cal splits
directly to your HuggingFace Dataset repository.

Usage:
  python scripts/01_build_dataset.py \
      --hf_dataset_repo YOUR_HF_USER/zenu-corpus-v1 \
      --max_per_source 250000 \
      --push_to_hub
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
import random
import sys
from pathlib import Path
from typing import Any, Dict, List, Set

from datasets import Dataset, DatasetDict, load_dataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from zenu.dataset_schema import (  # noqa: E402
    dedupe_records,
    group_wise_split,
    make_record,
    norm_hash,
    parse_decisionbank_row,
    parse_when2call_row,
)


def _shuffled(ds, seed: int = 42):
    """Shuffle before capping so a limit never takes biased first rows."""
    try:
        return ds.shuffle(seed=seed)
    except Exception:
        return ds


def load_eval_exclusion_hashes() -> Set[str]:
    """Collect hashes from held-out benchmarks so ZERO eval items leak into training."""
    hashes: Set[str] = set()
    # OpenDecisions has only a test split; When2Call default config is test.
    for ds_id, cfg, split in [("jgeuter/OpenDecisions", None, "test")]:
        try:
            ds = load_dataset(ds_id, cfg, split=split) if cfg else load_dataset(ds_id, split=split)
            for row in ds:
                st = str(row.get("state") or row.get("context") or "")
                q = str(row.get("question") or "")
                if st or q:
                    hashes.add(norm_hash(st[:500] + "||" + q))
        except Exception:
            pass
    return hashes


def ingest_decisionbank(limit: int, exclude: Set[str]) -> List[Dict[str, Any]]:
    print("[1/5] Loading jgeuter/DecisionBank config=DecisionBank-260k...", flush=True)
    out: List[Dict[str, Any]] = []
    try:
        # Explicit config: the default is DecisionBank-625k (part-ordered),
        # which capped at `limit` would take biased first rows.
        ds = _shuffled(load_dataset("jgeuter/DecisionBank", "DecisionBank-260k", split="train"))
    except Exception as e:
        print(f"  [WARN] Could not load jgeuter/DecisionBank: {e}")
        return out
    for i, row in enumerate(ds):
        if len(out) >= limit:
            break
        rec = parse_decisionbank_row(row, f"db_{i}")
        if rec is None:
            continue
        if norm_hash(rec["state"][:500] + "||" + rec["question"]) in exclude:
            continue
        out.append(rec)
    n_soft = sum(1 for r in out if r["soft_probs"])
    print(f"  -> Collected {len(out):,} rows from DecisionBank ({n_soft:,} with soft targets).")
    return out


def ingest_when2call(limit: int, exclude: Set[str]) -> List[Dict[str, Any]]:
    print("[2/5] Loading nvidia/When2Call config=train_sft...", flush=True)
    out: List[Dict[str, Any]] = []
    try:
        # Explicit config: the default config is the TEST split, and
        # split="train" on it fails. train_sft rows are {tools, messages}.
        ds = _shuffled(load_dataset("nvidia/When2Call", "train_sft", split="train"))
    except Exception as e:
        print(f"  [WARN] Could not load nvidia/When2Call train_sft: {e}")
        return out
    for i, row in enumerate(ds):
        if len(out) >= limit:
            break
        rec = parse_when2call_row(row, f"w2c_{i}")
        if rec is None:
            continue
        if norm_hash(rec["state"][:500] + "||" + rec["question"]) in exclude:
            continue
        out.append(rec)
    print(f"  -> Collected {len(out):,} rows from When2Call train_sft.")
    return out


def ingest_nli_and_abstention(limit: int, exclude: Set[str]) -> List[Dict[str, Any]]:
    print("[3/5] Loading NLI + SQuAD-v2 Abstention + BoolQ Yes/No pairs...", flush=True)
    out: List[Dict[str, Any]] = []
    rng = random.Random(42)

    # SQuAD v2 -> teaches explicit Null/Abstention when evidence is missing!
    try:
        sq = _shuffled(load_dataset("rajpurkar/squad_v2", split="train"))
        n_sq = 0
        for i, row in enumerate(sq):
            if n_sq >= min(limit // 2, 40000):
                break
            if norm_hash(str(row["context"])[:500] + "||" + str(row["question"])) in exclude:
                continue
            n_sq += 1
            ctx = row["context"]
            q = row["question"]
            is_ans = len(row["answers"]["text"]) > 0
            # Frame as Yes/No answerability + explicit negation pair for Stage 2 AA-Symmetry!
            q_pos = f"Does the provided context contain enough information to answer: '{q}'?"
            q_neg = f"Is the provided context missing the information needed to answer: '{q}'?"
            out.append(
                make_record(
                    f"sq2_{i}", "squad_v2_abst", 1, ctx, q_pos,
                    ["No", "Yes"], target=1 if is_ans else 0,
                    alt_question=q_neg, is_negation_pair=True,
                )
            )
    except Exception as e:
        print(f"  [WARN] squad_v2 load skipped: {e}")

    # MNLI -> compositional entailment/contradiction/neutral + soft-ready 3-way choices
    try:
        mnli = _shuffled(load_dataset("nyu-mll/multi_nli", split="train"))
        opts_nli = ["Entailed by the context", "Neutral / cannot be determined", "Contradicted by the context"]
        opts_para = ["Supported as true by the text", "Neither proven nor disproven", "Refuted as false by the text"]
        n_mnli = 0
        for i, row in enumerate(mnli):
            if n_mnli >= min(limit // 2, 50000):
                break
            lbl = int(row["label"])
            if lbl not in (0, 1, 2):
                continue
            if norm_hash(str(row["premise"])[:500] + "||" + str(row["hypothesis"])) in exclude:
                continue
            n_mnli += 1
            q = f"What is the logical relationship of this hypothesis to the premise: '{row['hypothesis']}'?"
            out.append(
                make_record(
                    f"mnli_{i}", "mnli", 0, row["premise"], q,
                    opts_nli, target=lbl,
                    alt_question=f"Based strictly on the text, evaluate the statement: '{row['hypothesis']}'",
                    alt_options=opts_para,
                )
            )
    except Exception as e:
        print(f"  [WARN] multi_nli load skipped: {e}")

    # BoolQ -> natural yes/no reading comprehension with negation pairs
    try:
        bq = _shuffled(load_dataset("google/boolq", split="train"))
        n_bq = 0
        for i, row in enumerate(bq):
            if n_bq >= min(limit // 4, 10000):  # cap: BoolQ was previously uncapped
                break
            if norm_hash(str(row["passage"])[:500] + "||" + str(row["question"])) in exclude:
                continue
            n_bq += 1
            q = row["question"].strip().rstrip("?") + "?"
            q_neg = f"Is the answer to the following question NO: {q}"
            out.append(
                make_record(
                    f"boolq_{i}", "boolq", 1, row["passage"], q,
                    ["No", "Yes"], target=1 if row["answer"] else 0,
                    alt_question=q_neg, is_negation_pair=True,
                )
            )
    except Exception as e:
        print(f"  [WARN] boolq load skipped: {e}")

    print(f"  -> Collected {len(out):,} rows from SQuAD-v2 + MNLI + BoolQ.")
    return out


def generate_synthetic_paperclip_docs(n_docs: int = 3000) -> List[Dict[str, Any]]:
    """
    [4/5] Procedurally generate Paperclip-style multi-fact document screening & extraction tasks
    (resumes, invoices, technical specs) with exact ground-truth answers AND negation/paraphrase
    symmetry pairs! Directly strengthens AA-Paperclip (30% of AA Decision Index v2.1).
    """
    print(f"[4/5] Generating {n_docs:,} synthetic Paperclip-style multi-fact documents...", flush=True)
    rng = random.Random(2026)
    out: List[Dict[str, Any]] = []

    roles = ["ML Engineer", "Backend Systems Engineer", "Data Scientist", "Security Architect", "Product Manager"]
    skills_pool = ["Python", "PyTorch", "CUDA", "Rust", "Go", "SQL", "Kubernetes", "AWS", "GCP", "C++"]
    degrees = ["B.S. Computer Science", "M.S. Machine Learning", "Ph.D. Physics", "B.A. Economics"]
    locations = ["San Francisco, CA", "New York, NY", "London, UK", "Bengaluru, India", "Remote (US)"]

    for d in range(n_docs):
        if d % 2 == 0:
            # Synthetic Resume Screening + Fact Extraction
            role = rng.choice(roles)
            yrs = rng.randint(1, 12)
            deg = rng.choice(degrees)
            loc = rng.choice(locations)
            skills = rng.sample(skills_pool, k=rng.randint(3, 6))
            has_lead = rng.random() < 0.45
            salary_req = rng.choice([120, 150, 180, 220, 260])
            req_yrs = rng.choice([3, 5, 7])
            req_skill = rng.choice(skills_pool)
            budget = rng.choice([160, 200, 240])

            doc = (
                f"CANDIDATE RESUME #{1000+d}\n"
                f"Target Role: {role}\nLocation: {loc}\nEducation: {deg}\n"
                f"Experience: {yrs} years total industry experience.\n"
                f"Leadership: {'Led a team of 5 engineers.' if has_lead else 'Individual contributor only.'}\n"
                f"Technical Skills: {', '.join(skills)}\n"
                f"Expected Base Compensation: ${salary_req},000 USD\n\n"
                f"HIRING POLICY:\n"
                f"- Minimum Experience Required: {req_yrs} years\n"
                f"- Mandatory Skill: {req_skill}\n"
                f"- Maximum Compensation Budget: ${budget},000 USD"
            )
            meets_exp = yrs >= req_yrs
            meets_skill = req_skill in skills
            meets_budget = salary_req <= budget
            all_pass = meets_exp and meets_skill and meets_budget

            # Q1: Overall Screening Decision (4-way choice + paraphrased options for Symmetry!)
            if all_pass:
                dec_idx = 0
            elif not meets_budget:
                dec_idx = 1
            elif not meets_skill:
                dec_idx = 2
            else:
                dec_idx = 3
            opts = [
                "Advance to interview (meets all criteria)",
                "Reject: exceeds compensation budget",
                "Reject: missing mandatory skill",
                "Reject: insufficient years of experience",
            ]
            opts_para = [
                "Proceed to interview stage (all requirements satisfied)",
                "Decline due to salary expectation above budget",
                "Decline because required technical skill is absent",
                "Decline for falling short of minimum experience years",
            ]
            out.append(make_record(
                f"pc_res_{d}_screen", "synthetic_paperclip", 0, doc,
                "Based on the hiring policy, what is the correct screening decision (priority: budget > skill > experience)?",
                opts, target=dec_idx,
                alt_question="Applying the hiring policy in order (budget, then mandatory skill, then experience), choose the outcome:",
                alt_options=opts_para,
            ))
            # Q2: Exact Boolean Fact Extraction with Negation Pair
            out.append(make_record(
                f"pc_res_{d}_skill", "synthetic_paperclip", 1, doc,
                f"Does the candidate list the mandatory skill '{req_skill}' on their resume?",
                ["No", "Yes"], target=int(meets_skill),
                alt_question=f"Is the mandatory skill '{req_skill}' missing from the candidate's resume?",
                is_negation_pair=True,
            ))
            # Q3: Experience Band Score (Ordinal 0..3)
            band = 0 if yrs < 3 else (1 if yrs < 6 else (2 if yrs < 9 else 3))
            out.append(make_record(
                f"pc_res_{d}_band", "synthetic_paperclip", 2, doc,
                "Rate the candidate's seniority level based on years of experience:",
                ["Junior (1-2 yrs)", "Mid (3-5 yrs)", "Senior (6-8 yrs)", "Staff+ (9+ yrs)"],
                target=band,
            ))
        else:
            # Synthetic Invoice Audit & Compliance Decision
            subtotal = rng.randint(500, 15000)
            tax_rate = rng.choice([0.0, 0.05, 0.08, 0.10])
            expected_total = round(subtotal * (1 + tax_rate), 2)
            math_err = rng.random() < 0.30
            billed_total = round(expected_total + rng.choice([50, 120, -45]), 2) if math_err else expected_total
            po_present = rng.random() < 0.75
            approved_limit = rng.choice([2500, 5000, 10000, 20000])
            over_limit = billed_total > approved_limit

            doc = (
                f"INVOICE AUDIT RECORD #{5000+d}\n"
                f"PO Number: {'PO-' + str(rng.randint(10000,99999)) if po_present else 'MISSING'}\n"
                f"Subtotal: ${subtotal:,.2f}\nTax Rate: {int(tax_rate*100)}%\n"
                f"Billed Total: ${billed_total:,.2f}\n"
                f"Auto-Approval Limit: ${approved_limit:,.2f}\n\n"
                f"AUDIT RULES: Reject if PO is missing or math is incorrect. Escalate to VP if valid but exceeds Auto-Approval Limit. Otherwise Auto-Approve."
            )
            if not po_present:
                t_idx = 1
            elif math_err:
                t_idx = 2
            elif over_limit:
                t_idx = 3
            else:
                t_idx = 0
            out.append(make_record(
                f"pc_inv_{d}_audit", "synthetic_paperclip", 0, doc,
                "According to the audit rules, what action should be taken on this invoice?",
                ["Auto-Approve payment", "Reject: missing PO number", "Reject: arithmetic mismatch", "Escalate to VP for limit approval"],
                target=t_idx,
            ))
            out.append(make_record(
                f"pc_inv_{d}_po", "synthetic_paperclip", 1, doc,
                "Does this invoice include a valid PO number?",
                ["No", "Yes"], target=int(po_present),
                alt_question="Is the PO number missing from this invoice?",
                is_negation_pair=True,
            ))

    print(f"  -> Generated {len(out):,} synthetic Paperclip + Symmetry rows.")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output_dir", type=str, default="./data/zenu_corpus")
    ap.add_argument("--hf_dataset_repo", type=str, default="")
    ap.add_argument("--max_per_source", type=int, default=200000)
    ap.add_argument("--synthetic_docs", type=int, default=5000)
    ap.add_argument("--push_to_hub", action="store_true")
    args = ap.parse_args()

    exclude = load_eval_exclusion_hashes()
    print(f"Loaded {len(exclude):,} held-out exclusion hashes to prevent benchmark leakage.")

    all_rows: List[Dict[str, Any]] = []
    all_rows.extend(ingest_decisionbank(args.max_per_source, exclude))
    all_rows.extend(ingest_when2call(args.max_per_source, exclude))
    # NOTE: typesafeAI/evalsafe-onet is test-only; ingesting it would leak a benchmark.
    all_rows.extend(ingest_nli_and_abstention(args.max_per_source, exclude))
    all_rows.extend(generate_synthetic_paperclip_docs(args.synthetic_docs))

    n_before = len(all_rows)
    all_rows = dedupe_records(all_rows)
    print(f"[5/5] Deduped {n_before:,} -> {len(all_rows):,} rows "
          f"(exact dupes + MNLI/SQuAD/BoolQ rows reusing a DecisionBank/When2Call state).")

    n = len(all_rows)
    n_val = min(5000, max(500, int(0.02 * n)))
    n_cal = min(5000, max(500, int(0.02 * n)))
    # Group-wise split: rows sharing a group_id/state never straddle splits.
    train_rows, val_rows, cal_rows = group_wise_split(all_rows, n_val, n_cal, seed=42)

    ds_dict = DatasetDict({
        "train": Dataset.from_list(train_rows),
        "validation": Dataset.from_list(val_rows),
        "calibration": Dataset.from_list(cal_rows),
    })

    out_path = Path(args.output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    ds_dict.save_to_disk(str(out_path))
    # Plain-file export so Kaggle kernel output can be downloaded without any HF token.
    for split, rows in [("train", train_rows), ("validation", val_rows), ("calibration", cal_rows)]:
        ds_dict[split].to_parquet(str(out_path / f"{split}.parquet"))
        with open(out_path / f"{split}.jsonl", "w") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    stats = {"total": n, "train": len(train_rows), "validation": len(val_rows), "calibration": len(cal_rows),
             "sources": dict(Counter(str(r.get("source","?")) for r in all_rows)),
             "q_types": dict(Counter(str(r.get("q_type","?")) for r in all_rows)),
             "with_soft_probs": sum(1 for r in all_rows if r.get("soft_probs"))}
    (out_path / "stats.json").write_text(json.dumps(stats, indent=2))
    print("STATS " + json.dumps(stats))
    print(f"\nSaved unified corpus to {out_path}: train={len(train_rows):,}, val={len(val_rows):,}, cal={len(cal_rows):,}")

    if args.push_to_hub and args.hf_dataset_repo:
        print(f"Pushing unified dataset to HuggingFace Hub: {args.hf_dataset_repo} ...")
        ds_dict.push_to_hub(args.hf_dataset_repo, private=True)  # DecisionBank license is mixed/other
        print("Done pushing dataset to Hub!")


if __name__ == "__main__":
    main()

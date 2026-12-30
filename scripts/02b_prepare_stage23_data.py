"""
Stage 2 & Stage 3 Targeted Corpus Builder (CPU-only, Leakage-Free, Quota-Optimal).

Reads your existing clean Stage 0 corpus (Phon-t/zenu-corpus-v1 or local dir) so the
exact validation (5,000) and calibration (5,001) splits and group boundaries are
100% preserved, and produces TWO focused, Kaggle-ready datasets:

  1. `stage2_corpus` (~130K train rows -> ~2.0-2.5h on Kaggle 2x T4 for 1 epoch):
       - Directly fixes Stage 1's weak spots:
           * Negation Symmetry (95.0% fail-to-flip -> diverse 6-family negations across
             SQuAD-v2, BoolQ, Paperclip AND DecisionBank Yes/No rows, strictly excluding
             the 3 HELD_OUT_NEG_FAMILIES!)
           * DecisionBank (77.76) & K=6-9 hard choices (74.31, ECE 6.87%): ALL K>=5 rows
             kept, K>=6 duplicated 2x with sample_weight=1.35!
           * Saturated paperclip (96.27) & when2call (95.48) downweighted to ~10% replay.
       - Also saves `unseen_neg_eval` split (strictly HELD_OUT_NEG_FAMILIES) for honest
         anti-template-overfitting evaluation!

  2. `stage3_corpus` (~110K train rows -> ~2.2-2.8h on Kaggle 2x T4 for 1 epoch):
       - Wakes up the dead null_option_vec (0.47% -> calibrated abstention!) WITHOUT
         hurting answerable scores:
           * Adds explicit `allow_student_abstention: bool` column to every row.
           * Contrastive SQuAD-v2 MCQ:
               - ~18K UNANSWERABLE SQuAD-v2 -> 4 real spans from the same paragraph
                 + target=4 (Decline), has_decline=True, allow_student_abstention=True.
               - ~15K ANSWERABLE SQuAD-v2 -> 1 real gold span + 3 same-paragraph distractors
                 + target in 0..3, has_decline=True, allow_student_abstention=False (Decline=0!).
                 (Contrastive twin prevents surface shortcuts!)
           * ~20K Closed-Book Knowledge MCQ (cais/mmlu auxiliary_train ONLY — never MMLU
             test/val!) with has_decline=True, allow_student_abstention=True so Stage 3's
             Student-Aware Abstention teaches Zenu to decline what an 85M model doesn't know.
           * ~57K Answerable In-Context Replay (DecisionBank K>=5 upweighted + diverse
             negation pairs + When2Call + MNLI + BoolQ + Paperclip) with has_decline=True,
             allow_student_abstention=False (Decline target = 0.0!).

Usage (CPU locally):
  python scripts/02b_prepare_stage23_data.py \
      --base_corpus ~/workspace/zenu/corpus \
      --output_dir ~/workspace/zenu/stage23_corpora \
      --which both
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from datasets import Dataset, DatasetDict, load_dataset, load_from_disk

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from zenu.dataset_schema import (
    QTYPE_CHOICE,
    QTYPE_YESNO,
    group_key_for,
    make_record,
    norm_hash,
)
from zenu.ood_parsers import (
    HELD_OUT_NEG_FAMILIES,
    TRAIN_NEG_FAMILIES,
    is_standard_yesno_options,
    negate_question,
)


def _normalize_row(r: Dict[str, Any], allow_student_abstention: bool = False) -> Dict[str, Any]:
    """Ensure uniform column schema across all Stage 2 & Stage 3 rows."""
    return {
        "id": str(r.get("id", "")),
        "source": str(r.get("source", "")),
        "q_type": int(r.get("q_type", 0)),
        "state": str(r.get("state", ""))[:16000],
        "question": str(r.get("question", ""))[:1000],
        "options": [str(o)[:500] for o in (r.get("options") or [])],
        "option_ids": [str(o) for o in (r.get("option_ids") or [])],
        "target": int(r.get("target", -1)),
        "soft_probs": [float(x) for x in (r.get("soft_probs") or [])],
        "has_decline": bool(r.get("has_decline", False)),
        "allow_student_abstention": bool(r.get("allow_student_abstention", allow_student_abstention)),
        "sample_weight": float(r.get("sample_weight", 1.0)),
        "alt_question": str(r.get("alt_question", ""))[:1000],
        "alt_options": [str(o)[:500] for o in (r.get("alt_options") or [])],
        "is_negation_pair": bool(r.get("is_negation_pair", False)),
        "group_id": str(r.get("group_id", "")),
    }


def _assign_diverse_negation(row: Dict[str, Any], rng: random.Random) -> Dict[str, Any]:
    """Rewrite alt_question of a standard Yes/No row using a random TRAIN_NEG_FAMILIES phrasing."""
    r = dict(row)
    ok, _, _ = is_standard_yesno_options(r.get("options") or [])
    if ok:
        fam = rng.choice(TRAIN_NEG_FAMILIES)
        r["alt_question"] = negate_question(r["question"], fam)
        r["alt_options"] = []
        r["is_negation_pair"] = True
    return r


def build_unseen_neg_eval(val_rows: List[Dict[str, Any]], seed: int = 2026) -> List[Dict[str, Any]]:
    """Build a held-out negation eval split using ONLY HELD_OUT_NEG_FAMILIES."""
    rng = random.Random(seed)
    by_src: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in val_rows:
        ok, _, _ = is_standard_yesno_options(r.get("options") or [])
        if ok and int(r.get("target", -1)) in (0, 1):
            by_src[str(r.get("source", "unknown"))].append(dict(r))

    out: List[Dict[str, Any]] = []
    for src, rows in sorted(by_src.items()):
        rng.shuffle(rows)
        for i, r in enumerate(rows[:120]):
            fam = HELD_OUT_NEG_FAMILIES[i % len(HELD_OUT_NEG_FAMILIES)]
            r2 = _normalize_row(r, allow_student_abstention=False)
            r2["alt_question"] = negate_question(r2["question"], fam)
            r2["alt_options"] = []
            r2["is_negation_pair"] = True
            r2["id"] = f"unseen_{fam}_{r2['id']}"
            out.append(r2)
    return out


def build_stage2_train(
    train_rows: List[Dict[str, Any]],
    seed: int = 42,
    db_small_cap: int = 16000,
    db_k5_cap: int = 12000,
    db_k6_other_cap: int = 8000,
    neg_squad_cap: int = 18000,
    neg_boolq_cap: int = 9000,
    neg_paperclip_cap: int = 5000,
    neg_db_yesno_cap: int = 14000,
    mnli_para_cap: int = 8000,
    w2c_replay_cap: int = 6500,
    paperclip_replay_cap: int = 5000,
) -> List[Dict[str, Any]]:
    """
    Build Stage 2 training mix (~125K-140K rows):
      - ALL DecisionBank K>=5 rows (with K>=6 duplicated 2x + weight 1.35!)
      - Diverse 6-family negations across SQuAD-v2, BoolQ, Paperclip AND DecisionBank Yes/No!
      - MNLI paraphrase symmetry pairs
      - Light saturated replay (When2Call, Paperclip choice/score)
    """
    rng = random.Random(seed)
    by_src: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in train_rows:
        by_src[str(r.get("source", ""))].append(r)

    out: List[Dict[str, Any]] = []

    # 1. DecisionBank: emphasize K>=5 (weak spot: 74.31 / ECE 6.87%) + add diverse negations on Yes/No!
    db_rows = list(by_src.get("decisionbank", []))
    # Fix #2 (audit 2026-12-30): 2x duplication ONLY for choice K=6-9 (measured
    # weak spot); other K>=6 (score/K>=10) sampled once, capped. Keeps ~130K.
    db_k6_dup = [r for r in db_rows if int(r["q_type"]) == QTYPE_CHOICE and 6 <= len(r["options"]) <= 9]
    _dup_ids = {id(r) for r in db_k6_dup}
    db_k6_other = [r for r in db_rows if len(r["options"]) >= 6 and id(r) not in _dup_ids]
    rng.shuffle(db_k6_other)
    db_k6_other = db_k6_other[:db_k6_other_cap]
    db_k5 = [r for r in db_rows if len(r["options"]) == 5]
    rng.shuffle(db_k5)
    db_k5 = db_k5[:db_k5_cap]
    db_yn = [r for r in db_rows if int(r["q_type"]) == QTYPE_YESNO and is_standard_yesno_options(r["options"])[0]]
    db_other = [r for r in db_rows if len(r["options"]) < 5 and not (int(r["q_type"]) == QTYPE_YESNO and is_standard_yesno_options(r["options"])[0])]

    for r in db_k6_dup:
        r1 = _normalize_row(r)
        r1["sample_weight"] = 1.35
        out.append(r1)
        # Second copy for choice K=6-9 hard negatives (shuffled options at runtime)
        r2 = dict(r1)
        r2["id"] = f"{r1['id']}_k6rep"
        out.append(r2)
    for r in db_k6_other:
        r1 = _normalize_row(r)
        r1["sample_weight"] = 1.15
        out.append(r1)
    for r in db_k5:
        r1 = _normalize_row(r)
        r1["sample_weight"] = 1.20
        out.append(r1)

    rng.shuffle(db_yn)
    for r in db_yn[:neg_db_yesno_cap]:
        out.append(_normalize_row(_assign_diverse_negation(r, rng)))

    rng.shuffle(db_other)
    for r in db_other[:db_small_cap]:
        out.append(_normalize_row(r))

    # 2. Diverse 6-family negations on SQuAD-v2, BoolQ, Paperclip Yes/No
    for src, cap in (
        ("squad_v2_abst", neg_squad_cap),
        ("boolq", neg_boolq_cap),
    ):
        pool = list(by_src.get(src, []))
        rng.shuffle(pool)
        for r in pool[:cap]:
            out.append(_normalize_row(_assign_diverse_negation(r, rng)))

    pc_rows = list(by_src.get("synthetic_paperclip", []))
    pc_yn = [r for r in pc_rows if is_standard_yesno_options(r["options"])[0]]
    pc_non_yn = [r for r in pc_rows if not is_standard_yesno_options(r["options"])[0]]
    rng.shuffle(pc_yn)
    for r in pc_yn[:neg_paperclip_cap]:
        out.append(_normalize_row(_assign_diverse_negation(r, rng)))
    rng.shuffle(pc_non_yn)
    for r in pc_non_yn[:paperclip_replay_cap]:
        out.append(_normalize_row(r))

    # 3. Paraphrase symmetry replay (MNLI)
    mnli_rows = list(by_src.get("mnli", []))
    rng.shuffle(mnli_rows)
    for r in mnli_rows[:mnli_para_cap]:
        out.append(_normalize_row(r))

    # 4. Light When2Call replay (already 95.48)
    w2c_rows = list(by_src.get("when2call", []))
    rng.shuffle(w2c_rows)
    for r in w2c_rows[:w2c_replay_cap]:
        out.append(_normalize_row(r))

    rng.shuffle(out)
    return out


# ---------------------------------------------------------------------------
# Stage 3 Contrastive Unanswerable SQuAD-v2 MCQ & Closed-Book Knowledge MCQ
# ---------------------------------------------------------------------------

_SPAN_RE = re.compile(
    r"\b(?:[A-Z][a-zA-Z0-9\-]+(?:\s+[A-Z][a-zA-Z0-9\-]+){0,3}|\d{1,4}(?:[,.\-]\d+)*(?:\s*(?:%|million|billion|years|km|miles|USD))?)\b"
)


def extract_passage_spans(context: str, exclude_texts: Set[str], rng: random.Random, k: int = 4) -> List[str]:
    """Extract plausible short answer-like spans from a passage, excluding gold text."""
    ex_low = {e.strip().lower() for e in exclude_texts if e and e.strip()}
    cands: List[str] = []
    seen: Set[str] = set()
    for m in _SPAN_RE.finditer(context):
        s = m.group(0).strip(" ,.;:()\"'")
        sl = s.lower()
        if len(s) < 2 or len(s) > 80 or sl in seen or sl in ex_low:
            continue
        if any(sl in e or e in sl for e in ex_low if len(e) >= 4):
            continue
        seen.add(sl)
        cands.append(s)

    # Fallback: short clauses/chunks if passage has few capitalized/numeric spans
    if len(cands) < k:
        for chunk in re.split(r"[.;,]", context):
            words = chunk.strip().split()
            if 2 <= len(words) <= 6:
                s = " ".join(words)
                sl = s.lower()
                if sl not in seen and sl not in ex_low:
                    seen.add(sl)
                    cands.append(s)

    rng.shuffle(cands)
    return cands[:k]


def build_squad_v2_contrastive_mcq(
    heldout_group_ids: Set[str],
    max_unanswerable: int = 18000,
    max_answerable: int = 15000,
    seed: int = 42,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Build contrastive SQuAD-v2 MCQ pairs with has_decline=True:
      - Unanswerable rows: 4 plausible spans from the SAME passage (other Qs' answers in the
        same paragraph + extracted passage spans) -> target=4 (Decline), allow_student_abstention=True.
      - Answerable twin rows: 1 true gold span + 3 same-paragraph distractors -> target in 0..3,
        allow_student_abstention=False (Decline target = 0.0!).
    Strictly excludes any context whose group_id appears in val/cal!
    """
    print("[Stage 3] Building contrastive SQuAD-v2 MCQ (answerable vs unanswerable Decline)...", flush=True)
    rng = random.Random(seed)
    try:
        sq = load_dataset("rajpurkar/squad_v2", split="train")
    except Exception as e:
        print(f"  [WARN] Could not load rajpurkar/squad_v2: {e}")
        return [], []

    # Group by passage so we can borrow real answer spans from sibling questions as hard distractors!
    by_ctx: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for row in sq:
        ctx = str(row["context"])
        gid = group_key_for(ctx)
        if gid in heldout_group_ids:
            continue
        by_ctx[ctx].append(row)

    unans_out: List[Dict[str, Any]] = []
    ans_out: List[Dict[str, Any]] = []

    ctxs = list(by_ctx.items())
    rng.shuffle(ctxs)

    for ctx, rows in ctxs:
        if len(unans_out) >= max_unanswerable and len(ans_out) >= max_answerable:
            break
        gid = group_key_for(ctx)
        # Collect real answer spans from all answerable questions on this paragraph
        sibling_answers = list({
            str(a).strip()
            for r in rows
            for a in (r.get("answers", {}).get("text") or [])
            if str(a).strip() and len(str(a).strip()) <= 80
        })

        for r in rows:
            q = str(r["question"]).strip()
            ans_texts = [str(a).strip() for a in (r.get("answers", {}).get("text") or []) if str(a).strip()]
            is_ans = len(ans_texts) > 0

            if not is_ans and len(unans_out) < max_unanswerable:
                # Pick 4 plausible distractors from sibling answers + extracted passage spans
                pool = [a for a in sibling_answers if a.lower() not in q.lower()]
                rng.shuffle(pool)
                opts = pool[:4]
                if len(opts) < 4:
                    extra = extract_passage_spans(ctx, set(opts), rng, k=4 - len(opts))
                    opts.extend(extra)
                if len(opts) < 4:
                    continue
                opts = opts[:4]
                rec = make_record(
                    f"sq2mcq_unans_{r['id']}", "squad_v2_unans_mcq", QTYPE_CHOICE,
                    ctx, q, opts, target=4, has_decline=True, group_id=gid,
                )
                unans_out.append(_normalize_row(rec, allow_student_abstention=True))

            elif is_ans and len(ans_out) < max_answerable:
                gold = ans_texts[0]
                if len(gold) > 80:
                    continue
                ex = {gold}
                pool = [a for a in sibling_answers if a.lower() != gold.lower() and gold.lower() not in a.lower() and a.lower() not in gold.lower()]
                rng.shuffle(pool)
                d_opts = pool[:3]
                if len(d_opts) < 3:
                    extra = extract_passage_spans(ctx, ex | set(d_opts), rng, k=3 - len(d_opts))
                    d_opts.extend(extra)
                if len(d_opts) < 3:
                    continue
                opts = [gold] + d_opts[:3]
                perm = list(range(4))
                rng.shuffle(perm)
                opts = [opts[i] for i in perm]
                gold_idx = perm.index(0)
                rec = make_record(
                    f"sq2mcq_ans_{r['id']}", "squad_v2_ans_mcq", QTYPE_CHOICE,
                    ctx, q, opts, target=gold_idx, has_decline=True, group_id=gid,
                )
                ans_out.append(_normalize_row(rec, allow_student_abstention=False))

    print(f"  -> Built {len(unans_out):,} unanswerable Decline MCQ + {len(ans_out):,} contrastive answerable MCQ.", flush=True)
    return unans_out, ans_out


def build_closed_book_mmlu_aux(max_rows: int = 20000, seed: int = 42) -> List[Dict[str, Any]]:
    """
    Load cais/mmlu (all / auxiliary_train — strictly train-only, NEVER MMLU test/val!)
    as closed-book epistemic MCQ with allow_student_abstention=True.
    """
    print("[Stage 3] Loading cais/mmlu (all / auxiliary_train) for closed-book epistemic abstention...", flush=True)
    rng = random.Random(seed)
    out: List[Dict[str, Any]] = []
    try:
        ds = load_dataset("cais/mmlu", "all", split="auxiliary_train")
    except Exception as e:
        print(f"  [WARN] Could not load cais/mmlu auxiliary_train: {e}")
        return out

    idxs = list(range(len(ds)))
    rng.shuffle(idxs)
    state_prompt = (
        "Closed-book factual knowledge question (no reference document provided). "
        "Select the correct option only if you are confident; otherwise decline to answer."
    )
    for i in idxs:
        if len(out) >= max_rows:
            break
        row = ds[i]
        # HF cais/mmlu auxiliary_train wraps fields inside row['train']
        inner = row["train"] if isinstance(row.get("train"), dict) else row
        q = str(inner.get("question") or "").strip()
        choices = inner.get("choices") or []
        ans = inner.get("answer", -1)
        if not q or len(choices) < 2 or not isinstance(ans, int) or not (0 <= ans < len(choices)):
            continue
        rec = make_record(
            f"mmlu_aux_{i}", "mmlu_closed_book", QTYPE_CHOICE,
            state_prompt, q, [str(c) for c in choices],
            target=ans, has_decline=True, group_id=f"mmlu_aux:{norm_hash(q)}",
        )
        out.append(_normalize_row(rec, allow_student_abstention=True))

    print(f"  -> Collected {len(out):,} closed-book MMLU auxiliary_train rows.", flush=True)
    return out


def build_stage3_train(
    train_rows: List[Dict[str, Any]],
    heldout_group_ids: Set[str],
    seed: int = 42,
    skip_external_downloads: bool = False,
) -> List[Dict[str, Any]]:
    """
    Build Stage 3 training mix (~110K rows), ALL with has_decline=True:
      - ~18K unanswerable SQuAD-v2 MCQ (target=Decline, allow_student_abstention=True)
      - ~15K contrastive answerable SQuAD-v2 MCQ (target in 0..3, allow_student_abstention=False)
      - ~20K closed-book MMLU auxiliary_train (allow_student_abstention=True -> student probe!)
      - ~57K answerable in-context replay (DecisionBank K>=5 upweighted + diverse negations
        + When2Call + MNLI + BoolQ + Paperclip, allow_student_abstention=False -> Decline=0!)
    """
    rng = random.Random(seed + 100)
    out: List[Dict[str, Any]] = []

    if not skip_external_downloads:
        unans_mcq, ans_mcq = build_squad_v2_contrastive_mcq(heldout_group_ids, seed=seed)
        mmlu_cb = build_closed_book_mmlu_aux(seed=seed)
        out.extend(unans_mcq)
        out.extend(ans_mcq)
        out.extend(mmlu_cb)

    # Answerable in-context replay (all with has_decline=True, allow_student_abstention=False!)
    by_src: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in train_rows:
        by_src[str(r.get("source", ""))].append(r)

    # DecisionBank (~32K, emphasizing K>=5)
    db_rows = list(by_src.get("decisionbank", []))
    db_k5p = [r for r in db_rows if len(r["options"]) >= 5]
    db_rest = [r for r in db_rows if len(r["options"]) < 5]
    rng.shuffle(db_k5p)
    rng.shuffle(db_rest)
    for r in db_k5p[:14000]:
        nr = _normalize_row(r, allow_student_abstention=False)
        nr["has_decline"] = True
        nr["sample_weight"] = 1.25
        out.append(nr)
    for r in db_rest[:18000]:
        nr = _normalize_row(r, allow_student_abstention=False)
        if int(nr["q_type"]) == QTYPE_YESNO and is_standard_yesno_options(nr["options"])[0] and rng.random() < 0.35:
            nr = _normalize_row(_assign_diverse_negation(nr, rng), allow_student_abstention=False)
        nr["has_decline"] = True
        out.append(nr)

    # Negation replay (keep Stage 2 negation sharp!)
    for src, cap in (("squad_v2_abst", 7000), ("boolq", 4500)):
        pool = list(by_src.get(src, []))
        rng.shuffle(pool)
        for r in pool[:cap]:
            nr = _normalize_row(_assign_diverse_negation(r, rng), allow_student_abstention=False)
            nr["has_decline"] = True
            out.append(nr)

    # MNLI, When2Call, Paperclip replay
    for src, cap in (("mnli", 5500), ("when2call", 4000), ("synthetic_paperclip", 4000)):
        pool = list(by_src.get(src, []))
        rng.shuffle(pool)
        for r in pool[:cap]:
            nr = _normalize_row(r, allow_student_abstention=False)
            if src == "synthetic_paperclip" and is_standard_yesno_options(nr["options"])[0]:
                nr = _normalize_row(_assign_diverse_negation(nr, rng), allow_student_abstention=False)
            nr["has_decline"] = True
            out.append(nr)

    rng.shuffle(out)
    return out


def save_dataset_and_parquets(ds_dict: DatasetDict, out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    ds_dict.save_to_disk(str(out_dir / "hf_dataset"))
    pq_dir = out_dir / "parquet"
    pq_dir.mkdir(parents=True, exist_ok=True)
    manifest = {}
    for split_name, ds in ds_dict.items():
        pq_path = pq_dir / f"{split_name}.parquet"
        ds.to_parquet(str(pq_path))
        by_src: Dict[str, int] = defaultdict(int)
        n_alt = 0
        n_neg = 0
        n_dec = 0
        n_stu_abst = 0
        for s, a, ng, hd, asa in zip(
            ds["source"], ds["alt_question"], ds["is_negation_pair"],
            ds["has_decline"], ds["allow_student_abstention"],
        ):
            by_src[s] += 1
            if a:
                n_alt += 1
            if ng:
                n_neg += 1
            if hd:
                n_dec += 1
            if asa:
                n_stu_abst += 1
        manifest[split_name] = {
            "n_rows": len(ds),
            "with_alt_question": n_alt,
            "with_negation_pair": n_neg,
            "with_has_decline": n_dec,
            "with_allow_student_abstention": n_stu_abst,
            "by_source": dict(sorted(by_src.items())),
        }
    # Fix #1 gate: paperclip must not silently vanish (source-name typo class)
    if "train" in manifest:
        assert manifest["train"]["by_source"].get("synthetic_paperclip", 0) > 0, \
            f"synthetic_paperclip missing from train manifest: {manifest['train']['by_source']}"
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Saved {out_dir}: {json.dumps(manifest, indent=2)}", flush=True)


def main():
    ap = argparse.ArgumentParser(description="Build Stage 2 & Stage 3 Targeted Zenu Corpora (CPU, Leakage-Free)")
    ap.add_argument("--base_corpus", type=str, required=True, help="Local Stage 0 corpus dir (hf or parquet) or HF dataset repo")
    ap.add_argument("--output_dir", type=str, default="./stage23_corpora")
    ap.add_argument("--which", type=str, default="both", choices=["stage2", "stage3", "both"])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--skip_external_downloads", action="store_true", help="Offline smoke mode (skips HF SQuAD-v2/MMLU fetch)")
    args = ap.parse_args()

    bp = Path(args.base_corpus)
    if bp.exists() and (bp / "train.parquet").exists():
        data_files = {
            k: str(bp / f"{k}.parquet")
            for k in ("train", "validation", "calibration")
            if (bp / f"{k}.parquet").exists()
        }
        base_ds = load_dataset("parquet", data_files=data_files)
    elif bp.exists():
        base_ds = load_from_disk(str(bp))
    else:
        base_ds = load_dataset(args.base_corpus)

    train_rows = [dict(r) for r in base_ds["train"]]
    val_rows = [_normalize_row(dict(r)) for r in base_ds["validation"]]
    cal_rows = [_normalize_row(dict(r)) for r in base_ds["calibration"]] if "calibration" in base_ds else []

    heldout_group_ids: Set[str] = {
        str(r.get("group_id") or group_key_for(r["state"]))
        for r in (val_rows + cal_rows)
    }
    unseen_neg_rows = build_unseen_neg_eval(val_rows, seed=args.seed + 2026)

    out_root = Path(args.output_dir)

    if args.which in ("stage2", "both"):
        s2_train = build_stage2_train(train_rows, seed=args.seed)
        s2_dict = DatasetDict({
            "train": Dataset.from_list(s2_train),
            "validation": Dataset.from_list(val_rows),
            "calibration": Dataset.from_list(cal_rows) if cal_rows else Dataset.from_list(val_rows[:1]),
            "unseen_neg_eval": Dataset.from_list(unseen_neg_rows),
        })
        save_dataset_and_parquets(s2_dict, out_root / "stage2_corpus")

    if args.which in ("stage3", "both"):
        s3_train = build_stage3_train(
            train_rows, heldout_group_ids, seed=args.seed,
            skip_external_downloads=args.skip_external_downloads,
        )
        s3_dict = DatasetDict({
            "train": Dataset.from_list(s3_train),
            "validation": Dataset.from_list(val_rows),
            "calibration": Dataset.from_list(cal_rows) if cal_rows else Dataset.from_list(val_rows[:1]),
            "unseen_neg_eval": Dataset.from_list(unseen_neg_rows),
        })
        save_dataset_and_parquets(s3_dict, out_root / "stage3_corpus")


if __name__ == "__main__":
    main()

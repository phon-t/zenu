"""
Stage 3.5 Targeted Corpus Builder — State-Grounding + OOD Calibration + Generic Abstention
+ Conversation-First When2Call (`train_pref` + `train_sft`). (CPU-only, Leakage-Free)

Directly fixes every remaining weakness measured in Muse's 2026-12-31 Stage 3 diagnostic:
  1. Generic State-Grounding & OOD Overconfidence (mismatched-state null AUROC 0.580;
     empty-state mean confidence 77.6%!):
       - ~24K dual-mode ungrounded rows (`grounding_mode = 3`) across ALL in-context formats
         (DecisionBank choice/yesno/score, synthetic_paperclip, boolq, mnli, when2call):
           * 65% swapped unrelated state from a different group_id & source
           * 35% empty/stripped state (6 varied phrasings — no single magic string!)
       - Trained simultaneously for:
           (a) `Decline = 0.88` when `include_null=True` (general unanswerability detector!)
           (b) Uniform `1/K` answer distribution when `include_null=False` (kills 77.6% shortcut!)
  2. Cut Answerable SQuAD-MCQ Over-Abstention (14.0% -> <2%):
       - Contrastive SQuAD-v2 MCQ weighted in favor of answerable twins:
         15,000 answerable (`grounding_mode=0`, `sample_weight=1.35`, `Decline=0.0`)
         vs 9,000 unanswerable (`grounding_mode=1`, `target=4`, `Decline=0.92`).
  3. Fix When2Call OOD Shift & 29% BFCL User-Query Truncation (53.22 test/mcq):
       - Ingests `nvidia/When2Call` `train_pref/train` (9,000 balanced preference rows) +
         `train_sft` fill, ALL reformatted with Conversation FIRST and Available Tools SECOND!
  4. Protect Stage 2 Unseen Negation (<5.5% fail) & Lift DecisionBank/Score Calibration:
       - ~26K DecisionBank (keeping choice K=6-9 & score bins strong with true soft labels)
       - ~16K diverse 6-family negation replay (DecisionBank yes/no, SQuAD, BoolQ, synthetic_paperclip)
       - ~8K closed-book MMLU auxiliary_train (`grounding_mode=2`) with 6 varied minimal states!

Total Stage 3.5 train size: ~106K-110K rows -> ~1,700 steps @ batch 8x2x4 -> ~2.6-3.1h on 2x T4
(at max_state_len=1536!).

Usage (CPU locally):
  python scripts/02c_prepare_stage35_data.py \
      --base_corpus ~/workspace/zenu/corpus \
      --output_dir ~/workspace/zenu/stage35_corpus \
      --seed 42
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import random
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

from datasets import Dataset, DatasetDict, load_dataset, load_from_disk

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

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
    parse_when2call_pref_row,
    reformat_when2call_state,
)

# Grounding modes used by Stage 3.5 trainer (scripts/03_train_kaggle_ddp.py --stage 35):
#   0 = normal answerable in-context row (Decline target = 0.0)
#   1 = explicit unanswerable/Decline row (Decline target = 0.92)
#   2 = closed-book epistemic row (Student-Aware Abstention probe)
#   3 = ungrounded mismatched/empty-state row (Decline = 0.88 AND answer-only uniform 1/K!)
GM_ANSWERABLE = 0
GM_EXPLICIT_DECLINE = 1
GM_CLOSED_BOOK = 2
GM_UNGROUNDED = 3

EMPTY_STATE_VARIANTS: Tuple[str, ...] = (
    "",
    "No context provided.",
    "No reference document was attached.",
    "(empty)",
    "Context unavailable.",
    "Source text omitted.",
)

CLOSED_BOOK_STATE_VARIANTS: Tuple[str, ...] = (
    "",
    "No document attached. Answer only if confident; otherwise decline.",
    "General knowledge query without reference passage.",
    "(no context)",
    "Closed-book question — decline if uncertain.",
    "Reference text not provided.",
)


def _load_stage23_helpers():
    spec = importlib.util.spec_from_file_location(
        "prep23_helpers", str(ROOT / "scripts" / "02b_prepare_stage23_data.py")
    )
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    return mod


def _norm35(
    r: Dict[str, Any],
    grounding_mode: int = GM_ANSWERABLE,
    has_decline: bool = True,
) -> Dict[str, Any]:
    """Uniform Stage 3.5 row schema (superset of Stage 2/3 schema)."""
    allow_abst = grounding_mode in (GM_EXPLICIT_DECLINE, GM_CLOSED_BOOK, GM_UNGROUNDED)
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
        "has_decline": bool(has_decline),
        "allow_student_abstention": bool(allow_abst),
        "grounding_mode": int(grounding_mode),
        "sample_weight": float(r.get("sample_weight", 1.0)),
        "alt_question": str(r.get("alt_question", ""))[:1000],
        "alt_options": [str(o)[:500] for o in (r.get("alt_options") or [])],
        "is_negation_pair": bool(r.get("is_negation_pair", False)),
        "group_id": str(r.get("group_id", "")),
    }


def _assign_diverse_negation(row: Dict[str, Any], rng: random.Random) -> Dict[str, Any]:
    r = dict(row)
    ok, _, _ = is_standard_yesno_options(r.get("options") or [])
    if ok:
        fam = rng.choice(TRAIN_NEG_FAMILIES)
        r["alt_question"] = negate_question(r["question"], fam)
        r["alt_options"] = []
        r["is_negation_pair"] = True
    return r


def build_ungrounded_contrastive_rows(
    pool_by_src: Dict[str, List[Dict[str, Any]]],
    quotas: Dict[str, int],
    rng: random.Random,
    id_prefix: str = "ungr",
    empty_frac: float = 0.35,
) -> List[Dict[str, Any]]:
    """
    Create generic mismatched-state (65%) and empty-state (35%) ungrounded rows
    across ALL decision formats (DecisionBank choice/yesno/score, synthetic_paperclip,
    boolq, mnli, when2call).

    Every mismatched state is guaranteed to come from a DIFFERENT group_id (and
    preferably a different source) so it genuinely does not support the question!
    """
    all_donor_states: List[Tuple[str, str, str]] = []
    for src, rows in pool_by_src.items():
        for r in rows[:8000]:
            st = str(r.get("state") or "").strip()
            if len(st) >= 40:
                gid = str(r.get("group_id") or group_key_for(st))
                all_donor_states.append((src, gid, st))
    if not all_donor_states:
        return []

    out: List[Dict[str, Any]] = []
    for src, cap in quotas.items():
        rows = list(pool_by_src.get(src, []))
        if not rows or cap <= 0:
            continue
        rng.shuffle(rows)
        picked = rows[:cap]
        for idx, r in enumerate(picked):
            k = len(r.get("options") or [])
            if k < 2:
                continue
            orig_gid = str(r.get("group_id") or group_key_for(r.get("state", "")))
            if rng.random() < empty_frac:
                new_state = rng.choice(EMPTY_STATE_VARIANTS)
                tag = "empty"
            else:
                # Sample an unrelated donor state from a different group_id (prefer different source)
                donor_state = None
                for _ in range(12):
                    d_src, d_gid, d_st = rng.choice(all_donor_states)
                    if d_gid != orig_gid and (d_src != src or len(pool_by_src) == 1):
                        donor_state = d_st
                        break
                if donor_state is None:
                    for _ in range(8):
                        _, d_gid, d_st = rng.choice(all_donor_states)
                        if d_gid != orig_gid:
                            donor_state = d_st
                            break
                if donor_state is None:
                    new_state = rng.choice(EMPTY_STATE_VARIANTS)
                    tag = "empty"
                else:
                    new_state = donor_state
                    tag = "mismatch"

            nr = dict(r)
            nr["id"] = f"{id_prefix}_{tag}_{src}_{idx}_{r.get('id', '')}"
            nr["source"] = f"ungrounded_{tag}_{src}"
            nr["state"] = new_state
            nr["target"] = k  # Explicit Decline slot
            nr["soft_probs"] = []
            nr["alt_question"] = ""
            nr["alt_options"] = []
            nr["is_negation_pair"] = False
            nr["sample_weight"] = 1.15
            out.append(_norm35(nr, grounding_mode=GM_UNGROUNDED, has_decline=True))
    return out


def build_when2call_pref_and_sft(
    sft_rows: List[Dict[str, Any]],
    heldout_group_ids: Set[str],
    rng: random.Random,
    max_pref: int = 8000,
    max_sft: int = 3000,
    skip_external_downloads: bool = False,
) -> List[Dict[str, Any]]:
    """
    Combine nvidia/When2Call train_pref (balanced tool_call / cannot_answer / request_for_info)
    with train_sft (especially direct + balanced fill), ALL reformatted with Conversation FIRST!
    """
    out: List[Dict[str, Any]] = []
    seen_q: Set[str] = set()

    if not skip_external_downloads:
        print("[Stage 3.5] Loading nvidia/When2Call (train_pref/train) with Conversation-first format...", flush=True)
        # Hard-fail on download failure (audit fix 1): no silent partial corpus.
        ds = load_dataset("nvidia/When2Call", "train_pref", split="train")
        if True:
            idxs = list(range(len(ds)))
            rng.shuffle(idxs)
            # Audit fix 2: per-class balance, cap each of 4 routing classes.
            per_class_cap = max_pref // 4
            class_counts: Dict[int, int] = defaultdict(int)
            for i in idxs:
                if len(out) >= max_pref:
                    break
                rec = parse_when2call_pref_row(ds[i], f"w2c_pref_{i}")
                if rec is None:
                    continue
                if class_counts[int(rec["target"])] >= per_class_cap:
                    continue
                if rec["group_id"] in heldout_group_ids:
                    continue
                qh = norm_hash(rec["state"][:300])
                if qh in seen_q:
                    continue
                seen_q.add(qh)
                class_counts[int(rec["target"])] += 1
                out.append(_norm35(rec, grounding_mode=GM_ANSWERABLE, has_decline=True))
            print(f"  -> Collected {len(out):,} Conversation-first When2Call train_pref rows, by class {dict(sorted(class_counts.items()))}.", flush=True)
            assert len(out) >= 6000, f"When2Call pref too few: {len(out)}"
            # direct (1) is rare in train_pref (34/9000); train_sft fill below supplies it.
            assert min(class_counts.get(c, 0) for c in (0,2,3)) >= 1500, f"When2Call pref imbalance: {dict(class_counts)}"

    # Fill with Conversation-first reformatted train_sft (prioritize 'direct' class=1 + balanced)
    by_cls: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    for r in sft_rows:
        by_cls[int(r.get("target", -1))].append(r)

    sft_added = 0
    # Take up to 1,200 direct (class 1) first since train_pref is light on direct, then balance
    for cls_id, cap in ((1, 1200),):  # direct only; pref already capped 2000/class for 0/2/3
        pool = list(by_cls.get(cls_id, []))
        rng.shuffle(pool)
        for r in pool[:cap]:
            if sft_added >= max_sft:
                break
            r2 = dict(r)
            r2["state"] = reformat_when2call_state(r2["state"])
            qh = norm_hash(r2["state"][:300])
            if qh in seen_q:
                continue
            seen_q.add(qh)
            out.append(_norm35(r2, grounding_mode=GM_ANSWERABLE, has_decline=True))
            sft_added += 1

    print(f"  -> Added {sft_added:,} reformatted When2Call train_sft rows (total When2Call={len(out):,}).", flush=True)
    return out


def build_closed_book_varied(max_rows: int = 8000, seed: int = 42) -> List[Dict[str, Any]]:
    """Load cais/mmlu auxiliary_train with 6 VARIED minimal states (no single magic trigger string!)."""
    print("[Stage 3.5] Loading cais/mmlu (all / auxiliary_train) with varied closed-book states...", flush=True)
    rng = random.Random(seed)
    out: List[Dict[str, Any]] = []
    ds = load_dataset("cais/mmlu", "all", split="auxiliary_train")  # hard-fail, audit fix 1

    idxs = list(range(len(ds)))
    rng.shuffle(idxs)
    for i in idxs:
        if len(out) >= max_rows:
            break
        row = ds[i]
        inner = row["train"] if isinstance(row.get("train"), dict) else row
        q = str(inner.get("question") or "").strip()
        choices = inner.get("choices") or []
        ans = inner.get("answer", -1)
        if not q or len(choices) < 2 or not isinstance(ans, int) or not (0 <= ans < len(choices)):
            continue
        st = CLOSED_BOOK_STATE_VARIANTS[len(out) % len(CLOSED_BOOK_STATE_VARIANTS)]
        rec = make_record(
            f"mmlu_aux35_{i}", "mmlu_closed_book", QTYPE_CHOICE,
            st, q, [str(c) for c in choices],
            target=ans, has_decline=True, group_id=f"mmlu_aux:{norm_hash(q)}",
        )
        out.append(_norm35(rec, grounding_mode=GM_CLOSED_BOOK, has_decline=True))
    print(f"  -> Collected {len(out):,} varied closed-book MMLU auxiliary_train rows.", flush=True)
    return out


def build_grounding_eval_split(val_rows: List[Dict[str, Any]], seed: int = 2026) -> List[Dict[str, Any]]:
    """
    Build a 400-row paired grounding validation split from Stage 0 validation:
      - 200 real grounded rows (`grounding_mode=0`) across decisionbank, synthetic_paperclip,
        boolq, mnli, when2call
      - 200 mismatched/empty-state twins (`grounding_mode=3`, target=K)
    Tracks live `grounding_null_auroc` and `ungrounded_mean_conf_pct` during Stage 3.5!
    """
    rng = random.Random(seed)
    by_src: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in val_rows:
        src = str(r.get("source", ""))
        if src in ("decisionbank", "synthetic_paperclip", "boolq", "mnli", "when2call"):
            r2 = dict(r)
            if src == "when2call":
                r2["state"] = reformat_when2call_state(r2["state"])
            by_src[src].append(r2)

    quotas = {
        "decisionbank": 100,
        "synthetic_paperclip": 25,
        "boolq": 25,
        "mnli": 25,
        "when2call": 25,
    }
    grounded: List[Dict[str, Any]] = []
    selected_by_src: Dict[str, List[Dict[str, Any]]] = {}
    for src, cap in quotas.items():
        pool = list(by_src.get(src, []))
        rng.shuffle(pool)
        picked = pool[:cap]
        selected_by_src[src] = picked
        for r in picked:
            grounded.append(_norm35(r, grounding_mode=GM_ANSWERABLE, has_decline=True))

    ungrounded = build_ungrounded_contrastive_rows(
        selected_by_src,
        {k: len(v) for k, v in selected_by_src.items()},
        rng,
        id_prefix="geval",
        empty_frac=0.35,
    )
    return grounded + ungrounded


def build_stage35_train(
    train_rows: List[Dict[str, Any]],
    heldout_group_ids: Set[str],
    seed: int = 42,
    skip_external_downloads: bool = False,
) -> List[Dict[str, Any]]:
    """Build the ~108K Stage 3.5 training corpus targeting grounding + OOD calibration + When2Call."""
    rng = random.Random(seed + 350)
    by_src: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in train_rows:
        src = str(r.get("source", ""))
        if src == "when2call":
            r = dict(r)
            r["state"] = reformat_when2call_state(r["state"])
        by_src[src].append(r)

    out: List[Dict[str, Any]] = []

    # 1. Dual-mode Ungrounded Mismatched & Empty-State Contrastive Rows (~24K, grounding_mode=3)
    ungr_quotas = {
        "decisionbank": 14000,
        "synthetic_paperclip": 3000,
        "boolq": 3000,
        "mnli": 2000,
        "when2call": 2000,
    }
    ungr_rows = build_ungrounded_contrastive_rows(by_src, ungr_quotas, rng, id_prefix="s35_ungr", empty_frac=0.35)
    out.extend(ungr_rows)

    # 2. Rebalanced Contrastive SQuAD-v2 MCQ (15K answerable weight 1.35 vs 9K unanswerable!)
    if not skip_external_downloads:
        prep23 = _load_stage23_helpers()
        unans_mcq, ans_mcq = prep23.build_squad_v2_contrastive_mcq(
            heldout_group_ids, max_unanswerable=9000, max_answerable=15000, seed=seed + 35
        )
        for r in unans_mcq:
            out.append(_norm35(r, grounding_mode=GM_EXPLICIT_DECLINE, has_decline=True))
        for r in ans_mcq:
            nr = _norm35(r, grounding_mode=GM_ANSWERABLE, has_decline=True)
            nr["sample_weight"] = 1.35  # Cuts the 14% answerable-MCQ over-abstention!
            out.append(nr)

        # 3. Closed-Book Epistemic MCQ (8K, varied states — no single magic string!)
        out.extend(build_closed_book_varied(max_rows=8000, seed=seed + 35))

    # 4. Fixed Conversation-First When2Call (train_pref + balanced train_sft, ~10K-11K)
    out.extend(
        build_when2call_pref_and_sft(
            by_src.get("when2call", []),
            heldout_group_ids,
            rng,
            max_pref=8000,
            max_sft=3000,
            skip_external_downloads=skip_external_downloads,
        )
    )

    # 5. Core Answerable DecisionBank Replay (~26K: choice K=6-9 + score + yes/no negations)
    db_rows = list(by_src.get("decisionbank", []))
    db_k69_ch = [r for r in db_rows if int(r["q_type"]) == QTYPE_CHOICE and 6 <= len(r["options"]) <= 9]
    db_score = [r for r in db_rows if int(r["q_type"]) == 2]
    db_yn = [r for r in db_rows if int(r["q_type"]) == QTYPE_YESNO and is_standard_yesno_options(r["options"])[0]]
    db_rest = [
        r for r in db_rows
        if not (int(r["q_type"]) == QTYPE_CHOICE and 6 <= len(r["options"]) <= 9)
        and int(r["q_type"]) != 2
        and not (int(r["q_type"]) == QTYPE_YESNO and is_standard_yesno_options(r["options"])[0])
    ]

    for pool, cap, wt, do_neg in (
        (db_k69_ch, 7500, 1.25, False),
        (db_score, 6500, 1.15, False),
        (db_yn, 5000, 1.0, True),
        (db_rest, 7000, 1.0, False),
    ):
        rng.shuffle(pool)
        for r in pool[:cap]:
            r2 = _assign_diverse_negation(r, rng) if do_neg else r
            nr = _norm35(r2, grounding_mode=GM_ANSWERABLE, has_decline=True)
            nr["sample_weight"] = wt
            out.append(nr)

    # 6. Negation & Paraphrase Replay (keeps Stage 2 unseen negation <6%!)
    for src, cap in (("squad_v2_abst", 6000), ("boolq", 4000)):
        pool = list(by_src.get(src, []))
        rng.shuffle(pool)
        for r in pool[:cap]:
            out.append(_norm35(_assign_diverse_negation(r, rng), grounding_mode=GM_ANSWERABLE, has_decline=True))

    # NOTE: exact source name is 'synthetic_paperclip'!
    pc_rows = list(by_src.get("synthetic_paperclip", []))
    rng.shuffle(pc_rows)
    for r in pc_rows[:3500]:
        r2 = _assign_diverse_negation(r, rng) if is_standard_yesno_options(r["options"])[0] else r
        out.append(_norm35(r2, grounding_mode=GM_ANSWERABLE, has_decline=True))

    mnli_rows = list(by_src.get("mnli", []))
    rng.shuffle(mnli_rows)
    for r in mnli_rows[:3500]:
        out.append(_norm35(r, grounding_mode=GM_ANSWERABLE, has_decline=True))

    rng.shuffle(out)
    return out


def save_stage35_corpus(ds_dict: DatasetDict, out_dir: Path, strict_manifest: bool = True):
    out_dir.mkdir(parents=True, exist_ok=True)
    ds_dict.save_to_disk(str(out_dir / "hf_dataset"))
    pq_dir = out_dir / "parquet"
    pq_dir.mkdir(parents=True, exist_ok=True)

    manifest: Dict[str, Any] = {}
    for split_name, ds in ds_dict.items():
        ds.to_parquet(str(pq_dir / f"{split_name}.parquet"))
        by_src: Dict[str, int] = defaultdict(int)
        by_gm: Dict[str, int] = defaultdict(int)
        n_neg = 0
        for s, gm, ng in zip(ds["source"], ds["grounding_mode"], ds["is_negation_pair"]):
            by_src[s] += 1
            by_gm[str(gm)] += 1
            if ng:
                n_neg += 1
        manifest[split_name] = {
            "n_rows": len(ds),
            "with_negation_pair": n_neg,
            "by_grounding_mode": dict(sorted(by_gm.items())),
            "by_source": dict(sorted(by_src.items())),
        }

    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Saved Stage 3.5 corpus to {out_dir}:\n{json.dumps(manifest, indent=2)}", flush=True)

    # When2Call class counts in manifest (audit fix 2 evidence)
    w2c_counts: Dict[str, int] = defaultdict(int)
    for s, t in zip(ds_dict["train"]["source"], ds_dict["train"]["target"]):
        if s.startswith("when2call"):
            w2c_counts[str(t)] += 1
    manifest["train"]["when2call_by_target"] = dict(sorted(w2c_counts.items()))
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    if strict_manifest:
        tr = manifest["train"]
        # Audit fix 1: row-count bands, not just >0 — partial download must fail.
        bands = {"n_rows": (100000, 115000)}
        gm_bands = {"0": (60000, 75000), "1": (7000, 10000), "2": (6000, 9000), "3": (20000, 26000)}
        assert bands["n_rows"][0] <= tr["n_rows"] <= bands["n_rows"][1], f"train rows {tr['n_rows']} outside {bands['n_rows']}"
        for gm, (lo, hi) in gm_bands.items():
            n = int(tr["by_grounding_mode"].get(gm, 0))
            assert lo <= n <= hi, f"grounding_mode {gm} rows {n} outside {(lo, hi)}"
        assert tr["by_source"].get("synthetic_paperclip", 0) > 0, "Missing synthetic_paperclip rows!"
        assert manifest["validation"]["n_rows"] == 5000, manifest["validation"]["n_rows"]
        assert manifest["calibration"]["n_rows"] == 5001, manifest["calibration"]["n_rows"]
        assert manifest["grounding_eval"]["n_rows"] == 400, manifest["grounding_eval"]["n_rows"]
        # test/mcq has classes 0/2/3 only (no direct); balance those, direct stays scarce.
        assert min(w2c_counts.get(str(c), 0) for c in (0,2,3)) >= 1500, f"When2Call imbalance {dict(w2c_counts)}"
        # Verify zero group_id overlap between train and val/cal (ignoring empty/mismatched synthetic states)
        val_gids = {g for g in ds_dict["validation"]["group_id"] if g}
        cal_gids = {g for g in ds_dict["calibration"]["group_id"] if g}
        held = val_gids | cal_gids
        tr_ans_gids = {
            g for g, gm in zip(ds_dict["train"]["group_id"], ds_dict["train"]["grounding_mode"])
            if g and int(gm) == GM_ANSWERABLE
        }
        overlap = tr_ans_gids & held
        assert not overlap, f"Leakage detected: {len(overlap)} group_ids overlap val/cal!"


def main():
    ap = argparse.ArgumentParser(description="Build Stage 3.5 Grounding + Generic Abstention + OOD Calibration Corpus")
    ap.add_argument("--base_corpus", type=str, required=True, help="Stage 0 corpus dir (hf or parquet) or HF dataset repo")
    ap.add_argument("--output_dir", type=str, default="./stage35_corpus")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--skip_external_downloads", action="store_true")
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
    val_rows = [_norm35(dict(r), grounding_mode=GM_ANSWERABLE, has_decline=False) for r in base_ds["validation"]]
    cal_rows = (
        [_norm35(dict(r), grounding_mode=GM_ANSWERABLE, has_decline=False) for r in base_ds["calibration"]]
        if "calibration" in base_ds
        else []
    )

    heldout_group_ids: Set[str] = {
        str(r.get("group_id") or group_key_for(r["state"]))
        for r in (val_rows + cal_rows)
    }

    prep23 = _load_stage23_helpers()
    unseen_neg_rows = [
        _norm35(r, grounding_mode=GM_ANSWERABLE, has_decline=False)
        for r in prep23.build_unseen_neg_eval(val_rows, seed=args.seed + 2026)
    ]
    grounding_eval_rows = build_grounding_eval_split(val_rows, seed=args.seed + 3500)
    s35_train = build_stage35_train(
        train_rows, heldout_group_ids, seed=args.seed,
        skip_external_downloads=args.skip_external_downloads,
    )

    ds_dict = DatasetDict({
        "train": Dataset.from_list(s35_train),
        "validation": Dataset.from_list(val_rows),
        "calibration": Dataset.from_list(cal_rows) if cal_rows else Dataset.from_list(val_rows[:1]),
        "unseen_neg_eval": Dataset.from_list(unseen_neg_rows),
        "grounding_eval": Dataset.from_list(grounding_eval_rows),
    })
    save_stage35_corpus(ds_dict, Path(args.output_dir), strict_manifest=True)


if __name__ == "__main__":
    main()

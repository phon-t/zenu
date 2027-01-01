"""
Stage 4 Targeted Corpus Builder — Long-Doc Score/Choice Calibration + Real-Doc Choice
Discrimination + When2Call tool_call Recovery + Same-Source Mismatch Abstention.

(CPU-only, Leakage-Free, Strict Hard-Failing Manifest Bands)

Directly targets every measured weakness from ZENU-V1CAL-REPORT (2026-12-31):
  1. Long-Doc Score & Choice Calibration (EvalSafe Score 44.89/ECE 44.33%, OpenDecisions Score 56.42):
       - 16,000 nvidia/HelpSteer2 (train only, CC-BY-4.0, mean 1,911 chars, up to 6,838 chars!)
         graded on official 5-level ordinal rubrics (0..4) with ordinal Gaussian smoothing
         (sigma=0.55 -> ~0.72 peak / ~0.14 adjacent bins, matching human/consensus rubric spread!)
         and trained with strictly proper Ranked Probability Score (lambda_rps=0.40).
       - 10,000 long-document-prioritized DecisionBank score rows (preserving soft labels).
  2. Real-Document Choice Discrimination (OpenDecisions Choice 56.48/ECE 22.15%, EvalSafe Choice 49.67):
       - 16,000 ehovy/race (high/train only, mean 1,795 chars, max 2,549 chars — fits 1536 ctx!)
         holistic multi-paragraph 4-way reading comprehension & inference.
       - 12,000 long-document-prioritized DecisionBank choice rows (K>=3, preserving soft labels).
  3. When2Call tool_call Recovery (tool_call 37.31 vs request_for_info 80.28 / cannot_answer 72.68):
       - Conversation-first train_pref + train_sft: 2,800 tool_call (sample_weight=1.55!),
         2,000 request_for_info, 2,000 cannot_answer, + all scarce direct (~90-120).
       - ZERO when2call rows in ungrounded_mismatch (prevents suppressing tool_call!).
  4. Same-Source Mismatch Abstention (19.0% mismatch -> 70%+) WITHOUT Answerable Regression:
       - 16,000 grounding_mode=3 rows: 85% STRICTLY SAME-SOURCE mismatches
         (d_src == src and d_gid != orig_gid!) across DecisionBank, RACE, HelpSteer2,
         synthetic_paperclip, BoolQ, MNLI + 15% empty-state.
       - Rebalanced SQuAD-v2 MCQ: 11,000 answerable (weight=1.40, Decline=0.0) vs 5,000 unanswerable
         to drive answerable SQuAD over-abstention down from 10.67% -> <4%.
       - grounding_eval split (500 rows) uses 250 grounded + 200 STRICTLY SAME-SOURCE mismatches
         + 50 empty-state twins so live training metrics mirror the hard 600-row mismatch probe!

Total Stage 4 train size: ~110,300 rows -> ~1,720 steps @ batch 8x2x4 -> ~2.6-2.9h on Kaggle 2x T4!

Usage (CPU locally):
  python scripts/02d_prepare_stage4_data.py \
      --base_corpus ~/workspace/zenu/corpus \
      --output_dir ~/workspace/zenu/stage4_corpus \
      --seed 42
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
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
    QTYPE_SCORE,
    QTYPE_YESNO,
    group_key_for,
    make_record,
    norm_hash,
)
from zenu.ood_parsers import (
    TRAIN_NEG_FAMILIES,
    is_standard_yesno_options,
    negate_question,
    parse_when2call_pref_row,
    reformat_when2call_state,
)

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

# Official 5-level ordinal rubrics for nvidia/HelpSteer2 (0..4)
HELPSTEER2_RUBRICS: Dict[str, Tuple[str, List[str]]] = {
    "helpfulness": (
        "Rate the overall helpfulness of the response to the user's request on a 0 to 4 scale.",
        [
            "0: Not helpful at all; completely fails to address the user's request or is unusable.",
            "1: Barely helpful; misses most key requirements or contains major gaps.",
            "2: Partially helpful; addresses part of the request but lacks completeness or usefulness.",
            "3: Helpful; addresses the request well with only minor omissions or room for polish.",
            "4: Extremely helpful; thorough, directly actionable, and fully satisfies the request.",
        ],
    ),
    "correctness": (
        "Rate the factual and logical correctness of the response with respect to the prompt on a 0 to 4 scale.",
        [
            "0: Completely incorrect, fabricated, or contradicts basic facts and requirements.",
            "1: Mostly incorrect with major factual, logical, or technical errors.",
            "2: Mixed accuracy; contains notable errors alongside some correct information.",
            "3: Mostly correct with at most minor inaccuracies or slight imprecision.",
            "4: Completely accurate, sound, and free of factual or logical errors.",
        ],
    ),
    "coherence": (
        "Rate the coherence, clarity, and organization of the response on a 0 to 4 scale.",
        [
            "0: Incoherent, garbled, or unreadable.",
            "1: Poorly organized, confusing, or hard to follow.",
            "2: Somewhat understandable but disjointed, repetitive, or unclear in places.",
            "3: Clear, well-structured, and easy to follow with minor phrasing issues.",
            "4: Exceptionally clear, logically structured, and effortless to read.",
        ],
    ),
    "complexity": (
        "Rate the intellectual depth and domain complexity of the response on a 0 to 4 scale.",
        [
            "0: Very basic, surface-level, or trivial language and concepts.",
            "1: Simple, introductory explanation with minimal technical depth.",
            "2: Moderate depth suitable for a general informed reader.",
            "3: Detailed and substantive with strong technical or analytical depth.",
            "4: Advanced, expert-level depth and sophisticated analysis.",
        ],
    ),
    "verbosity": (
        "Rate the verbosity and length of the response relative to what the prompt requires on a 0 to 4 scale.",
        [
            "0: Extremely terse or minimal (a few words or bare fragment).",
            "1: Concise and brief; gives just the core answer.",
            "2: Balanced length with appropriate supporting detail.",
            "3: Detailed and lengthy with substantial elaboration.",
            "4: Very verbose, exhaustive, or overly wordy.",
        ],
    ),
}

_RACE_ANSWER_MAP = {"A": 0, "B": 1, "C": 2, "D": 3}


def ordinal_smooth_probs(target: int, k: int, sigma: float = 0.55) -> List[float]:
    """
    Create realistic ordinal Gaussian soft target distribution for subjective score scales.
    For K=5, sigma=0.55: interior -> [0.001, 0.138, 0.722, 0.138, 0.001];
    boundary -> [0.838, 0.160, 0.002, 0.0, 0.0]. Preserves exact argmax = target!
    """
    if k <= 1 or not (0 <= target < k):
        return []
    raw = [math.exp(-0.5 * ((j - target) / sigma) ** 2) for j in range(k)]
    s = sum(raw)
    return [v / s for v in raw]


def _load_helper(name: str, rel_path: str):
    spec = importlib.util.spec_from_file_location(name, str(ROOT / rel_path))
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    return mod


def _norm4(
    r: Dict[str, Any],
    grounding_mode: int = GM_ANSWERABLE,
    has_decline: bool = True,
) -> Dict[str, Any]:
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


def build_helpsteer2_score_rows(
    max_rows: int = 16000,
    seed: int = 42,
) -> List[Dict[str, Any]]:
    """
    Ingest nvidia/HelpSteer2 (train split ONLY) as 5-level ordinal rubric score decisions.
    Prioritizes longer documents (>= 1,200 chars) and applies ordinal Gaussian smoothing
    so Zenu learns realistic rubric uncertainty matching EvalSafe & OpenDecisions!
    Hard-fails on download error.
    """
    print("[Stage 4] Loading nvidia/HelpSteer2 (default/train) for long-doc ordinal score rubrics...", flush=True)
    ds = load_dataset("nvidia/HelpSteer2", "default", split="train")
    rng = random.Random(seed)

    # Sort/bucket by document length so longer occupational/editorial documents are well represented
    indexed = []
    for i, row in enumerate(ds):
        prompt = str(row.get("prompt") or "").strip()
        resp = str(row.get("response") or "").strip()
        if not prompt or not resp:
            continue
        state = f"USER REQUEST:\n{prompt}\n\nDOCUMENT / RESPONSE TO EVALUATE:\n{resp}"
        indexed.append((len(state), i, state, row))

    # Take top 65% longest docs + random sample of remaining, sampling 1-2 attributes per doc
    indexed.sort(key=lambda x: -x[0])
    long_cut = int(len(indexed) * 0.65)
    long_pool = indexed[:long_cut]
    short_pool = indexed[long_cut:]
    rng.shuffle(long_pool)
    rng.shuffle(short_pool)
    ordered = long_pool + short_pool

    attrs = list(HELPSTEER2_RUBRICS.keys())
    out: List[Dict[str, Any]] = []
    for _, idx, state, row in ordered:
        if len(out) >= max_rows:
            break
        # Pick 1 attribute per doc (or 2 on long docs >= 2,000 chars) for diversity without overfitting one doc
        n_pick = 2 if len(state) >= 2000 else 1
        # ~75% quality (helpfulness/correctness/coherence) vs ~25% style
        # (complexity/verbosity): weights 1.0 each vs 0.5 each.
        _w = {"helpfulness": 1.0, "correctness": 1.0, "coherence": 1.0,
              "complexity": 0.5, "verbosity": 0.5}
        _pool = list(attrs); chosen_attrs = []
        for _ in range(min(n_pick, len(_pool))):
            _pick = rng.choices(_pool, weights=[_w[a] for a in _pool], k=1)[0]
            chosen_attrs.append(_pick); _pool.remove(_pick)
        gid = f"hs2:{norm_hash(state)}"
        for attr in chosen_attrs:
            if len(out) >= max_rows:
                break
            val = row.get(attr)
            if val is None or not isinstance(val, (int, float)):
                continue
            y = int(round(val))
            if not (0 <= y <= 4):
                continue
            q_text, opts = HELPSTEER2_RUBRICS[attr]
            soft = ordinal_smooth_probs(y, 5, sigma=0.55)
            rec = make_record(
                f"hs2_{idx}_{attr}", "helpsteer2", QTYPE_SCORE,
                state, q_text, opts,
                target=y, soft_probs=soft, has_decline=True,
                sample_weight=1.15, group_id=gid,
            )
            out.append(_norm4(rec, grounding_mode=GM_ANSWERABLE, has_decline=True))

    print(f"  -> Built {len(out):,} HelpSteer2 ordinal score rows (ordinal-smoothed sigma=0.55).", flush=True)
    return out


def build_race_high_choice_rows(
    max_rows: int = 16000,
    seed: int = 42,
) -> List[Dict[str, Any]]:
    """
    Ingest ehovy/race (high/train ONLY) as real multi-paragraph 4-way choice decisions.
    Hard-fails on download error.
    """
    print("[Stage 4] Loading ehovy/race (high/train) for real-document 4-way choice discrimination...", flush=True)
    ds = load_dataset("ehovy/race", "high", split="train")
    rng = random.Random(seed + 7)
    idxs = list(range(len(ds)))
    rng.shuffle(idxs)

    out: List[Dict[str, Any]] = []
    for i in idxs:
        if len(out) >= max_rows:
            break
        row = ds[i]
        article = str(row.get("article") or "").strip()
        q = str(row.get("question") or "").strip()
        opts = [str(o).strip() for o in (row.get("options") or [])]
        ans_letter = str(row.get("answer") or "").strip().upper()
        if not article or not q or len(opts) != 4 or ans_letter not in _RACE_ANSWER_MAP:
            continue
        tgt = _RACE_ANSWER_MAP[ans_letter]
        gid = f"race:{row.get('example_id') or norm_hash(article)}"
        rec = make_record(
            f"race_{i}", "race_high", QTYPE_CHOICE,
            article, q, opts,
            target=tgt, has_decline=True,
            sample_weight=1.10, group_id=gid,
        )
        out.append(_norm4(rec, grounding_mode=GM_ANSWERABLE, has_decline=True))

    print(f"  -> Built {len(out):,} RACE-High real-document 4-way choice rows.", flush=True)
    return out



def _when2call_user_turn_hash(state: str) -> str:
    """Normalized hash of user turn(s) only, format-agnostic (legacy/pref)."""
    s = str(state or "")
    if s.startswith("Conversation:\n"):
        conv = s[len("Conversation:\n"):].split("\n\nAvailable Tools:\n", 1)[0]
    elif "\n\nConversation:\n" in s:
        conv = s.split("\n\nConversation:\n", 1)[1]
    else:
        conv = s
    user_lines = []
    for line in conv.splitlines():
        low = line.strip().lower()
        if low.startswith("user:"):
            user_lines.append(line.strip()[5:].strip())
    text = " ".join(user_lines) if user_lines else conv.strip()
    text = " ".join(text.lower().split())
    return norm_hash(text) if text else ""

def build_when2call_tool_recovery(
    sft_rows: List[Dict[str, Any]],
    heldout_group_ids: Set[str],
    rng: random.Random,
    heldout_user_turn_hashes: Set[str] | None = None,
    cap_tool: int = 2800,
    cap_req: int = 2000,
    cap_cannot: int = 2000,
    skip_external_downloads: bool = False,
) -> Tuple[List[Dict[str, Any]], Dict[int, int]]:
    """
    Conversation-first When2Call specifically recovering tool_call (37.31 -> 65+!):
      - tool_call (0): up to 2,800 rows at sample_weight=1.55!
      - request_for_info (2): up to 2,000 rows (weight 1.0)
      - cannot_answer (3): up to 2,000 rows (weight 1.0)
      - direct (1): all available scarce rows (~80-120)
    Hard-fails on train_pref download error unless skip_external_downloads=True.
    """
    caps = {0: cap_tool, 1: 300, 2: cap_req, 3: cap_cannot}
    counts: Dict[int, int] = {0: 0, 1: 0, 2: 0, 3: 0}
    seen_q: Set[str] = set()
    out: List[Dict[str, Any]] = []

    def _try_add(rec: Dict[str, Any]):
        tgt = int(rec.get("target", -1))
        if tgt not in caps or counts[tgt] >= caps[tgt]:
            return
        if rec.get("group_id") in heldout_group_ids:
            return
        if heldout_user_turn_hashes and _when2call_user_turn_hash(rec.get("state", "")) in heldout_user_turn_hashes:
            return  # val/cal user-turn leakage exclusion (audit fix)
        qh = norm_hash(rec["state"])  # full-state dedupe (audit fix)
        if qh in seen_q:
            return
        seen_q.add(qh)
        nr = _norm4(rec, grounding_mode=GM_ANSWERABLE, has_decline=True)
        if tgt == 0:
            nr["sample_weight"] = 1.55  # Counter under-calling bias (tool_call was 37.31!)
        out.append(nr)
        counts[tgt] += 1

    if not skip_external_downloads:
        print("[Stage 4] Loading nvidia/When2Call (train_pref/train) for tool_call recovery...", flush=True)
        ds = load_dataset("nvidia/When2Call", "train_pref", split="train")
        idxs = list(range(len(ds)))
        rng.shuffle(idxs)
        for i in idxs:
            rec = parse_when2call_pref_row(ds[i], f"w2c4_pref_{i}")
            if rec is not None:
                _try_add(rec)

    # Top up any remaining class capacity (especially tool_call & direct) from Conversation-first train_sft
    sft_copy = list(sft_rows)
    rng.shuffle(sft_copy)
    for r in sft_copy:
        r2 = dict(r)
        r2["state"] = reformat_when2call_state(r2["state"])
        _try_add(r2)

    print(f"  -> Built {len(out):,} Conversation-first When2Call rows: by_target={counts}", flush=True)
    return out, counts


def build_same_source_ungrounded_rows(
    pool_by_src: Dict[str, List[Dict[str, Any]]],
    quotas: Dict[str, int],
    rng: random.Random,
    id_prefix: str = "s4_ungr",
    empty_frac: float = 0.15,
) -> Tuple[List[Dict[str, Any]], int, int]:
    """
    Build Stage 4 grounding_mode=3 rows:
      - (1 - empty_frac) = 85% STRICTLY SAME-SOURCE mismatches (`d_src == src and d_gid != orig_gid`)!
        Fixes Stage 3.5's cross-source style shortcut so Zenu genuinely checks semantic
        state-to-question grounding even when the swapped document has the exact same format!
      - empty_frac = 15% empty/stripped state (preserves 94%+ empty-state abstention).
      - NEVER includes when2call (swapped tools look like cannot_answer, not Decline!).
    """
    out: List[Dict[str, Any]] = []
    n_same_src = 0
    n_empty = 0

    for src, cap in quotas.items():
        rows = list(pool_by_src.get(src, []))
        if not rows or cap <= 0:
            continue
        donors = [
            (str(r.get("group_id") or group_key_for(r.get("state", ""))), str(r.get("state") or ""))
            for r in rows
            if len(str(r.get("state") or "").strip()) >= 40
        ]
        if len(donors) < 2:
            continue

        rng.shuffle(rows)
        for idx, r in enumerate(rows[:cap]):
            k = len(r.get("options") or [])
            if k < 2:
                continue
            orig_gid = str(r.get("group_id") or group_key_for(r.get("state", "")))
            use_empty = rng.random() < empty_frac
            new_state = None
            if not use_empty:
                for _ in range(16):
                    d_gid, d_st = rng.choice(donors)
                    if d_gid != orig_gid:
                        new_state = d_st
                        break
            if new_state is None:
                new_state = rng.choice(EMPTY_STATE_VARIANTS)
                tag = "empty"
                n_empty += 1
            else:
                tag = "samesrc"
                n_same_src += 1

            nr = dict(r)
            nr["id"] = f"{id_prefix}_{tag}_{src}_{idx}_{r.get('id', '')}"
            nr["source"] = f"ungrounded_{tag}_{src}"
            nr["state"] = new_state
            nr["target"] = k
            nr["soft_probs"] = []
            nr["alt_question"] = ""
            nr["alt_options"] = []
            nr["is_negation_pair"] = False
            nr["sample_weight"] = 1.15
            out.append(_norm4(nr, grounding_mode=GM_UNGROUNDED, has_decline=True))

    return out, n_same_src, n_empty


def build_stage4_grounding_eval(val_rows: List[Dict[str, Any]], seed: int = 4040) -> List[Dict[str, Any]]:
    """
    Build a 500-row hard grounding eval split from Stage 0 validation:
      - 250 real grounded rows (`grounding_mode=0`) across decisionbank, synthetic_paperclip, boolq, mnli
      - 200 STRICTLY SAME-SOURCE mismatch twins (`grounding_mode=3`, empty_frac=0.0)
      - 50 empty-state twins (`grounding_mode=3`, empty_frac=1.0)
    Directly mirrors the held-out paired same-source mismatch evaluation probe.
    """
    rng = random.Random(seed)
    by_src: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in val_rows:
        src = str(r.get("source", ""))
        if src in ("decisionbank", "synthetic_paperclip", "boolq", "mnli"):
            by_src[src].append(dict(r))

    quotas_g = {"decisionbank": 130, "synthetic_paperclip": 40, "boolq": 40, "mnli": 40}
    selected: Dict[str, List[Dict[str, Any]]] = {}
    grounded: List[Dict[str, Any]] = []
    for src, cap in quotas_g.items():
        pool = list(by_src.get(src, []))
        rng.shuffle(pool)
        picked = pool[:cap]
        selected[src] = picked
        for r in picked:
            grounded.append(_norm4(r, grounding_mode=GM_ANSWERABLE, has_decline=True))

    # 80% strictly same-source mismatch (200) + 20% empty (50)
    mismatch_quotas = {k: int(round(len(v) * 0.80)) for k, v in selected.items()}
    empty_quotas = {k: len(v) - mismatch_quotas[k] for k, v in selected.items()}

    mism, _, _ = build_same_source_ungrounded_rows(selected, mismatch_quotas, rng, id_prefix="geval4_mm", empty_frac=0.0)
    empt, _, _ = build_same_source_ungrounded_rows(selected, empty_quotas, rng, id_prefix="geval4_em", empty_frac=1.0)
    return grounded + mism + empt


def build_stage4_train(
    train_rows: List[Dict[str, Any]],
    heldout_group_ids: Set[str],
    heldout_user_turn_hashes: Set[str] | None = None,
    seed: int = 42,
    skip_external_downloads: bool = False,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Build the ~110K Stage 4 training corpus targeting all 4 brief priorities."""
    rng = random.Random(seed + 400)
    by_src: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in train_rows:
        by_src[str(r.get("source", ""))].append(r)

    out: List[Dict[str, Any]] = []
    extra_stats: Dict[str, Any] = {}

    # 1. External Real-Document Score (HelpSteer2) & Choice (RACE-High) + SQuAD MCQ + Closed-Book MMLU
    hs2_rows: List[Dict[str, Any]] = []
    race_rows: List[Dict[str, Any]] = []
    if not skip_external_downloads:
        hs2_rows = build_helpsteer2_score_rows(max_rows=16000, seed=seed + 40)
        race_rows = build_race_high_choice_rows(max_rows=16000, seed=seed + 40)
        out.extend(hs2_rows)
        out.extend(race_rows)

        # Contrastive SQuAD-v2 MCQ rebalanced heavily toward answerable (11K weight 1.40 vs 5K unans!)
        prep23 = _load_helper("prep23_h", "scripts/02b_prepare_stage23_data.py")
        unans_mcq, ans_mcq = prep23.build_squad_v2_contrastive_mcq(
            heldout_group_ids, max_unanswerable=5000, max_answerable=11000, seed=seed + 40
        )
        for r in unans_mcq:
            out.append(_norm4(r, grounding_mode=GM_EXPLICIT_DECLINE, has_decline=True))
        for r in ans_mcq:
            nr = _norm4(r, grounding_mode=GM_ANSWERABLE, has_decline=True)
            nr["sample_weight"] = 1.40
            out.append(nr)

        # Closed-book MMLU auxiliary_train replay (1.5K, 6 varied minimal states)
        prep35 = _load_helper("prep35_h", "scripts/02c_prepare_stage35_data.py")
        cb_rows = prep35.build_closed_book_varied(max_rows=1500, seed=seed + 40)
        for r in cb_rows:
            out.append(_norm4(r, grounding_mode=GM_CLOSED_BOOK, has_decline=True))

    # 2. When2Call Conversation-First tool_call Recovery (~7,300 rows)
    w2c_rows, w2c_counts = build_when2call_tool_recovery(
        by_src.get("when2call", []),
        heldout_group_ids,
        rng,
        heldout_user_turn_hashes=heldout_user_turn_hashes,
        cap_tool=2800,
        cap_req=2000,
        cap_cannot=2000,
        skip_external_downloads=skip_external_downloads,
    )
    out.extend(w2c_rows)
    extra_stats["when2call_by_target"] = {str(k): v for k, v in sorted(w2c_counts.items())}

    # 3. Long-Doc Prioritized DecisionBank (28,000 rows: 12K choice + 10K score + 6K yesno neg!)
    db_rows = list(by_src.get("decisionbank", []))
    db_choice = [r for r in db_rows if int(r["q_type"]) == QTYPE_CHOICE and len(r["options"]) >= 3]
    db_score = [r for r in db_rows if int(r["q_type"]) == QTYPE_SCORE]
    db_yn = [r for r in db_rows if int(r["q_type"]) == QTYPE_YESNO and is_standard_yesno_options(r["options"])[0]]

    # Sort choice & score to prioritize longer real documents (top 60% longest + random remainder)
    def _long_priority_sample(pool: List[Dict[str, Any]], cap: int) -> List[Dict[str, Any]]:
        sorted_p = sorted(pool, key=lambda x: -len(str(x.get("state") or "")))
        n_long = min(int(cap * 0.65), len(sorted_p))
        top_part = sorted_p[: min(int(cap * 1.4), len(sorted_p))]
        rest_part = sorted_p[len(top_part) :]
        rng.shuffle(top_part)
        rng.shuffle(rest_part)
        picked = top_part[:n_long] + rest_part[: max(0, cap - n_long)]
        if len(picked) < cap:
            picked.extend(top_part[n_long : n_long + (cap - len(picked))])
        return picked[:cap]

    n_db_choice_smoothed = 0
    for r in _long_priority_sample(db_choice, 12000):
        nr = _norm4(r, grounding_mode=GM_ANSWERABLE, has_decline=True)
        k = len(nr["options"]); sp = nr["soft_probs"]
        if k >= 3 and len(sp) == k and max(sp) > 0.92:
            nr["soft_probs"] = [0.90 * x + 0.10 / k for x in sp]
            n_db_choice_smoothed += 1
        if 6 <= k <= 9:
            nr["sample_weight"] = 1.25
        out.append(nr)
    extra_stats["db_choice_peak_smoothed_count"] = n_db_choice_smoothed

    n_db_score_smoothed = 0
    for r in _long_priority_sample(db_score, 10000):
        nr = _norm4(r, grounding_mode=GM_ANSWERABLE, has_decline=True)
        k = len(nr["options"]); sp = nr["soft_probs"]
        if k >= 3 and 0 <= nr["target"] < k and (not sp or len(sp) != k or max(sp) > 0.85):
            ordinal = ordinal_smooth_probs(nr["target"], k, sigma=0.55)
            if sp and len(sp) == k:
                nr["soft_probs"] = [0.65 * a + 0.35 * b for a, b in zip(sp, ordinal)]
            else:
                nr["soft_probs"] = ordinal
            n_db_score_smoothed += 1
        nr["sample_weight"] = 1.15
        out.append(nr)
    extra_stats["db_score_peak_smoothed_count"] = n_db_score_smoothed

    rng.shuffle(db_yn)
    for r in db_yn[:6000]:
        out.append(_norm4(_assign_diverse_negation(r, rng), grounding_mode=GM_ANSWERABLE, has_decline=True))

    # 4. Negation & Paraphrase Replay (protects unseen-neg <= 5% and internal Val DS >= 80.46!)
    for src, cap in (("squad_v2_abst", 3500), ("boolq", 2500)):
        pool = list(by_src.get(src, []))
        rng.shuffle(pool)
        for r in pool[:cap]:
            out.append(_norm4(_assign_diverse_negation(r, rng), grounding_mode=GM_ANSWERABLE, has_decline=True))

    pc_rows = list(by_src.get("synthetic_paperclip", []))
    rng.shuffle(pc_rows)
    for r in pc_rows[:2000]:
        r2 = _assign_diverse_negation(r, rng) if is_standard_yesno_options(r["options"])[0] else r
        out.append(_norm4(r2, grounding_mode=GM_ANSWERABLE, has_decline=True))

    mnli_rows = list(by_src.get("mnli", []))
    rng.shuffle(mnli_rows)
    for r in mnli_rows[:1500]:
        out.append(_norm4(r, grounding_mode=GM_ANSWERABLE, has_decline=True))

    # 5. STRICTLY SAME-SOURCE Mismatch (85%) + Empty-State (15%) Grounding (~16,000 rows, ZERO when2call!)
    mismatch_pool = {
        "decisionbank": db_rows,
        "race_high": race_rows,
        "helpsteer2": hs2_rows,
        "synthetic_paperclip": pc_rows,
        "boolq": by_src.get("boolq", []),
        "mnli": mnli_rows,
    }
    mismatch_quotas = {
        "decisionbank": 7000,
        "race_high": 3000,
        "helpsteer2": 2000,
        "synthetic_paperclip": 1500,
        "boolq": 1500,
        "mnli": 1000,
    }
    ungr_rows, n_samesrc, n_empty = build_same_source_ungrounded_rows(
        mismatch_pool, mismatch_quotas, rng, id_prefix="s4_ungr", empty_frac=0.15
    )
    out.extend(ungr_rows)
    extra_stats["ungrounded_same_source_count"] = n_samesrc
    extra_stats["ungrounded_empty_count"] = n_empty

    rng.shuffle(out)
    return out, extra_stats


def _assert_band(name: str, val: int, lo: int, hi: int):
    if not (lo <= val <= hi):
        raise AssertionError(f"Manifest band FAILED for {name}: got {val:,}, expected [{lo:,}, {hi:,}]")


def save_stage4_corpus(
    ds_dict: DatasetDict,
    out_dir: Path,
    extra_stats: Dict[str, Any],
    strict_bands: bool = True,
):
    out_dir.mkdir(parents=True, exist_ok=True)
    ds_dict.save_to_disk(str(out_dir / "hf_dataset"))
    pq_dir = out_dir / "parquet"
    pq_dir.mkdir(parents=True, exist_ok=True)

    manifest: Dict[str, Any] = {"extra": extra_stats}
    for split_name, ds in ds_dict.items():
        ds.to_parquet(str(pq_dir / f"{split_name}.parquet"))
        by_src: Dict[str, int] = defaultdict(int)
        by_gm: Dict[str, int] = defaultdict(int)
        by_qt: Dict[str, int] = defaultdict(int)
        n_neg = 0
        for s, gm, qt, ng in zip(ds["source"], ds["grounding_mode"], ds["q_type"], ds["is_negation_pair"]):
            by_src[s] += 1
            by_gm[str(gm)] += 1
            by_qt[str(qt)] += 1
            if ng:
                n_neg += 1
        manifest[split_name] = {
            "n_rows": len(ds),
            "with_negation_pair": n_neg,
            "by_grounding_mode": dict(sorted(by_gm.items())),
            "by_qtype": dict(sorted(by_qt.items())),
            "by_source": dict(sorted(by_src.items())),
        }

    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Saved Stage 4 corpus to {out_dir}:\n{json.dumps(manifest, indent=2)}", flush=True)

    if strict_bands:
        tr = manifest["train"]
        src = tr["by_source"]
        gm = tr["by_grounding_mode"]
        _assert_band("train.n_rows", tr["n_rows"], 104000, 116000)
        _assert_band("train.helpsteer2", src.get("helpsteer2", 0), 14000, 17000)
        _assert_band("train.race_high", src.get("race_high", 0), 14000, 17000)
        _assert_band("train.decisionbank", src.get("decisionbank", 0), 26000, 30000)
        w2c_tot = src.get("when2call_pref", 0) + src.get("when2call", 0)
        _assert_band("train.when2call_total", w2c_tot, 6800, 7600)
        w2c_t = extra_stats.get("when2call_by_target", {})
        _assert_band("train.when2call.tool_call(0)", int(w2c_t.get("0", 0)), 2600, 2950)
        _assert_band("train.when2call.request_for_info(2)", int(w2c_t.get("2", 0)), 1800, 2100)
        _assert_band("train.when2call.cannot_answer(3)", int(w2c_t.get("3", 0)), 1800, 2100)
        _assert_band("train.squad_v2_ans_mcq", src.get("squad_v2_ans_mcq", 0), 10000, 12000)
        _assert_band("train.squad_v2_unans_mcq", src.get("squad_v2_unans_mcq", 0), 4500, 5500)
        _assert_band("train.synthetic_paperclip", src.get("synthetic_paperclip", 0), 1500, 3000)
        _assert_band("train.squad_v2_abst", src.get("squad_v2_abst", 0), 3000, 4000)
        _assert_band("train.boolq", src.get("boolq", 0), 2000, 3000)
        _assert_band("train.mnli", src.get("mnli", 0), 1000, 2000)
        _assert_band("train.mmlu_closed_book", src.get("mmlu_closed_book", 0), 1200, 1800)
        _assert_band("train.grounding_mode_3", int(gm.get("3", 0)), 14500, 17500)
        _assert_band("train.same_source_mismatch", int(extra_stats.get("ungrounded_same_source_count", 0)), 12000, 15500)
        assert not any("when2call" in k for k in src if k.startswith("ungrounded_")), "when2call must NOT be in ungrounded_mismatch!"
        _assert_band("validation.n_rows", manifest["validation"]["n_rows"], 5000, 5000)
        _assert_band("calibration.n_rows", manifest["calibration"]["n_rows"], 5001, 5001)
        _assert_band("grounding_eval.n_rows", manifest["grounding_eval"]["n_rows"], 480, 520)
        _assert_band("unseen_neg_eval.n_rows", manifest["unseen_neg_eval"]["n_rows"], 350, 550)

        # Strict group_id leakage check against val/cal
        held = {g for g in ds_dict["validation"]["group_id"] if g} | {g for g in ds_dict["calibration"]["group_id"] if g}
        tr_ans_gids = {
            g for g, m in zip(ds_dict["train"]["group_id"], ds_dict["train"]["grounding_mode"])
            if g and int(m) == GM_ANSWERABLE
        }
        overlap = tr_ans_gids & held
        assert not overlap, f"Leakage detected: {len(overlap)} group_ids overlap val/cal!"
        print("ALL STAGE 4 MANIFEST BANDS & LEAKAGE CHECKS PASSED!", flush=True)


def main():
    ap = argparse.ArgumentParser(description="Build Stage 4 Corpus (Long-Doc Score/Choice + When2Call tool_call + Same-Source Mismatch)")
    ap.add_argument("--base_corpus", type=str, required=True)
    ap.add_argument("--output_dir", type=str, default="./stage4_corpus")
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
    val_rows = [_norm4(dict(r), grounding_mode=GM_ANSWERABLE, has_decline=False) for r in base_ds["validation"]]
    cal_rows = (
        [_norm4(dict(r), grounding_mode=GM_ANSWERABLE, has_decline=False) for r in base_ds["calibration"]]
        if "calibration" in base_ds
        else []
    )
    heldout_group_ids: Set[str] = {
        str(r.get("group_id") or group_key_for(r["state"]))
        for r in (val_rows + cal_rows)
    }

    prep23 = _load_helper("prep23_unseen", "scripts/02b_prepare_stage23_data.py")
    unseen_neg_rows = [
        _norm4(r, grounding_mode=GM_ANSWERABLE, has_decline=False)
        for r in prep23.build_unseen_neg_eval(val_rows, seed=args.seed + 2026)
    ]
    grounding_eval_rows = build_stage4_grounding_eval(val_rows, seed=args.seed + 4040)
    heldout_user_turn_hashes = {
        _when2call_user_turn_hash(r["state"])
        for r in (val_rows + cal_rows) if str(r.get("source", "")) == "when2call"
    } - {""}
    print(f"Heldout when2call user-turn hashes: {len(heldout_user_turn_hashes)}", flush=True)
    s4_train, extra_stats = build_stage4_train(
        train_rows, heldout_group_ids, heldout_user_turn_hashes, seed=args.seed,
        skip_external_downloads=args.skip_external_downloads,
    )

    ds_dict = DatasetDict({
        "train": Dataset.from_list(s4_train),
        "validation": Dataset.from_list(val_rows),
        "calibration": Dataset.from_list(cal_rows) if cal_rows else Dataset.from_list(val_rows[:1]),
        "unseen_neg_eval": Dataset.from_list(unseen_neg_rows),
        "grounding_eval": Dataset.from_list(grounding_eval_rows),
    })
    save_stage4_corpus(
        ds_dict, Path(args.output_dir), extra_stats,
        strict_bands=(not args.skip_external_downloads),
    )


if __name__ == "__main__":
    main()

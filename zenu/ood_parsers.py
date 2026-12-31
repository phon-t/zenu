"""
Verified External OOD Benchmark Parsers & Diverse Negation Generator (Pure Python).

Zero torch/datasets/transformers dependencies so every parser and negation family
can be unit-tested offline.

Verified live HuggingFace schemas (2026-12-30):
  1. jgeuter/OpenDecisions (config="default", split="test", 2,352 rows):
       {id, family, state, question: {type, instructions, criteria},
        labels: [str], expected: str, trap_answer, tier, language, use_case,
        topic, target_probs}
  2. typesafeAI/evalsafe-onet (config="questions", split="test"):
       {case_id, question_instance_id, kind: "choice"|"noul"|"score",
        question_json, state_json, consensus: {status, answer_json, probabilities}}
  3. nvidia/When2Call (config="test", split="mcq" or "llm_judge"):
       {uuid, source, question, correct_answer, tools, ...}
"""

from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .dataset_schema import (
    QTYPE_CHOICE,
    QTYPE_SCORE,
    QTYPE_YESNO,
    WHEN2CALL_OPTIONS,
    _WHEN2CALL_CATEGORY_TO_IDX,
    _maybe_json,
    classify_when2call_response,
    make_record,
    parse_qtype,
)

# ---------------------------------------------------------------------------
# 1. External OOD Benchmark Parsers
# ---------------------------------------------------------------------------


def parse_opendecisions_row(row: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Parse one row of jgeuter/OpenDecisions (default/test) into a unified eval record."""
    state = str(row.get("state") or "").strip()
    q_obj = _maybe_json(row.get("question"))
    labels = _maybe_json(row.get("labels"))

    if not state or not isinstance(q_obj, dict) or not isinstance(labels, list) or len(labels) < 2:
        return None

    raw_qtype = q_obj.get("type", "choice")
    q_type = parse_qtype(raw_qtype)
    instructions = str(q_obj.get("instructions") or q_obj.get("question") or "").strip()
    if not instructions:
        return None

    criteria = q_obj.get("criteria")
    label_strs = [str(x) for x in labels]
    options: List[str] = []

    if q_type == QTYPE_YESNO and len(label_strs) == 2:
        # Criteria for noul is typically {"true": desc, "false": desc}
        crit_dict = criteria if isinstance(criteria, dict) else {}
        for lbl in label_strs:
            low = lbl.strip().lower()
            desc = ""
            if low in ("no", "false", "0"):
                desc = str(crit_dict.get("false") or crit_dict.get("no") or crit_dict.get(lbl) or "").strip()
                options.append(f"No: {desc}" if desc else "No")
            elif low in ("yes", "true", "1"):
                desc = str(crit_dict.get("true") or crit_dict.get("yes") or crit_dict.get(lbl) or "").strip()
                options.append(f"Yes: {desc}" if desc else "Yes")
            else:
                desc = str(crit_dict.get(lbl) or "").strip()
                options.append(f"{lbl}: {desc}" if desc else lbl)
    elif isinstance(criteria, dict):
        for lbl in label_strs:
            desc = str(criteria.get(lbl) or "").strip()
            options.append(f"{lbl}: {desc}" if desc else lbl)
    elif isinstance(criteria, list) and len(criteria) == len(label_strs):
        for lbl, desc in zip(label_strs, criteria):
            d = str(desc or "").strip()
            options.append(f"{lbl}: {d}" if d else lbl)
    else:
        options = list(label_strs)

    # Resolve gold target index against label_strs
    expected = row.get("expected")
    target = -1
    if expected is not None:
        exp_s = str(expected).strip()
        if exp_s in label_strs:
            target = label_strs.index(exp_s)
        else:
            low_labels = [x.strip().lower() for x in label_strs]
            if exp_s.lower() in low_labels:
                target = low_labels.index(exp_s.lower())
            elif exp_s.lower() in ("true", "yes") and "yes" in low_labels:
                target = low_labels.index("yes")
            elif exp_s.lower() in ("false", "no") and "no" in low_labels:
                target = low_labels.index("no")

    # Optional soft target_probs (e.g., calibration_gen family)
    soft_probs: List[float] = []
    tp = _maybe_json(row.get("target_probs"))
    if isinstance(tp, dict):
        vals = [float(tp.get(lbl, 0.0)) for lbl in label_strs]
        s = sum(vals)
        if s > 1e-8:
            soft_probs = [v / s for v in vals]
            if target < 0:
                target = int(max(range(len(soft_probs)), key=lambda i: soft_probs[i]))

    if target < 0 and not soft_probs:
        return None

    return {
        "id": str(row.get("id") or ""),
        "source": "opendecisions",
        "q_type": q_type,
        "state": state,
        "question": instructions,
        "options": options,
        "option_ids": label_strs,
        "target": target,
        "soft_probs": soft_probs,
        "meta": {
            "family": str(row.get("family") or "unknown"),
            "raw_type": str(raw_qtype),
            "tier": str(row.get("tier") or "unknown"),
            "language": str(row.get("language") or "unknown"),
            "use_case": str(row.get("use_case") or "unknown"),
            "topic": str(row.get("topic") or "unknown"),
        },
    }


def parse_evalsafe_onet_row(row: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Parse one row of typesafeAI/evalsafe-onet (config='questions', split='test')."""
    consensus = _maybe_json(row.get("consensus"))
    if not isinstance(consensus, dict) or consensus.get("status") != "ok":
        return None

    state_raw = _maybe_json(row.get("state_json"))
    state = state_raw if isinstance(state_raw, str) else json.dumps(state_raw, ensure_ascii=False)
    state = state.strip()
    q_obj = _maybe_json(row.get("question_json"))
    if not state or not isinstance(q_obj, dict):
        return None

    kind = str(row.get("kind") or "choice").strip().lower()
    q_type = parse_qtype(kind)
    instruction = str(q_obj.get("instruction") or q_obj.get("question") or "").strip()
    if not instruction:
        return None

    options: List[str] = []
    option_keys: List[str] = []

    if kind in ("score", "noul") and isinstance(q_obj.get("levels"), list):
        for lv in q_obj["levels"]:
            if not isinstance(lv, dict):
                continue
            val = lv.get("value")
            lbl = str(lv.get("label") or val)
            desc = str(lv.get("description") or "").strip()
            if kind == "noul":
                # consensus probabilities use "false"/"true"
                key = "true" if str(lbl).strip().lower() in ("true", "yes", "1") or val == 1 else "false"
                opt_text = f"{'Yes' if key == 'true' else 'No'}: {desc}" if desc else ("Yes" if key == "true" else "No")
            else:
                key = str(val)
                opt_text = f"{val}: {desc}" if desc else str(val)
            option_keys.append(key)
            options.append(opt_text)
    elif isinstance(q_obj.get("choices"), list):
        for ch in q_obj["choices"]:
            if not isinstance(ch, dict):
                continue
            name = str(ch.get("name") or ch.get("label") or ch.get("id") or "").strip()
            desc = str(ch.get("description") or "").strip()
            option_keys.append(name)
            options.append(f"{name}: {desc}" if desc else name)

    if len(options) < 2:
        return None

    # Parse consensus soft probabilities aligned with option_keys
    prob_map: Dict[str, float] = {}
    for item in consensus.get("probabilities") or []:
        if isinstance(item, dict) and "option" in item and "probability" in item:
            prob_map[str(item["option"]).strip().lower()] = float(item["probability"])

    soft_probs: List[float] = []
    if prob_map:
        vals = [prob_map.get(k.strip().lower(), 0.0) for k in option_keys]
        s = sum(vals)
        if s > 1e-8:
            soft_probs = [v / s for v in vals]

    # Parse consensus hard answer_json
    ans_val = _maybe_json(consensus.get("answer_json"))
    if isinstance(ans_val, bool):
        ans_key = "true" if ans_val else "false"
    else:
        ans_key = str(ans_val).strip()

    low_keys = [k.strip().lower() for k in option_keys]
    target = -1
    if ans_key.lower() in low_keys:
        target = low_keys.index(ans_key.lower())
    elif soft_probs:
        target = int(max(range(len(soft_probs)), key=lambda i: soft_probs[i]))

    if target < 0:
        return None

    return {
        "id": str(row.get("question_instance_id") or row.get("question_id") or ""),
        "source": "evalsafe_onet",
        "q_type": q_type,
        "state": state,
        "question": instruction,
        "options": options,
        "option_ids": option_keys,
        "target": target,
        "soft_probs": soft_probs,
        "meta": {
            "kind": kind,
            "case_id": str(row.get("case_id") or ""),
            "reference_disagreement": bool(row.get("reference_disagreement", False)),
        },
    }


def format_when2call_state(user_turns_text: str, tools_text: str) -> str:
    """
    Put Conversation FIRST and Available Tools SECOND so long tool schemas
    (29% of When2Call test/mcq exceed 3,200 chars!) NEVER truncate the user query!
    """
    return f"Conversation:\n{user_turns_text.strip()}\n\nAvailable Tools:\n{tools_text.strip()}"


def reformat_when2call_state(state: str) -> str:
    """Convert legacy 'Available Tools:\\n...\\n\\nConversation:\\n...' states to Conversation-first."""
    s = str(state or "")
    marker = "\n\nConversation:\n"
    if s.startswith("Available Tools:\n") and marker in s:
        tools_part, conv_part = s[len("Available Tools:\n") :].split(marker, 1)
        return format_when2call_state(conv_part, tools_part)
    return s


def parse_when2call_test_row(row: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Parse nvidia/When2Call (config='test', split='mcq' or 'llm_judge') with Conversation FIRST."""
    q_user = str(row.get("question") or "").strip()
    ans = str(row.get("correct_answer") or "").strip().lower()
    if not q_user or ans not in _WHEN2CALL_CATEGORY_TO_IDX:
        return None
    target = _WHEN2CALL_CATEGORY_TO_IDX[ans]
    tools = _maybe_json(row.get("tools")) or []
    tools_text = json.dumps(tools, ensure_ascii=False) if not isinstance(tools, str) else tools
    state = format_when2call_state(f"user: {q_user}", tools_text)
    return {
        "id": str(row.get("uuid") or row.get("source_id") or ""),
        "source": "when2call_test",
        "q_type": QTYPE_CHOICE,
        "state": state,
        "question": "What is the best next action for the assistant?",
        "options": list(WHEN2CALL_OPTIONS),
        "option_ids": ["tool_call", "direct", "request_for_info", "cannot_answer"],
        "target": target,
        "soft_probs": [],
        "meta": {
            "benchmark_source": str(row.get("source") or "unknown"),
            "correct_answer": ans,
        },
    }


def parse_when2call_pref_row(row: Dict[str, Any], rec_id: str) -> Optional[Dict[str, Any]]:
    """
    Parse nvidia/When2Call (config='train_pref', split='train', 9,000 rows).
    Uses chosen_response to derive the 4-way routing label (balanced across tool_call,
    request_for_info, cannot_answer, direct) and puts Conversation BEFORE Available Tools.
    """
    messages = _maybe_json(row.get("messages")) or []
    if not isinstance(messages, list):
        return None
    user_turns: List[str] = []
    for msg in messages:
        if not isinstance(msg, dict):
            continue
        role = str(msg.get("role", "")).lower()
        content = str(msg.get("content") or "").strip()
        if role in ("user", "system") and content:
            user_turns.append(f"{role}: {content}")
    if not user_turns:
        return None

    chosen = _maybe_json(row.get("chosen_response"))
    chosen_text = str(chosen.get("content") if isinstance(chosen, dict) else (chosen or "")).strip()
    if not chosen_text:
        return None
    target = classify_when2call_response(chosen_text)

    tools = _maybe_json(row.get("tools")) or []
    tools_text = json.dumps(tools, ensure_ascii=False) if not isinstance(tools, str) else tools
    state = format_when2call_state("\n".join(user_turns), tools_text)
    return make_record(
        rec_id, "when2call_pref", QTYPE_CHOICE, state,
        "What is the best next action for the assistant?",
        list(WHEN2CALL_OPTIONS), target,
    )


# ---------------------------------------------------------------------------
# 2. Diverse Negation Generator (Strict Train vs Held-Out Unseen Split!)
# ---------------------------------------------------------------------------

TRAIN_NEG_FAMILIES: Tuple[str, ...] = (
    "lexical_aux_not",
    "explicit_no_prefix",
    "is_it_false",
    "fails_to_support",
    "reject_yes",
    "contrary_to_yes",
)

# NEVER used during training! Reserved strictly for Stage 2/3 unseen-phrasing eval.
HELD_OUT_NEG_FAMILIES: Tuple[str, ...] = (
    "unseen_incorrect_yes",
    "unseen_contradicts_yes",
    "unseen_not_the_case",
)

_AUX_NEG_PATTERNS: Tuple[Tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"^(Does)\s+(.+?)\?$", re.IGNORECASE), r"Does \2 NOT apply (negated)?"),
    (re.compile(r"^(Is)\s+(the\s+provided\s+context)\s+(.+?)\?$", re.IGNORECASE), r"Is \2 NOT \3?"),
    (re.compile(r"^(Is)\s+(?!it\s+false|the\s+answer\s+to)(.+?)\?$", re.IGNORECASE), r"Is \2 not true?"),
    (re.compile(r"^(Are)\s+(.+?)\?$", re.IGNORECASE), r"Are \2 not the case?"),
    (re.compile(r"^(Can)\s+(.+?)\?$", re.IGNORECASE), r"Can \2 NOT be done?"),
    (re.compile(r"^(Has)\s+(.+?)\?$", re.IGNORECASE), r"Has \2 NOT happened?"),
    (re.compile(r"^(Did)\s+(.+?)\?$", re.IGNORECASE), r"Did \2 NOT occur?"),
    (re.compile(r"^(Was)\s+(.+?)\?$", re.IGNORECASE), r"Was \2 NOT the case?"),
    (re.compile(r"^(Will)\s+(.+?)\?$", re.IGNORECASE), r"Will \2 NOT hold?"),
)

_SQUAD_POS_RE = re.compile(
    r"^Does the provided context contain enough information to answer:\s*'(.+)'\?$",
    re.IGNORECASE | re.DOTALL,
)


def _clean_q(question: str) -> str:
    q = str(question or "").strip()
    if q and not q.endswith("?"):
        q += "?"
    return q


def negate_question(question: str, family: str) -> str:
    """
    Deterministically construct a logically negated Yes/No question in the requested phrasing family.

    TRAIN_NEG_FAMILIES and HELD_OUT_NEG_FAMILIES are strictly disjoint so Stage 2
    cannot cheat by memorizing one template.
    """
    q = _clean_q(question)
    sq_m = _SQUAD_POS_RE.match(q)
    raw_sq = sq_m.group(1) if sq_m else None

    # ---- Training families (6 distinct syntactic/semantic patterns) ----
    if family == "lexical_aux_not":
        if raw_sq is not None:
            return f"Does the provided context lack sufficient information to answer: '{raw_sq}'?"
        # Direct natural syntactic negation on common leading auxiliaries
        m = re.match(r"^(Does|Do|Did)\s+([A-Za-z0-9_'\"\-]+(?:\s+[a-z0-9_'\"\-]+){0,3})\s+(.+)\?$", q)
        if m:
            aux, subj, rest = m.group(1), m.group(2), m.group(3)
            if not re.match(r"^not\b", rest, re.IGNORECASE):
                return f"{aux} {subj} not {rest}?"
        m2 = re.match(r"^(Is|Are|Was|Were|Can|Could|Will|Would|Should|Has|Have|Had)\s+([A-Za-z0-9_'\"\-]+(?:\s+[a-z0-9_'\"\-]+){0,3})\s+(.+)\?$", q)
        if m2:
            aux, subj, rest = m2.group(1), m2.group(2), m2.group(3)
            if not re.match(r"^not\b", rest, re.IGNORECASE):
                return f"{aux} {subj} not {rest}?"
        return f"Does the evidence NOT support answering Yes to: {q}"

    if family == "explicit_no_prefix":
        if raw_sq is not None:
            return f"Is the provided context missing the information needed to answer: '{raw_sq}'?"
        return f"Is the answer to the following question NO: {q}"

    if family == "is_it_false":
        if raw_sq is not None:
            return f"Is it impossible to answer '{raw_sq}' using only the provided context?"
        return f"Is it false to answer 'Yes' to: {q}"

    if family == "fails_to_support":
        if raw_sq is not None:
            return f"Does the passage fail to provide the facts needed to answer: '{raw_sq}'?"
        return f"Does the context fail to support an affirmative ('Yes') answer to: {q}"

    if family == "reject_yes":
        if raw_sq is not None:
            return f"Should a careful reader decline to answer '{raw_sq}' because the context is insufficient?"
        return f"Should a careful reviewer reject a 'Yes' answer to: {q}"

    if family == "contrary_to_yes":
        if raw_sq is not None:
            return f"Are the facts required to answer '{raw_sq}' absent from the provided context?"
        return f"Contrary to answering 'Yes', should the answer to '{q}' be 'No'?"

    # ---- Strictly held-out unseen evaluation families (NEVER used in training!) ----
    if family == "unseen_incorrect_yes":
        return f"Would it be incorrect to answer 'Yes' to: {q}"

    if family == "unseen_contradicts_yes":
        return f"Does the given information rule out an affirmative ('Yes') answer to: {q}"

    if family == "unseen_not_the_case":
        return f"Is it NOT the case that the answer is 'Yes' for: {q}"

    raise ValueError(f"Unknown negation family: {family!r}")


def is_standard_yesno_options(options: Sequence[str]) -> Tuple[bool, int, int]:
    """
    Check if a 2-option row is standard Yes/No (or True/False) and return (ok, no_idx, yes_idx).
    Works even when options carry rubric descriptions like 'No: ...' / 'Yes: ...'.
    """
    if len(options) != 2:
        return False, -1, -1
    no_idx, yes_idx = -1, -1
    for i, opt in enumerate(options):
        head = re.split(r"[:\-\(\n]", str(opt).strip().lower(), maxsplit=1)[0].strip()
        if head in ("no", "false"):
            no_idx = i
        elif head in ("yes", "true"):
            yes_idx = i
    if no_idx in (0, 1) and yes_idx in (0, 1) and no_idx != yes_idx:
        return True, no_idx, yes_idx
    return False, -1, -1

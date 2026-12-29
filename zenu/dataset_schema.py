"""
Pure (no torch / datasets / transformers) dataset-schema helpers.

Extracted from scripts/01_build_dataset.py so the ingest parsers, group-wise
splitting and dedupe logic can be regression-tested offline with sample rows
(tests/test_regressions.py) without network access or heavy dependencies.

Verified upstream schemas (audit 2026-12-29):
  - jgeuter/DecisionBank, config "DecisionBank-260k":
      {state, question, options: [{id, description}], qtype, label,
       target_distribution}
  - nvidia/When2Call, config "train_sft" (default config is TEST):
      {tools: [...], messages: [{role, content}, ...]}  -- no label column;
      the 4-way routing label is derived from the assistant reply, which is
      therefore EXCLUDED from the state (it would leak the answer).
  - typesafeAI/evalsafe-onet: test split only. It is a benchmark and must
    never be ingested for training (leakage); there is deliberately no
    parser for it here.
"""

from __future__ import annotations

import hashlib
import json
import random
import re
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

# q_type codes used across the kit: 0 = choice, 1 = yes/no, 2 = score.
QTYPE_CHOICE, QTYPE_YESNO, QTYPE_SCORE = 0, 1, 2

WHEN2CALL_OPTIONS = [
    "Call a tool",
    "Answer directly",
    "Ask for more information",
    "Cannot answer with available tools",
]
_WHEN2CALL_CATEGORY_TO_IDX = {
    "tool_call": 0,
    "direct": 1,
    "request_for_info": 2,
    "cannot_answer": 3,
}


def norm_hash(text: str) -> str:
    cleaned = re.sub(r"\s+", " ", str(text).strip().lower())
    return hashlib.sha1(cleaned.encode("utf-8")).hexdigest()


def group_key_for(state: str, explicit: Any = None) -> str:
    """Stable group id for split purposes: explicit id if given, else state hash.

    Rows sharing a state/document (e.g. several questions about one synthetic
    resume, or DecisionBank rows over one case) must land in the same split.
    """
    if explicit is not None and str(explicit).strip():
        return "grp:" + str(explicit).strip()
    return "state:" + norm_hash(state)


def make_record(
    rec_id: str,
    source: str,
    q_type: int,
    state: str,
    question: str,
    options: List[str],
    target: int = -1,
    soft_probs: Optional[List[float]] = None,
    has_decline: bool = False,
    sample_weight: float = 1.0,
    alt_question: str = "",
    alt_options: Optional[List[str]] = None,
    is_negation_pair: bool = False,
    group_id: str = "",
    option_ids: Optional[List[str]] = None,
) -> Dict[str, Any]:
    state = str(state)[:16000]
    return {
        "id": str(rec_id),
        "source": source,
        "q_type": int(q_type),
        "state": state,
        "question": str(question)[:1000],
        "options": [str(o)[:500] for o in options],
        "option_ids": [str(o) for o in (option_ids or [])],
        "target": int(target),
        "soft_probs": [float(x) for x in (soft_probs or [])],
        "has_decline": bool(has_decline),
        "sample_weight": float(sample_weight),
        "alt_question": str(alt_question)[:1000],
        "alt_options": [str(o)[:500] for o in (alt_options or [])],
        "is_negation_pair": bool(is_negation_pair),
        "group_id": group_id or group_key_for(state),
    }


def parse_qtype(raw: Any) -> int:
    """Map an upstream qtype value to 0/1/2. Unknown values default to choice."""
    if isinstance(raw, bool):
        return QTYPE_YESNO
    if isinstance(raw, (int, float)):
        return int(raw) if int(raw) in (0, 1, 2) else QTYPE_CHOICE
    s = str(raw or "").strip().lower()
    if any(k in s for k in ("noul", "yes", "bool", "binary", "true_false", "true/false")):
        return QTYPE_YESNO
    if any(k in s for k in ("score", "rating", "ordinal", "likert", "scale")):
        return QTYPE_SCORE
    return QTYPE_CHOICE


def _maybe_json(value: Any) -> Any:
    if isinstance(value, str):
        try:
            return json.loads(value)
        except Exception:
            return value
    return value


def parse_options(raw: Any) -> Tuple[List[str], List[str]]:
    """Return (option_texts, option_ids) for list[str] or list[{id, description}]."""
    raw = _maybe_json(raw)
    texts: List[str] = []
    ids: List[str] = []
    if not isinstance(raw, list):
        return texts, ids
    for i, opt in enumerate(raw):
        if isinstance(opt, dict):
            oid = opt.get("id", opt.get("key", opt.get("name", i)))
            text = (
                opt.get("description")
                or opt.get("text")
                or opt.get("label")
                or opt.get("name")
                or str(oid)
            )
            ids.append(str(oid))
            texts.append(str(text))
        else:
            ids.append(str(i))
            texts.append(str(opt))
    return texts, ids


def parse_soft_distribution(
    raw: Any, option_texts: Sequence[str], option_ids: Sequence[str]
) -> List[float]:
    """Normalize a target_distribution to a list aligned with the options.

    Accepts a list of floats, or a dict keyed by option id / description /
    stringified index. Returns [] when absent or misaligned.
    """
    raw = _maybe_json(raw)
    k = len(option_texts)
    if isinstance(raw, dict):
        out: List[float] = []
        for i in range(k):
            val = None
            for key in (option_ids[i] if i < len(option_ids) else None,
                        option_texts[i], str(i), i):
                if key is not None and key in raw:
                    val = raw[key]
                    break
            if val is None:
                return []
            out.append(float(val))
        return out
    if isinstance(raw, (list, tuple)) and len(raw) == k:
        try:
            return [float(x) for x in raw]
        except (TypeError, ValueError):
            return []
    return []


def parse_label(raw: Any, option_texts: Sequence[str], option_ids: Sequence[str],
                soft: Sequence[float]) -> int:
    """Resolve a label (index, option id, description, bool) to an index or -1."""
    k = len(option_texts)
    if isinstance(raw, bool):
        # Boolean yes/no label: prefer an explicit Yes option, else index 1/0.
        yes_idx = next((i for i, t in enumerate(option_texts)
                        if t.strip().lower() in ("yes", "true")), None)
        if yes_idx is not None:
            return yes_idx if raw else (1 - yes_idx if k == 2 else -1)
        return int(raw) if k > int(raw) else -1
    if isinstance(raw, (int, float)) and not isinstance(raw, bool):
        idx = int(raw)
        return idx if 0 <= idx < k else -1
    if isinstance(raw, str) and raw.strip():
        s = raw.strip()
        if s in option_ids:
            return list(option_ids).index(s)
        if s in option_texts:
            return list(option_texts).index(s)
        lowered = [t.strip().lower() for t in option_texts]
        if s.lower() in lowered:
            return lowered.index(s.lower())
        if s.lower() in ("yes", "true", "no", "false") and k == 2:
            return parse_label(s.lower() in ("yes", "true"), option_texts, option_ids, soft)
        try:
            idx = int(s)
            return idx if 0 <= idx < k else -1
        except ValueError:
            pass
    if soft:
        return int(max(range(len(soft)), key=lambda i: soft[i]))
    return -1


def parse_decisionbank_row(row: Dict[str, Any], rec_id: str) -> Optional[Dict[str, Any]]:
    """DecisionBank-260k row -> unified record, or None if unusable."""
    state = str(row.get("state") or row.get("context") or row.get("input") or "")
    question = str(row.get("question") or row.get("criterion") or "")
    texts, ids = parse_options(row.get("options") or row.get("choices"))
    if not state or not question or len(texts) < 2:
        return None
    q_type = parse_qtype(row.get("qtype", row.get("question_type", row.get("type"))))
    soft = parse_soft_distribution(
        row.get("target_distribution",
                row.get("probabilities", row.get("soft_labels",
                        row.get("target_probs", row.get("probs"))))),
        texts, ids,
    )
    target = parse_label(
        row.get("label", row.get("target", row.get("answer_idx", -1))), texts, ids, soft
    )
    if target < 0 and not soft:
        return None
    explicit_group = next(
        (row[k] for k in ("group_id", "case_id", "document_id", "state_id")
         if row.get(k) not in (None, "")),
        None,
    )
    return make_record(
        rec_id, "decisionbank", q_type, state, question, texts, target, soft,
        group_id=group_key_for(state, explicit_group), option_ids=ids,
    )


_REQUEST_INFO_RE = re.compile(
    r"(could you|can you|please|would you).{0,60}"
    r"(specify|provide|clarify|share|tell me|give me|confirm|more (information|details))",
    re.IGNORECASE | re.DOTALL,
)
_CANNOT_RE = re.compile(
    r"(unable to|cannot|can'?t|do not have access|don'?t have access|"
    r"no access to|not able to|i'?m sorry|apolog)",
    re.IGNORECASE,
)


def classify_when2call_response(content: str) -> int:
    """Derive the 4-way routing label from a train_sft assistant reply.

    Order matters: an explicit tool call wins; a follow-up question asking
    for missing details is request_for_info even if phrased apologetically;
    an inability apology is cannot_answer; anything else is a direct answer.
    """
    text = str(content or "").strip()
    if "<TOOLCALL>" in text.upper():
        return 0
    if text.startswith("{") or text.startswith("["):
        try:
            parsed = json.loads(text)
            items = parsed if isinstance(parsed, list) else [parsed]
            if items and all(isinstance(it, dict) and "name" in it for it in items):
                return 0
        except Exception:
            pass
    if "?" in text and _REQUEST_INFO_RE.search(text):
        return 2
    if _CANNOT_RE.search(text):
        return 3
    if "?" in text and len(text) < 300:
        # A short assistant reply that is itself a question is a follow-up.
        return 2
    return 1


def parse_when2call_row(row: Dict[str, Any], rec_id: str) -> Optional[Dict[str, Any]]:
    """When2Call train_sft row {tools, messages} -> unified record.

    The assistant reply only determines the label; it is never put in the
    state. An explicit category/label field, if a future schema adds one,
    takes precedence over the reply heuristic.
    """
    messages = _maybe_json(row.get("messages")) or []
    if not isinstance(messages, list):
        return None
    user_turns: List[str] = []
    assistant_reply = ""
    for msg in messages:
        if not isinstance(msg, dict):
            continue
        role = str(msg.get("role", "")).lower()
        content = str(msg.get("content") or "")
        if role in ("user", "system"):
            if content.strip():
                user_turns.append(f"{role}: {content.strip()}")
        elif role == "assistant" and content.strip():
            assistant_reply = content.strip()
    if not user_turns:
        return None

    explicit = row.get("correct_answer", row.get("category", row.get("label")))
    if isinstance(explicit, str) and explicit.strip().lower() in _WHEN2CALL_CATEGORY_TO_IDX:
        target = _WHEN2CALL_CATEGORY_TO_IDX[explicit.strip().lower()]
    elif isinstance(explicit, (int, float)) and not isinstance(explicit, bool) \
            and 0 <= int(explicit) < len(WHEN2CALL_OPTIONS):
        target = int(explicit)
    elif assistant_reply:
        target = classify_when2call_response(assistant_reply)
    else:
        return None

    tools = _maybe_json(row.get("tools")) or []
    tools_text = json.dumps(tools, ensure_ascii=False) if not isinstance(tools, str) else tools
    state = (
        f"Available Tools:\n{tools_text}\n\nConversation:\n" + "\n".join(user_turns)
    )
    return make_record(
        rec_id, "when2call", QTYPE_CHOICE, state,
        "What is the best next action for the assistant?",
        list(WHEN2CALL_OPTIONS), target,
    )


def dedupe_records(
    rows: List[Dict[str, Any]],
    protected_sources: Iterable[str] = ("decisionbank", "when2call"),
    state_overlap_drop_sources: Iterable[str] = ("mnli", "squad_v2_abst", "boolq"),
) -> List[Dict[str, Any]]:
    """Drop exact duplicates, plus MNLI/SQuAD/BoolQ rows reusing a protected state.

    DecisionBank already contains NLI/SQuAD-family material, so a raw
    MNLI/SQuAD/BoolQ row over the same state is a near-duplicate family
    member even when its framing question differs. Exact duplicates are
    keyed on (state, question, options); first occurrence wins.
    """
    protected = set(protected_sources)
    drop_sources = set(state_overlap_drop_sources)
    protected_states = {
        norm_hash(r.get("state", "")) for r in rows if r.get("source") in protected
    }
    seen: Set[str] = set()
    out: List[Dict[str, Any]] = []
    for r in rows:
        state_h = norm_hash(r.get("state", ""))
        if r.get("source") in drop_sources and state_h in protected_states:
            continue
        key = state_h + "||" + norm_hash(r.get("question", "")) + "||" + \
            norm_hash("\x1f".join(r.get("options") or []))
        if key in seen:
            continue
        seen.add(key)
        out.append(r)
    return out


def group_wise_split(
    rows: List[Dict[str, Any]],
    n_val: int,
    n_cal: int,
    seed: int = 42,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Split into (train, val, cal) keeping every group in exactly one split.

    Groups are keyed by group_id (falling back to a state hash for legacy
    rows) and assigned whole, so questions about the same document/state
    cannot leak across train/val/cal. Val/cal may overshoot their targets
    by up to one group; train always keeps at least one group when possible.
    """
    groups: Dict[str, List[Dict[str, Any]]] = {}
    for r in rows:
        key = r.get("group_id") or group_key_for(r.get("state", ""))
        groups.setdefault(key, []).append(r)
    keys = list(groups)
    rng = random.Random(seed)
    rng.shuffle(keys)

    val: List[Dict[str, Any]] = []
    cal: List[Dict[str, Any]] = []
    train: List[Dict[str, Any]] = []
    # Reserve the last group for train so val/cal can never swallow everything.
    assignable = keys[:-1] if len(keys) > 1 else []
    rest = keys[len(assignable):]
    for key in assignable:
        if len(val) < n_val:
            val.extend(groups[key])
        elif len(cal) < n_cal:
            cal.extend(groups[key])
        else:
            train.extend(groups[key])
    for key in rest:
        train.extend(groups[key])
    # Deterministic within-split order independent of group assignment order.
    for split in (train, val, cal):
        rng.shuffle(split)
    return train, val, cal

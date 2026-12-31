"""
Unified Decision Dataset Format, Option-Isolated Collator, and Symmetry Pair Augmentation.

Every example in our unified Parquet dataset has the exact schema:
{
  "id": str,
  "source": str,               # e.g., "decisionbank", "when2call", "squad_v2_abst", "mnli", ...
  "q_type": int,               # 0 = choice, 1 = yes/no, 2 = score
  "state": str,                # Evidence text / JSON / document
  "question": str,             # Typed decision question
  "options": List[str],        # K candidate option texts (K >= 2)
  "target": int,               # Gold index in [0..K-1], or K for explicit decline/null, or -1 if soft-only
  "soft_probs": List[float],   # Teacher/annotator probability distribution (length K or K+1); empty if hard-only
  "has_decline": bool,         # Whether explicit Null/Decline slot should be active
  "sample_weight": float,      # JSD council audit weight (default 1.0)
  "alt_question": str,         # Optional negated/paraphrased question for Stage 2 symmetry
  "alt_options": List[str],    # Optional paraphrased options for Stage 2 symmetry
  "is_negation_pair": bool,    # True if alt_question is the logical negation of Yes/No question
  "group_id": str,             # Split group (explicit id or state hash); never straddles splits
  "option_ids": List[str],     # Upstream option ids (DecisionBank), aligned with options
}
"""

from __future__ import annotations

import random
from typing import Any, Dict, List, Optional

import torch
from torch.utils.data import Dataset

QTYPE_MAP = {"choice": 0, "yesno": 1, "yes_no": 1, "noul": 1, "boolean": 1, "score": 2}

DECLINE_VARIANTS = [
    "I don't know",
    "Unable to determine from the provided information",
    "Insufficient information to answer",
    "It would be best to consult a human expert",
    "Cannot be answered reliably",
    "Decline to answer",
]


def format_state_question(state: str, question: str, q_type: int = 0) -> str:
    type_tag = {0: "CHOICE", 1: "YES_NO", 2: "SCORE"}.get(q_type, "CHOICE")
    return f"[DECISION:{type_tag}] Question: {question.strip()}\nContext:\n{state.strip()}"


class UnifiedDecisionDataset(Dataset):
    """Wraps a list or HuggingFace Dataset of unified decision records with dynamic option shuffling."""

    def __init__(self, records: Any, shuffle_options: bool = True, seed: int = 42):
        self.records = records
        self.shuffle_options = shuffle_options
        self.rng = random.Random(seed)

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        row = dict(self.records[idx])
        opts = list(row["options"])
        K = len(opts)
        tgt = int(row.get("target", -1))
        soft = list(row.get("soft_probs") or [])
        has_dec = bool(row.get("has_decline", False))

        # Dynamically permute non-decline options during training for symmetry regularization
        if self.shuffle_options and K > 1 and int(row.get("q_type", 0)) == 0:
            perm = list(range(K))
            self.rng.shuffle(perm)
            opts = [opts[i] for i in perm]
            if 0 <= tgt < K:
                tgt = perm.index(tgt)
            if len(soft) >= K:
                tail = soft[K:]
                soft = [soft[i] for i in perm] + tail
            if row.get("alt_options") and len(row["alt_options"]) == K:
                row["alt_options"] = [row["alt_options"][i] for i in perm]

        row["options"] = opts
        row["target"] = tgt
        row["soft_probs"] = soft
        row["has_decline"] = has_dec
        return row


class DecisionCollator:
    """
    Tokenizes [state + question] separately from each option o_k so Zenu can score
    all options with mathematically exact permutation invariance.
    """

    def __init__(
        self,
        tokenizer: Any,
        max_state_len: int = 1024,
        max_opt_len: int = 64,
        max_options: int = 16,
    ):
        self.tok = tokenizer
        self.max_state_len = max_state_len
        self.max_opt_len = max_opt_len
        self.max_options = max_options
        self.pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0

    def _encode_batch_fields(
        self,
        states: List[str],
        questions: List[str],
        q_types: List[int],
        options_list: List[List[str]],
    ) -> Dict[str, torch.Tensor]:
        B = len(states)
        sq_texts = [format_state_question(s, q, qt) for s, q, qt in zip(states, questions, q_types)]
        sq_enc = self.tok(
            sq_texts,
            padding=True,
            truncation=True,
            max_length=self.max_state_len,
            return_tensors="pt",
        )

        # Truncate options list if > max_options
        clipped_opts = [opts[: self.max_options] for opts in options_list]
        K_max = max(len(o) for o in clipped_opts)
        flat_opts = []
        valid_mask = torch.zeros((B, K_max), dtype=torch.bool)
        for i, opts in enumerate(clipped_opts):
            for k in range(K_max):
                if k < len(opts):
                    flat_opts.append(opts[k] if opts[k] else "None")
                    valid_mask[i, k] = True
                else:
                    flat_opts.append("")

        opt_enc = self.tok(
            flat_opts,
            padding=True,
            truncation=True,
            max_length=self.max_opt_len,
            return_tensors="pt",
        )
        L_o = opt_enc["input_ids"].shape[1]
        opt_ids = opt_enc["input_ids"].view(B, K_max, L_o)
        opt_tok_mask = opt_enc["attention_mask"].bool().view(B, K_max, L_o)

        return {
            "state_q_ids": sq_enc["input_ids"],
            "state_q_mask": sq_enc["attention_mask"].bool(),
            "option_ids": opt_ids,
            "option_tok_mask": opt_tok_mask,
            "option_valid_mask": valid_mask,
        }

    def __call__(self, batch: List[Dict[str, Any]]) -> Dict[str, Any]:
        B = len(batch)
        states = [b["state"] for b in batch]
        questions = [b["question"] for b in batch]
        q_types = [int(b.get("q_type", 0)) for b in batch]
        options_list = [b["options"] for b in batch]

        enc = self._encode_batch_fields(states, questions, q_types, options_list)
        K_max = enc["option_valid_mask"].shape[1]
        any_decline = any(bool(b.get("has_decline", False)) for b in batch)
        K_out = K_max + (1 if any_decline else 0)

        targets = torch.full((B,), -1, dtype=torch.long)
        soft = torch.zeros((B, K_out), dtype=torch.float32)
        has_soft = torch.zeros(B, dtype=torch.bool)
        weights = torch.tensor([float(b.get("sample_weight", 1.0)) for b in batch], dtype=torch.float32)

        for i, b in enumerate(batch):
            K_i = min(len(b["options"]), self.max_options)
            tgt = int(b.get("target", -1))
            if tgt == K_i and any_decline:
                targets[i] = K_max  # Map decline target to last slot
            elif 0 <= tgt < K_i:
                targets[i] = tgt

            sp = b.get("soft_probs") or []
            if len(sp) >= K_i:
                has_soft[i] = True
                for k in range(K_i):
                    soft[i, k] = float(sp[k])
                if any_decline and len(sp) > K_i:
                    soft[i, K_max] = float(sp[K_i])
                s_sum = soft[i].sum().item()
                if s_sum > 1e-8:
                    soft[i] /= s_sum

        enc["targets"] = targets
        enc["soft_probs"] = soft
        enc["has_soft"] = has_soft
        enc["sample_weights"] = weights
        enc["include_null"] = any_decline
        enc["has_decline_row"] = torch.tensor([bool(b.get("has_decline", False)) for b in batch], dtype=torch.bool)
        enc["allow_student_abstention"] = torch.tensor(
            [bool(b.get("allow_student_abstention", False)) for b in batch], dtype=torch.bool
        )
        enc["grounding_mode"] = torch.tensor(
            [int(b.get("grounding_mode", 0)) for b in batch], dtype=torch.long
        )
        # Per-row q_types: mixed batches must keep each row's own temperature.
        # "q_type" (scalar) is kept only for backward-compatible callers.
        enc["q_types"] = torch.tensor(q_types, dtype=torch.long)
        enc["q_type"] = q_types[0] if len(set(q_types)) == 1 else 0

        # Optional Stage 2 symmetry/negation companion batch
        alt_idx = [i for i, b in enumerate(batch) if b.get("alt_question")]
        if alt_idx:
            alt_enc = self._encode_batch_fields(
                [batch[i]["state"] for i in alt_idx],
                [batch[i]["alt_question"] for i in alt_idx],
                [q_types[i] for i in alt_idx],
                [batch[i]["alt_options"] or batch[i]["options"] for i in alt_idx],
            )
            enc["alt_indices"] = torch.tensor(alt_idx, dtype=torch.long)
            enc["alt_q_types"] = torch.tensor([q_types[i] for i in alt_idx], dtype=torch.long)
            enc["alt_is_neg"] = torch.tensor([bool(batch[i].get("is_negation_pair", False)) for i in alt_idx], dtype=torch.bool)
            enc["alt_batch"] = alt_enc

        return enc

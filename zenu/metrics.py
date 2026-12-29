"""
Exact Artificial Analysis Decision Index v2.1 Evaluation Metrics.

Implements:
  - Decision Score: s = 50 * (1 + c - (p - c)^2), with exact Decline/Abstention semantics
  - AA-Paperclip Document Score: all-15-right c_doc with product confidence p_doc = prod(p_i)
  - AA-Symmetry v1.1 Score: 0 if argmax flips across forms, else 100 * (1 - (max(m_f) - min(m_f)))
  - 10-bin ECE, Brier Score, and Selective Accuracy @ confidence thresholds
"""

from __future__ import annotations

from typing import Dict, List, Sequence

import numpy as np
import torch


def aa_decision_score(
    probs: torch.Tensor,
    targets: torch.Tensor,
    has_decline: bool = False,
    valid_mask: torch.Tensor | None = None,
) -> Dict[str, float]:
    """
    Exact AA Decision Index v2.1 Decision Score:
      s = 50 * (1 + c - (p - c)^2)
    When has_decline=True, the last column (index K-1) is the decline option.
    The chosen answer is argmax over non-decline options at its own probability p
    (mass placed on decline lowers p; declining outright gives p=0 => score 50.0).
    For unknowable items, pass target = -1.
    """
    with torch.no_grad():
        p = probs.float().cpu()
        t = targets.long().cpu()
        if valid_mask is not None:
            vm = valid_mask.bool().cpu()
            p = p * vm.float()

        if has_decline:
            ans_p = p[:, :-1]
            pred_p, pred_idx = ans_p.max(dim=-1)
            abst_rate = (p.argmax(dim=-1) == (p.shape[-1] - 1)).float().mean().item() * 100.0
        else:
            pred_p, pred_idx = p.max(dim=-1)
            abst_rate = 0.0

        c = (pred_idx == t).float()
        scores = 50.0 * (1.0 + c - (pred_p - c).pow(2))
        brier = (pred_p - c).pow(2).mean().item()
        acc = c.mean().item()

        ece = 0.0
        n = len(pred_p)
        for b in range(10):
            lo, hi = b * 0.1, (b + 1) * 0.1
            m = (pred_p >= lo) & (pred_p < hi if b < 9 else pred_p <= hi)
            if m.any():
                ece += (m.sum().item() / n) * abs(c[m].mean().item() - pred_p[m].mean().item())

        return {
            "decision_score": round(scores.mean().item(), 2),
            "accuracy_pct": round(100.0 * acc, 2),
            "brier": round(brier, 4),
            "ece_pct": round(100.0 * ece, 2),
            "mean_conf_pct": round(100.0 * pred_p.mean().item(), 2),
            "abstention_pct": round(abst_rate, 2),
        }


def aa_paperclip_doc_score(
    doc_probs_list: List[torch.Tensor],
    doc_targets_list: List[torch.Tensor],
) -> Dict[str, float]:
    """
    AA-Paperclip exact scoring: each document has M questions (M=15 in AA-Paperclip).
    c_doc = 1 iff ALL M chosen answers are right; p_doc = prod_{j=1..M} p_j.
    """
    doc_scores = []
    all_pass = []
    per_q_correct = []
    for probs, tgts in zip(doc_probs_list, doc_targets_list):
        pred_p, pred_idx = probs.float().cpu().max(dim=-1)
        q_ok = (pred_idx == tgts.long().cpu()).float()
        per_q_correct.extend(q_ok.tolist())
        c_doc = 1.0 if q_ok.all().item() else 0.0
        p_doc = float(pred_p.prod().item())
        doc_scores.append(50.0 * (1.0 + c_doc - (p_doc - c_doc) ** 2))
        all_pass.append(c_doc)
    return {
        "paperclip_decision_score": round(float(np.mean(doc_scores)), 2),
        "all_pass_pct": round(100.0 * float(np.mean(all_pass)), 2),
        "per_question_acc_pct": round(100.0 * float(np.mean(per_q_correct)), 2),
    }


def aa_symmetry_score(
    canonical_form_probs: List[List[Sequence[float]]],
) -> Dict[str, float]:
    """
    Exact AA-Symmetry v1.1 Symmetry Score.
    Input: list of questions; each question is a list of F forms, where each form
    is a canonical-order probability vector of length K.
    """
    scores = []
    flips = 0
    all_pass_5pp = 0
    for forms in canonical_form_probs:
        arr = np.asarray(forms, dtype=np.float64)  # [F, K]
        K = arr.shape[1]
        picks = arr.argmax(axis=1)
        if len(set(picks.tolist())) > 1:
            flips += 1
            scores.append(0.0)
        else:
            p_f = arr.max(axis=1)
            m_f = (p_f - 1.0 / K) / max(1.0 - 1.0 / K, 1e-8)
            scores.append(100.0 * max(0.0, 1.0 - float(m_f.max() - m_f.min())))
            if float(np.max(arr.max(axis=0) - arr.min(axis=0))) <= 0.05:
                all_pass_5pp += 1
    n = max(len(canonical_form_probs), 1)
    return {
        "symmetry_score": round(float(np.mean(scores)), 2),
        "flip_rate_pct": round(100.0 * flips / n, 2),
        "all_pass_5pp_pct": round(100.0 * all_pass_5pp / n, 2),
    }


def selective_accuracy_curve(
    probs: torch.Tensor,
    targets: torch.Tensor,
    thresholds: Sequence[float] = (0.0, 0.5, 0.7, 0.8, 0.9, 0.95),
) -> List[Dict[str, float]]:
    """GLiDE Table 6 style selective prediction curve (coverage vs accuracy)."""
    p = probs.float().cpu()
    t = targets.long().cpu()
    pred_p, pred_idx = p.max(dim=-1)
    ok = (pred_idx == t).float()
    rows = []
    for thr in thresholds:
        m = pred_p >= thr
        cov = m.float().mean().item() * 100.0
        acc = ok[m].mean().item() * 100.0 if m.any() else 0.0
        rows.append({"threshold": thr, "coverage_pct": round(cov, 1), "accuracy_pct": round(acc, 2)})
    return rows

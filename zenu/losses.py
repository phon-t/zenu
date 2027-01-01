"""
Decision-Native Multi-Objective Losses & Teacher Distillation Utilities (FP32-safe for T4).

Implements:
  - DistiLLM Skew-KL (alpha=0.10): avoids mode-averaging blur on 50M-100M students.
  - Proper Multi-Class Brier Score: directly optimizes Artificial Analysis Decision Score.
  - Symmetry JSD Loss: aligns paraphrased / options-in-state equivalent forms.
  - Negation Complementarity Loss: P(yes|q) + P(yes|~q) = 1.
  - GLiDE Selective Thinking Pooling + Log-Linear Teacher Pooling + AMMiE-2B JSD Auditing.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F


def selective_thinking_target(
    q_direct: torch.Tensor,
    q_think: torch.Tensor,
    eta: float = 0.80,
) -> torch.Tensor:
    """GLiDE Eq. (10): blend post-thinking probs only when direct teacher confidence < eta."""
    q_direct = q_direct.float()
    q_think = q_think.float()
    conf = q_direct.max(dim=-1, keepdim=True).values
    use_think = (conf < eta).float()
    q = use_think * 0.5 * (q_think + q_direct) + (1.0 - use_think) * q_direct
    return q / q.sum(dim=-1, keepdim=True).clamp(min=1e-8)


def log_linear_teacher_pool(
    teacher_probs: List[torch.Tensor],
    lambdas: Optional[List[float]] = None,
    gold_targets: Optional[torch.Tensor] = None,
    gold_anchor_blend: float = 0.25,
) -> torch.Tensor:
    """GLiDE Eq. (12-13): task-weighted log-linear pooling with gold-consistency anchoring."""
    if lambdas is None:
        lambdas = [1.0 / len(teacher_probs)] * len(teacher_probs)
    eps = 1e-7
    log_pool = torch.zeros_like(teacher_probs[0], dtype=torch.float32)
    for p_t, w_t in zip(teacher_probs, lambdas):
        log_pool = log_pool + float(w_t) * p_t.float().clamp(min=eps).log()
    q = F.softmax(log_pool, dim=-1)

    if gold_targets is not None:
        valid = gold_targets >= 0
        if valid.any():
            disagree = ((q.argmax(dim=-1) != gold_targets) & valid).unsqueeze(-1).float()
            safe_t = gold_targets.clamp(min=0)
            one_hot = F.one_hot(safe_t, num_classes=q.shape[-1]).float()
            anchored = (1.0 - gold_anchor_blend) * one_hot + gold_anchor_blend * q
            q = disagree * anchored + (1.0 - disagree) * q
    return q


def jsd_council_audit_weights(
    teacher_probs: List[torch.Tensor],
    gamma: float = 2.0,
    quarantine_jsd: float = 0.25,
) -> torch.Tensor:
    """AMMiE-2B council audit: weight rows by exp(-gamma * JSD) and quarantine split votes."""
    eps = 1e-7
    ps = [p.float().clamp(min=eps) for p in teacher_probs]
    m = torch.stack(ps, dim=0).mean(dim=0).clamp(min=eps)
    jsd = torch.zeros(m.shape[0], device=m.device, dtype=torch.float32)
    for p in ps:
        jsd = jsd + (p * (p.log() - m.log())).sum(dim=-1) / len(ps)
    w = torch.exp(-gamma * jsd)
    return torch.where(jsd > quarantine_jsd, torch.zeros_like(w), w)


def skew_kl_distill_loss(
    student_logits: torch.Tensor,
    teacher_probs: torch.Tensor,
    valid_mask: Optional[torch.Tensor] = None,
    skew_alpha: float = 0.10,
    sample_weights: Optional[torch.Tensor] = None,
    row_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """
    DistiLLM Skew-KL: D_KL(q || alpha * q + (1 - alpha) * p_student).
    Strictly FP32 for T4 numerical safety; masks padded option slots cleanly.
    """
    eps = 1e-7
    logits = student_logits.float()
    if valid_mask is not None:
        logits = logits.masked_fill(~valid_mask, -1e4)  # fp16-safe mask value
    p_s = F.softmax(logits, dim=-1).clamp(min=eps)
    q = teacher_probs.float().clamp(min=0.0)
    if valid_mask is not None:
        q = q * valid_mask.float()
    q = q / q.sum(dim=-1, keepdim=True).clamp(min=eps)
    q_safe = q.clamp(min=eps)

    mix = (skew_alpha * q_safe + (1.0 - skew_alpha) * p_s).clamp(min=eps)
    per_tok = q * (q_safe.log() - mix.log())
    if valid_mask is not None:
        per_tok = per_tok * valid_mask.float()
    per_sample = per_tok.sum(dim=-1)
    # Per-row mask: rows without a soft target contribute nothing (mixed
    # batches must not lose soft supervision for the rows that have it).
    if row_mask is None:
        row_mask = teacher_probs.float().sum(dim=-1) > 0
    keep = row_mask.bool()
    if not keep.any():
        return torch.zeros((), device=student_logits.device, dtype=torch.float32)
    per_sample = per_sample[keep]
    if sample_weights is not None:
        sw = sample_weights.float()[keep]
        return (per_sample * sw).sum() / sw.sum().clamp(min=1e-6)
    return per_sample.mean()


def decision_native_loss(
    logits: torch.Tensor,
    hard_targets: Optional[torch.Tensor] = None,
    soft_targets: Optional[torch.Tensor] = None,
    soft_row_mask: Optional[torch.Tensor] = None,
    valid_mask: Optional[torch.Tensor] = None,
    sample_weights: Optional[torch.Tensor] = None,
    sym_logits_pair: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    sym_valid_mask: Optional[torch.Tensor] = None,
    neg_logits_pair: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    neg_flipped_targets: Optional[torch.Tensor] = None,
    neg_flipped_soft: Optional[torch.Tensor] = None,
    ungrounded_mask: Optional[torch.Tensor] = None,
    rps_mask: Optional[torch.Tensor] = None,
    has_null_slot: bool = False,
    alpha_hard: float = 0.25,
    skew_alpha: float = 0.10,
    lambda_brier: float = 0.0,
    lambda_sym: float = 0.0,
    lambda_neg: float = 0.0,
    lambda_neg_ce: float = 0.60,
    lambda_ungrounded_unif: float = 0.0,
    lambda_rps: float = 0.0,
) -> Dict[str, torch.Tensor]:
    """
    Staged Decision-Native Loss (STRICTLY FP32 under T4 FP16 autocast):
      - Stage 1: lambda_brier=0, lambda_sym=0, lambda_neg=0 (pure Skew-KL + CE so accuracy groks!)
      - Stage 2: enable lambda_sym=0.5, lambda_neg=0.8, lambda_neg_ce=0.65, lambda_brier=0.25
      - Stage 3: enable lambda_brier=0.8 + Student-Aware Abstention soft targets + negation replay
      - Stage 3.5: dual-mode grounding — Decline=0.88 on [K+1] AND uniform 1/K on answer-only [:K]
                   via lambda_ungrounded_unif (breaks 77.6% empty-state confidence shortcut!)
      - Stage 4: adds strictly proper ordinal Ranked Probability Score (lambda_rps) on score rows
                 + same-source mismatch grounding + long-doc choice/score calibration!
    """
    logits = logits.float()
    if valid_mask is not None:
        logits = logits.masked_fill(~valid_mask, -1e4)  # fp16-safe mask value
    log_probs = F.log_softmax(logits, dim=-1)
    probs = log_probs.exp()
    B, K = logits.shape

    sw = sample_weights.float() if sample_weights is not None else torch.ones(B, device=logits.device)

    ce_loss = torch.zeros((), device=logits.device, dtype=torch.float32)
    if hard_targets is not None:
        has_hard = hard_targets >= 0
        if has_hard.any():
            per_ce = F.nll_loss(log_probs[has_hard], hard_targets[has_hard], reduction="none")
            w_h = sw[has_hard]
            ce_loss = (per_ce * w_h).sum() / w_h.sum().clamp(min=1e-6)

    # Rows that actually carry a soft target (explicit mask, else inferred).
    has_soft = None
    if soft_targets is not None:
        has_soft = (soft_row_mask.bool() if soft_row_mask is not None
                    else soft_targets.float().sum(dim=-1) > 0)
    kl_loss = torch.zeros((), device=logits.device, dtype=torch.float32)
    if soft_targets is not None and has_soft is not None and has_soft.any():
        kl_loss = skew_kl_distill_loss(
            logits, soft_targets, valid_mask=valid_mask, skew_alpha=skew_alpha,
            sample_weights=sw, row_mask=has_soft,
        )

    if soft_targets is not None and has_soft is not None and has_soft.any() and hard_targets is not None:
        distill_loss = alpha_hard * ce_loss + (1.0 - alpha_hard) * kl_loss
    elif soft_targets is not None and has_soft is not None and has_soft.any():
        distill_loss = kl_loss
    else:
        distill_loss = ce_loss

    # Target distribution (shared by Brier and ordinal RPS)
    tgt_dist = None
    if lambda_brier > 0.0 or lambda_rps > 0.0:
        if soft_targets is not None:
            tgt_dist = soft_targets.float()
            if valid_mask is not None:
                tgt_dist = tgt_dist * valid_mask.float()
            tgt_dist = tgt_dist / tgt_dist.sum(dim=-1, keepdim=True).clamp(min=1e-7)
            if hard_targets is not None and has_soft is not None and not has_soft.all():
                one_hot = F.one_hot(hard_targets.clamp(min=0), num_classes=K).float()
                tgt_dist = torch.where(has_soft.unsqueeze(-1), tgt_dist, one_hot)
        elif hard_targets is not None:
            tgt_dist = F.one_hot(hard_targets.clamp(min=0), num_classes=K).float()

    brier_loss = torch.zeros((), device=logits.device, dtype=torch.float32)
    if lambda_brier > 0.0 and tgt_dist is not None:
        per_b = (probs - tgt_dist).pow(2)
        if valid_mask is not None:
            per_b = per_b * valid_mask.float()
        per_b = per_b.sum(dim=-1)
        brier_loss = (per_b * sw).sum() / sw.sum().clamp(min=1e-6)

    # Stage 4: Strictly Proper Ordinal Ranked Probability Score (RPS) on q_type==2 score rows!
    rps_loss = torch.zeros((), device=logits.device, dtype=torch.float32)
    if lambda_rps > 0.0 and rps_mask is not None and rps_mask.any() and tgt_dist is not None:
        rm = rps_mask.bool()
        ans_logits = logits[rm, :-1] if (has_null_slot and K > 1) else logits[rm]
        ans_tgt = tgt_dist[rm, :-1] if (has_null_slot and K > 1) else tgt_dist[rm]
        if valid_mask is not None:
            ans_vm = valid_mask[rm, :-1] if (has_null_slot and K > 1) else valid_mask[rm]
            ans_logits = ans_logits.masked_fill(~ans_vm, -1e4)
            vm_f = ans_vm.float()
        else:
            vm_f = torch.ones_like(ans_logits)
        valid_k = vm_f.sum(dim=-1)
        ok_ord = (valid_k >= 3.0) & (ans_tgt.sum(dim=-1) > 1e-6)
        if ok_ord.any():
            p_ord = F.softmax(ans_logits[ok_ord], dim=-1) * vm_f[ok_ord]
            q_ord = ans_tgt[ok_ord] * vm_f[ok_ord]
            q_ord = q_ord / q_ord.sum(dim=-1, keepdim=True).clamp(min=1e-7)
            cdf_p = torch.cumsum(p_ord, dim=-1)
            cdf_q = torch.cumsum(q_ord, dim=-1)
            # Only sum over valid bins (at bin valid_k-1, cdf_p==cdf_q==1 so diff==0)
            per_rps = ((cdf_p - cdf_q).pow(2) * vm_f[ok_ord]).sum(dim=-1) / (valid_k[ok_ord] - 1.0).clamp(min=1.0)
            w_ord = sw[rm][ok_ord]
            rps_loss = (per_rps * w_ord).sum() / w_ord.sum().clamp(min=1e-6)

    sym_loss = torch.zeros((), device=logits.device, dtype=torch.float32)
    if lambda_sym > 0.0 and sym_logits_pair is not None:
        l1 = sym_logits_pair[0].float()
        l2 = sym_logits_pair[1].float()
        if sym_valid_mask is not None:
            l1 = l1.masked_fill(~sym_valid_mask, -1e4)
            l2 = l2.masked_fill(~sym_valid_mask, -1e4)
        p1 = F.softmax(l1, dim=-1).clamp(min=1e-7)
        p2 = F.softmax(l2, dim=-1).clamp(min=1e-7)
        m = 0.5 * (p1 + p2)
        per1 = p1 * (p1.log() - m.log())
        per2 = p2 * (p2.log() - m.log())
        if sym_valid_mask is not None:
            per1 = per1 * sym_valid_mask.float()
            per2 = per2 * sym_valid_mask.float()
        sym_loss = 0.5 * (per1.sum(dim=-1).mean() + per2.sum(dim=-1).mean())

    neg_loss = torch.zeros((), device=logits.device, dtype=torch.float32)
    neg_ce_loss = torch.zeros((), device=logits.device, dtype=torch.float32)
    if lambda_neg > 0.0 and neg_logits_pair is not None:
        l_pos = neg_logits_pair[0].float()
        l_neg = neg_logits_pair[1].float()
        p_yes_q = F.softmax(l_pos, dim=-1)[:, 1]
        p_yes_neg = F.softmax(l_neg, dim=-1)[:, 1]
        neg_loss = (p_yes_q + p_yes_neg - 1.0).pow(2).mean()

        if lambda_neg_ce > 0.0:
            neg_terms = []
            if neg_flipped_targets is not None:
                valid_nt = (neg_flipped_targets >= 0) & (neg_flipped_targets < 2)
                if valid_nt.any():
                    neg_terms.append(F.cross_entropy(l_neg[valid_nt], neg_flipped_targets[valid_nt]))
            if neg_flipped_soft is not None:
                valid_ns = neg_flipped_soft.float().sum(dim=-1) > 1e-6
                if valid_ns.any():
                    neg_terms.append(
                        skew_kl_distill_loss(
                            l_neg[valid_ns], neg_flipped_soft[valid_ns], skew_alpha=skew_alpha
                        )
                    )
            if neg_terms:
                neg_ce_loss = sum(neg_terms) / len(neg_terms)

    # Stage 3.5 / 4: Answer-only uniform entropy + Brier regularization on ungrounded rows.
    unif_loss = torch.zeros((), device=logits.device, dtype=torch.float32)
    if lambda_ungrounded_unif > 0.0 and ungrounded_mask is not None and ungrounded_mask.any():
        um = ungrounded_mask.bool()
        ans_logits = logits[um, :-1] if (has_null_slot and K > 1) else logits[um]
        if valid_mask is not None:
            ans_vm = valid_mask[um, :-1] if (has_null_slot and K > 1) else valid_mask[um]
            ans_logits = ans_logits.masked_fill(~ans_vm, -1e4)
            vm_f = ans_vm.float()
        else:
            vm_f = torch.ones_like(ans_logits)
        denom = vm_f.sum(dim=-1, keepdim=True).clamp(min=1.0)
        u = vm_f / denom
        log_p_ans = F.log_softmax(ans_logits, dim=-1)
        p_ans = log_p_ans.exp()
        kl_u = (u * (u.clamp(min=1e-7).log() - log_p_ans) * vm_f).sum(dim=-1)
        brier_u = ((p_ans - u).pow(2) * vm_f).sum(dim=-1)
        unif_loss = (0.5 * kl_u + 0.5 * brier_u).mean()

    total = (
        distill_loss
        + lambda_brier * brier_loss
        + lambda_rps * rps_loss
        + lambda_sym * sym_loss
        + lambda_neg * neg_loss
        + lambda_neg_ce * neg_ce_loss
        + lambda_ungrounded_unif * unif_loss
    )
    return {
        "loss": total,
        "ce": ce_loss.detach(),
        "kl": kl_loss.detach(),
        "brier": brier_loss.detach(),
        "rps": rps_loss.detach(),
        "sym": sym_loss.detach(),
        "neg": neg_loss.detach(),
        "neg_ce": neg_ce_loss.detach(),
        "unif": unif_loss.detach(),
    }

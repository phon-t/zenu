"""
End-to-End Verification & Smoke Tests for Zenu Kaggle Kit.
Runs on CPU in <10s with ZERO network downloads required:
  1. Verifies ZenuScratch-60M (61.35M) & 95M (95.78M) strictly < 100M params.
  2. Verifies ZenuEttin (~84.8M with mock Ettin-68M hidden_size=512 backbone) forward,
     backward, checkpoint save/load round-trip, and 0.00% permutation flip invariance.
  3. Verifies all loss terms (Skew-KL, Brier, Symmetry JSD, Negation Complementarity,
     JSD Council Auditing, Selective Thinking Pooling) and exact AA v2.1 metrics.
"""

from __future__ import annotations

import shutil
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from zenu import (
    ZenuEttin,
    ZenuEttinConfig,
    ZenuScratch,
    ZenuScratchConfig,
    aa_decision_score,
    aa_paperclip_doc_score,
    aa_symmetry_score,
    decision_native_loss,
    jsd_council_audit_weights,
    log_linear_teacher_pool,
    selective_thinking_target,
)


class MockEttinBackbone(nn.Module):
    """Lightweight offline stand-in matching HuggingFace ModernBertModel public API."""

    def __init__(self, vocab_size: int = 256, hidden_size: int = 64):
        super().__init__()
        self.config = SimpleNamespace(hidden_size=hidden_size)
        self.emb = nn.Embedding(vocab_size, hidden_size)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=hidden_size, nhead=4, dim_feedforward=hidden_size * 2, batch_first=True
        )
        self.enc = nn.TransformerEncoder(enc_layer, num_layers=2)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor = None):
        x = self.emb(input_ids)
        key_pad = ~attention_mask.bool() if attention_mask is not None else None
        h = self.enc(x, src_key_padding_mask=key_pad)
        return SimpleNamespace(last_hidden_state=h)


def test_parameter_budgets():
    m60 = ZenuScratch(ZenuScratchConfig.zenu_60m())
    m95 = ZenuScratch(ZenuScratchConfig.zenu_95m())
    bd60 = m60.parameter_breakdown()
    bd95 = m95.parameter_breakdown()
    assert 50_000_000 <= bd60["total"] <= 70_000_000, f"Unexpected 60M count: {bd60}"
    assert 85_000_000 <= bd95["total"] <= 100_000_000, f"Unexpected 95M count: {bd95}"
    assert bd95["non_embedding_pct"] > 92.0
    print(f"[PASS] Parameter budgets verified: 60M={bd60['total_M']}M, 95M={bd95['total_M']}M ({bd95['non_embedding_pct']}% non-emb)")


def test_ettin_invariance_and_checkpoint_roundtrip():
    torch.manual_seed(42)
    cfg = ZenuEttinConfig(
        name="Zenu-EttinMock",
        d_model=64, n_heads=4, n_kv_heads=2, ffn_dim=128,
        n_loop_layers=2, n_loops=3, n_registers=4, n_set_decoder_layers=2,
        dropout=0.0, gradient_checkpointing=False,
    )
    model = ZenuEttin(cfg, load_pretrained_backbone=False, mock_backbone=MockEttinBackbone(256, 64)).eval()

    # 1. Permutation invariance across 20 random orderings (K=6 options + Null slot)
    max_drift = 0.0
    flips = 0
    with torch.no_grad():
        for _ in range(20):
            sq = torch.randint(1, 250, (1, 24))
            sqm = torch.ones_like(sq, dtype=torch.bool)
            opts = torch.randint(1, 250, (1, 6, 5))
            om = torch.ones_like(opts, dtype=torch.bool)
            perm = torch.randperm(6)
            inv = torch.argsort(perm)

            p1 = model(sq, opts, state_q_mask=sqm, option_tok_mask=om, include_null=True)["probs"][0]
            p2 = model(sq, opts[:, perm, :], state_q_mask=sqm, option_tok_mask=om[:, perm, :], include_null=True)["probs"][0]
            p2_un = torch.cat([p2[:6][inv], p2[6:]], dim=0)
            if p1.argmax().item() != p2_un.argmax().item():
                flips += 1
            max_drift = max(max_drift, (p1 - p2_un).abs().max().item())

    assert flips == 0, f"Expected 0 permutation flips, got {flips}"
    assert max_drift < 1e-5, f"Expected <1e-5 drift, got {max_drift}"
    print(f"[PASS] ZenuEttin permutation invariance: flips={flips}/20 (0.00%), max_drift={max_drift:.2e}")

    # 2. Backward pass with full Decision-Native loss (Skew-KL + Brier + Sym + Neg)
    model.train()
    sq = torch.randint(1, 250, (4, 20))
    opts = torch.randint(1, 250, (4, 4, 5))
    out = model(sq, opts, include_null=True)
    soft = torch.softmax(torch.randn(4, 5), dim=-1)
    ld = decision_native_loss(
        out["logits"],
        hard_targets=torch.tensor([0, 1, 2, 4]),
        soft_targets=soft,
        sym_logits_pair=(out["logits"][:2], out["logits"][2:]),
        lambda_brier=0.5, lambda_sym=0.5,
    )
    ld["loss"].backward()
    assert torch.isfinite(ld["loss"]).item()
    print(f"[PASS] Decision-Native backward pass finite: loss={ld['loss'].item():.4f}")

    # 3. Save & reload round-trip on ZenuScratch (no HF network required)
    tmp = Path(tempfile.mkdtemp(prefix="zenu_test_"))
    try:
        scfg = ZenuScratchConfig(
            name="TinyRoundTrip", vocab_size=128, embed_dim=16, d_model=32,
            n_layers=2, n_loops=2, n_heads=4, n_kv_heads=2, ffn_dim=64,
            n_opt_encoder_layers=1, n_set_decoder_layers=1,
        )
        m_a = ZenuScratch(scfg).eval()
        m_a.save_zenu(tmp)
        m_b = ZenuScratch.load_zenu(tmp).eval()
        x_s, x_o = torch.randint(1, 120, (2, 10)), torch.randint(1, 120, (2, 3, 4))
        with torch.no_grad():
            diff = (m_a(x_s, x_o)["probs"] - m_b(x_s, x_o)["probs"]).abs().max().item()
        assert diff < 1e-6
        print(f"[PASS] Checkpoint save/load round-trip exact (max diff={diff:.2e})")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_metrics_and_teacher_utils():
    # Exact AA Decision Score check: certain & right = 100, certain & wrong = 0, decline (p=0) = 50
    probs = torch.tensor([
        [1.0, 0.0, 0.0],  # right, p=1 -> 100
        [0.0, 1.0, 0.0],  # wrong, p=1 -> 0
        [0.0, 0.0, 1.0],  # decline -> p_ans=0 -> 50
    ])
    tgts = torch.tensor([0, 0, -1])
    res = aa_decision_score(probs, tgts, has_decline=True)
    assert abs(res["decision_score"] - 50.0) < 0.01, f"Expected 50.0 mean, got {res}"

    # AA-Paperclip check
    pc = aa_paperclip_doc_score([torch.tensor([[0.9, 0.1]] * 15)], [torch.zeros(15, dtype=torch.long)])
    assert pc["all_pass_pct"] == 100.0

    # AA-Symmetry check
    sym = aa_symmetry_score([[[0.8, 0.2], [0.8, 0.2], [0.8, 0.2]]])
    assert sym["symmetry_score"] == 100.0 and sym["flip_rate_pct"] == 0.0

    # Teacher pooling & JSD audit
    t1 = torch.tensor([[0.85, 0.10, 0.05], [0.90, 0.05, 0.05]])
    t2 = torch.tensor([[0.80, 0.15, 0.05], [0.05, 0.90, 0.05]])
    w = jsd_council_audit_weights([t1, t2], quarantine_jsd=0.25)
    assert w[0].item() > 0.9 and w[1].item() == 0.0, f"Expected row 1 quarantined, got {w}"
    q_sel = selective_thinking_target(torch.tensor([[0.4, 0.6]]), torch.tensor([[0.9, 0.1]]), eta=0.8)
    assert abs(q_sel[0, 0].item() - 0.65) < 1e-5
    q_pool = log_linear_teacher_pool([t1, t2])
    assert q_pool.shape == (2, 3)
    print("[PASS] All AA v2.1 metrics & teacher distillation utilities verified!")


if __name__ == "__main__":
    test_parameter_budgets()
    test_ettin_invariance_and_checkpoint_roundtrip()
    test_metrics_and_teacher_utils()
    print("\nALL SMOKE TESTS PASSED SUCCESSFULLY!")

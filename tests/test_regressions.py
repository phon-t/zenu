"""
Regression tests for the 2026-12-29 audit fixes. Offline, no network,
no transformers/datasets: pure helpers from zenu/dataset_schema.py plus
torch-only checks (skipped if torch is unavailable).

Run:  python tests/test_regressions.py     (or under pytest)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from zenu.dataset_schema import (  # noqa: E402
    dedupe_records,
    group_wise_split,
    make_record,
    parse_decisionbank_row,
    parse_when2call_row,
)

try:
    import torch
except Exception:  # pragma: no cover
    torch = None


# ---------------------------------------------------------------- DecisionBank
def test_decisionbank_schema():
    row = {
        "state": "Invoice #7 total $120, PO missing.",
        "question": "Should this invoice be approved?",
        "options": [
            {"id": "approve", "description": "Approve payment"},
            {"id": "reject", "description": "Reject payment"},
        ],
        "qtype": "noul",
        "label": "reject",
        "target_distribution": [0.15, 0.85],
    }
    rec = parse_decisionbank_row(row, "db_0")
    assert rec is not None
    assert rec["options"] == ["Approve payment", "Reject payment"], rec["options"]
    assert rec["option_ids"] == ["approve", "reject"]
    assert rec["q_type"] == 1, rec["q_type"]          # qtype, not question_type
    assert rec["soft_probs"] == [0.15, 0.85]          # target_distribution kept
    assert rec["target"] == 1                          # label resolved by option id

    # Dict-form distribution keyed by option id + score qtype + label by text.
    row2 = {
        "state": "Candidate with 6 years experience.",
        "question": "Rate seniority:",
        "options": [{"id": "jr", "description": "Junior"},
                    {"id": "sr", "description": "Senior"}],
        "qtype": "score",
        "label": "Senior",
        "target_distribution": {"jr": 0.2, "sr": 0.8},
    }
    rec2 = parse_decisionbank_row(row2, "db_1")
    assert rec2["q_type"] == 2 and rec2["target"] == 1
    assert rec2["soft_probs"] == [0.2, 0.8]

    # No label: target falls back to soft argmax; unusable rows dropped.
    row3 = dict(row, label=None, qtype="choice")
    assert parse_decisionbank_row(row3, "db_2")["target"] == 1
    assert parse_decisionbank_row({"state": "x", "question": "y", "options": []}, "db_3") is None
    print("[PASS] DecisionBank schema (options{id,description}, qtype, target_distribution)")


# ----------------------------------------------------------------- When2Call
def _w2c(assistant: str, user: str = "Fetch my account details.") -> dict:
    return {
        "tools": [{"name": "get_account", "description": "Fetch account",
                   "parameters": {"type": "dict", "properties": {"id": {"type": "int"}}}}],
        "messages": [
            {"role": "user", "content": user},
            {"role": "assistant", "content": assistant},
        ],
    }


def test_when2call_train_sft_schema():
    cases = [
        ('<TOOLCALL>[{"name": "get_account", "arguments": {"id": 3}}]</TOOLCALL>', 0),
        ("Your account was opened in 2021 and is in good standing.", 1),
        ("Could you please specify your account id so I can look it up?", 2),
        ("Apologies, but I'm unable to provide real-time information.", 3),
    ]
    for i, (reply, expected) in enumerate(cases):
        rec = parse_when2call_row(_w2c(reply), f"w2c_{i}")
        assert rec is not None and rec["target"] == expected, (reply, rec)
        assert len(rec["options"]) == 4
        # The assistant reply (the label source) must not leak into the state.
        assert reply[:30] not in rec["state"]
        assert "get_account" in rec["state"]
    print("[PASS] When2Call train_sft schema (4-way label derived, no reply leakage)")


# ------------------------------------------------------- group split / dedupe
def test_group_wise_split_no_leakage():
    rows = []
    for g in range(60):
        for q in range(3):  # 3 questions about the same document/state
            rows.append(make_record(f"r{g}_{q}", "synthetic_paperclip", 0,
                                    f"Document {g} contents", f"Question {q}?",
                                    ["A", "B"], target=0))
    train, val, cal = group_wise_split(rows, n_val=30, n_cal=30, seed=42)
    assert len(train) + len(val) + len(cal) == len(rows)
    g_train = {r["group_id"] for r in train}
    g_val = {r["group_id"] for r in val}
    g_cal = {r["group_id"] for r in cal}
    assert not (g_train & g_val) and not (g_train & g_cal) and not (g_val & g_cal)
    assert val and cal and train
    print("[PASS] Group-wise val/cal split (no group straddles splits)")


def test_dedupe_mnli_squad_vs_decisionbank():
    db = make_record("db_0", "decisionbank", 0, "Premise text here.", "Entailment?",
                     ["Yes", "No"], target=0)
    mnli_same_state = make_record("mnli_0", "mnli", 0, "Premise text here.",
                                  "What is the logical relationship?", ["E", "N", "C"], target=0)
    mnli_fresh = make_record("mnli_1", "mnli", 0, "A different premise.",
                             "What is the logical relationship?", ["E", "N", "C"], target=1)
    exact_dupe = dict(db, id="db_0_copy")
    out = dedupe_records([db, mnli_same_state, mnli_fresh, exact_dupe])
    assert [r["id"] for r in out] == ["db_0", "mnli_1"], [r["id"] for r in out]
    print("[PASS] Dedupe (exact dupes + MNLI/SQuAD state overlap vs DecisionBank)")


# ------------------------------------------------------------ static guards
def test_static_config_guards():
    build = (ROOT / "scripts/01_build_dataset.py").read_text()
    assert '"DecisionBank-260k"' in build
    assert '"train_sft"' in build
    assert "ingest_evalsafe" not in build
    assert 'load_dataset("typesafeAI/evalsafe-onet"' not in build
    assert "private=True" in build

    meta = json.loads((ROOT / "kaggle/kernel-metadata-template.json").read_text())
    for key in ("is_private", "enable_gpu", "enable_tpu", "enable_internet"):
        assert isinstance(meta[key], bool), (key, meta[key])

    runner = (ROOT / "kaggle/train_runner_template.py").read_text()
    assert 'sh("nvidia-smi")' not in runner          # CPU Stage0 must not crash
    assert "shutil.which" in runner and "stage0_data" in runner

    readme = (ROOT / "README.md").read_text()
    assert "MIT" in readme and "19-layer" in readme
    assert "Apache-2.0" not in readme and "22-layer" not in readme

    trainer = (ROOT / "scripts/03_train_kaggle_ddp.py").read_text()
    assert 'batch["has_soft"].all()' not in trainer  # per-row soft mask
    assert "soft_row_mask" in trainer and "ddp_barrier" in trainer
    assert 'q_type=batch["q_types"]' in trainer      # per-row q_type
    print("[PASS] Static guards (configs, EvalSafe removal, metadata booleans, claims)")


# ---------------------------------------------------------------- torch bits
class _FakeTokenizer:
    pad_token_id = 0

    def __call__(self, texts, padding=True, truncation=True, max_length=64,
                 return_tensors="pt"):
        rows = [[(ord(c) % 200) + 1 for c in t[:max_length]] or [1] for t in texts]
        width = max(len(r) for r in rows)
        ids = torch.zeros((len(rows), width), dtype=torch.long)
        mask = torch.zeros((len(rows), width), dtype=torch.long)
        for i, r in enumerate(rows):
            ids[i, :len(r)] = torch.tensor(r)
            mask[i, :len(r)] = 1
        return {"input_ids": ids, "attention_mask": mask}


def test_collator_per_row_q_types_and_soft():
    if torch is None:
        print("[SKIP] torch unavailable"); return
    from zenu.data_utils import DecisionCollator
    batch = [
        make_record("a", "decisionbank", 1, "State A", "Yes?", ["No", "Yes"],
                    target=1, soft_probs=[0.2, 0.8]),
        make_record("b", "mnli", 0, "State B", "Pick:", ["X", "Y", "Z"], target=2),
        make_record("c", "synthetic_paperclip", 2, "State C", "Rate:",
                    ["Low", "Mid", "High", "Top"], target=3),
    ]
    enc = DecisionCollator(_FakeTokenizer())(batch)
    assert enc["q_types"].tolist() == [1, 0, 2], enc["q_types"]
    assert enc["has_soft"].tolist() == [True, False, False]
    print("[PASS] Collator per-row q_types + mixed has_soft")


def test_mixed_batch_soft_mask_loss():
    if torch is None:
        print("[SKIP] torch unavailable"); return
    from zenu.losses import decision_native_loss, skew_kl_distill_loss
    logits = torch.tensor([[2.0, 0.0], [0.0, 2.0]])
    soft = torch.tensor([[0.9, 0.1], [0.0, 0.0]])   # row 1 has no soft target
    mask = torch.tensor([True, False])
    out = decision_native_loss(
        logits, hard_targets=torch.tensor([0, 1]), soft_targets=soft,
        soft_row_mask=mask, lambda_brier=0.5,
    )
    # KL must come from the soft row only, identical to that row alone.
    expected_kl = skew_kl_distill_loss(logits[:1], soft[:1])
    assert torch.isfinite(out["loss"])
    assert abs(out["kl"].item() - expected_kl.item()) < 1e-6, (out["kl"], expected_kl)
    assert out["kl"].item() > 0
    print("[PASS] Mixed-batch per-row soft mask (soft row kept, hard row excluded)")


def test_per_row_q_type_temperatures():
    if torch is None:
        print("[SKIP] torch unavailable"); return
    from zenu import ZenuScratch, ZenuScratchConfig
    torch.manual_seed(0)
    cfg = ZenuScratchConfig(name="Tiny", vocab_size=128, embed_dim=16, d_model=32,
                            n_layers=2, n_loops=1, n_heads=4, n_kv_heads=2,
                            ffn_dim=64, n_opt_encoder_layers=1,
                            n_set_decoder_layers=1, dropout=0.0)
    model = ZenuScratch(cfg).eval()
    with torch.no_grad():
        model.log_temps.copy_(torch.tensor([0.0, 0.7, -0.5]))  # distinct temps
        sq = torch.randint(1, 120, (3, 10))
        opts = torch.randint(1, 120, (3, 3, 4))
        mixed = model(sq, opts, q_type=torch.tensor([0, 1, 2]))["probs"]
        for i, qt in enumerate((0, 1, 2)):
            scalar = model(sq[i:i+1], opts[i:i+1], q_type=qt)["probs"][0]
            assert torch.allclose(mixed[i], scalar, atol=1e-6), (i, mixed[i], scalar)
    print("[PASS] Per-row q_type temperatures match scalar-q_type forwards")


def test_fp16_safe_mask_values():
    # Kaggle smoke 2026-12-29: autocast einsum -> Half, masked_fill(-1e9)
    # raised "value cannot be converted to type c10::Half without overflow"
    # on first forward. All mask fills must be fp16-safe (-1e4).
    import pathlib
    root = pathlib.Path(__file__).resolve().parent.parent / "zenu"
    import re
    for f in root.glob("*.py"):
        assert not re.search(r"masked_fill\([^)]*-1e9", f.read_text()), f"{f} still has fp16-unsafe masked_fill -1e9"
    if torch is not None:
        x = torch.zeros(2, 3, dtype=torch.float16)
        m = torch.tensor([[True, False, True]] * 2)
        y = x.masked_fill(~m, -1e4)
        assert torch.isfinite(y).all()
    print("[PASS] Mask fills are fp16-safe (no -1e9)")


if __name__ == "__main__":
    test_decisionbank_schema()
    test_when2call_train_sft_schema()
    test_group_wise_split_no_leakage()
    test_dedupe_mnli_squad_vs_decisionbank()
    test_static_config_guards()
    test_collator_per_row_q_types_and_soft()
    test_mixed_batch_soft_mask_loss()
    test_per_row_q_type_temperatures()
    test_fp16_safe_mask_values()
    print("\nALL REGRESSION TESTS PASSED!")

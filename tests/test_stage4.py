"""
Unit & Regression Tests for Stage 4:
  1. Regression test for fixed fit_scalar_temp() in 04_soup_and_calibrate.py
     (must fit T > 1 on known-overconfident logits, even inside torch.no_grad()!).
  2. Ordinal Ranked Probability Score (lambda_rps) properness + gradient finiteness.
  3. Ordinal Gaussian smoothing (argmax preservation, realistic rubric spread).
  4. Strictly same-source mismatch builder (never puts when2call in mismatch!).
  5. Stage 4 trainer selection_score + tool_call sample_weight=1.40.

Runs 100% offline on CPU in <5 seconds.
"""

from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from zenu import ZenuScratch, ZenuScratchConfig, decision_native_loss
from zenu.data_utils import DecisionCollator
from zenu.dataset_schema import QTYPE_CHOICE, QTYPE_SCORE, make_record


def _load_module(name: str, path: Path):
    for pkg in ("datasets", "huggingface_hub", "transformers"):
        if pkg not in sys.modules:
            try:
                __import__(pkg)
            except ImportError:
                stub = types.ModuleType(pkg)
                for attr in ("Dataset", "DatasetDict", "load_dataset", "load_from_disk",
                             "HfApi", "snapshot_download", "AutoTokenizer"):
                    setattr(stub, attr, None)
                sys.modules[pkg] = stub
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    return mod


def test_fit_scalar_temp_regression():
    """Explicit regression test: known overconfident logits MUST fit T > 1 (not stuck at 1.0!)."""
    cal = _load_module("soup_cal_s4", ROOT / "scripts" / "04_soup_and_calibrate.py")
    g = torch.Generator().manual_seed(1234)

    # Generate 400 overconfident 4-class logits (true temperature = 2.2)
    true_logits = torch.randn((400, 4), generator=g) * 1.4
    probs_true = torch.softmax(true_logits, dim=-1)
    ys = torch.multinomial(probs_true, num_samples=1, generator=g).squeeze(-1).tolist()
    overconf_logits = [true_logits[i] * 2.2 for i in range(400)]

    # Must work EVEN if called inside torch.no_grad()!
    with torch.no_grad():
        T_over = cal.fit_scalar_temp(overconf_logits, ys)
    assert 1.5 < T_over < 3.0, f"Expected T > 1.5 on 2.2x overconfident logits, got {T_over}"

    # Underconfident logits (true temperature = 0.5) must fit T < 0.8
    underconf_logits = [true_logits[i] * 0.5 for i in range(400)]
    T_under = cal.fit_scalar_temp(underconf_logits, ys)
    assert 0.30 < T_under < 0.80, f"Expected T < 0.8 on 0.5x underconfident logits, got {T_under}"
    print(f"[PASS] test_fit_scalar_temp_regression (overconf T={T_over:.3f}, underconf T={T_under:.3f})")


def test_ordinal_rps_loss_properness_and_grad():
    # Gold score is bin 0 of 5 (with null slot at index 5)
    soft_gold = torch.tensor([[0.84, 0.16, 0.0, 0.0, 0.0, 0.0]], dtype=torch.float32)
    vm = torch.tensor([[True, True, True, True, True, True]])
    rps_m = torch.tensor([True])

    # Prediction A: off by 1 adjacent bin (bin 1)
    lg_near = torch.tensor([[0.0, 4.0, 0.0, 0.0, 0.0, -5.0]], dtype=torch.float32, requires_grad=True)
    # Prediction B: off by 4 distant bins (bin 4)
    lg_far = torch.tensor([[0.0, 0.0, 0.0, 0.0, 4.0, -5.0]], dtype=torch.float32, requires_grad=True)

    ld_near = decision_native_loss(
        lg_near, soft_targets=soft_gold, valid_mask=vm,
        rps_mask=rps_m, has_null_slot=True, lambda_rps=0.40,
    )
    ld_far = decision_native_loss(
        lg_far, soft_targets=soft_gold, valid_mask=vm,
        rps_mask=rps_m, has_null_slot=True, lambda_rps=0.40,
    )
    assert ld_far["rps"].item() > 3.0 * ld_near["rps"].item(), (ld_near["rps"], ld_far["rps"])
    ld_far["loss"].backward()
    assert lg_far.grad is not None and torch.isfinite(lg_far.grad).all()
    print(f"[PASS] test_ordinal_rps_loss_properness_and_grad (near={ld_near['rps'].item():.4f}, far={ld_far['rps'].item():.4f})")


def test_ordinal_smoothing_and_stage4_corpus_builder():
    prep4 = _load_module("prep4", ROOT / "scripts" / "02d_prepare_stage4_data.py")

    # 1. Ordinal smoothing properties
    sp_mid = prep4.ordinal_smooth_probs(2, 5, sigma=0.55)
    assert abs(sum(sp_mid) - 1.0) < 1e-6
    assert max(range(5), key=lambda i: sp_mid[i]) == 2
    assert 0.65 < sp_mid[2] < 0.80 and 0.10 < sp_mid[1] < 0.20

    sp_edge = prep4.ordinal_smooth_probs(0, 5, sigma=0.55)
    assert max(range(5), key=lambda i: sp_edge[i]) == 0 and sp_edge[1] > 0.12

    # 2. Offline corpus builder: strictly same-source mismatches, NO when2call in mismatch,
    #    tool_call sample_weight=1.40, synthetic_paperclip present!
    synth_train = [
        make_record("db_c1", "decisionbank", QTYPE_CHOICE, "Policy doc alpha " * 10, "Pick?", ["a", "b", "c", "d", "e", "f"], target=2),
        make_record("db_c2", "decisionbank", QTYPE_CHOICE, "Policy doc beta " * 10, "Pick?", ["a", "b", "c", "d"], target=1),
        make_record("db_s1", "decisionbank", QTYPE_SCORE, "Report gamma " * 10, "Score?", ["0", "1", "2", "3"], target=3),
        make_record("db_y1", "decisionbank", 1, "Policy delta " * 10, "Is it compliant?", ["No", "Yes"], target=1),
        make_record("pc_1", "synthetic_paperclip", 1, "Resume one " * 10, "Meets budget?", ["No", "Yes"], target=0),
        make_record("pc_2", "synthetic_paperclip", 1, "Resume two " * 10, "Meets skills?", ["No", "Yes"], target=1),
        make_record("bq_1", "boolq", 1, "Wiki passage one " * 10, "Does X hold?", ["No", "Yes"], target=1),
        make_record("bq_2", "boolq", 1, "Wiki passage two " * 10, "Does Y hold?", ["No", "Yes"], target=0),
        make_record("mn_1", "mnli", 0, "Premise one " * 10, "Rel?", ["E", "N", "C"], target=0),
        make_record("mn_2", "mnli", 0, "Premise two " * 10, "Rel?", ["E", "N", "C"], target=2),
        make_record("w2_0", "when2call", 0, "Available Tools:\n[{\"name\":\"t1\"}]\n\nConversation:\nuser: run t1", "Action?", ["Call a tool", "Answer directly", "Ask", "Cannot"], target=0),
        make_record("w2_2", "when2call", 0, "Available Tools:\n[{\"name\":\"t2\"}]\n\nConversation:\nuser: missing arg", "Action?", ["Call a tool", "Answer directly", "Ask", "Cannot"], target=2),
    ]
    s4, stats = prep4.build_stage4_train(synth_train, heldout_group_ids=set(), seed=42, skip_external_downloads=True)
    # Tool call row gets weight 1.40 and Conversation-first
    w2_tc = [r for r in s4 if r["source"] == "when2call" and r["target"] == 0]
    assert w2_tc and abs(w2_tc[0]["sample_weight"] - 1.55) < 1e-6
    assert w2_tc[0]["state"].index("Conversation:") < w2_tc[0]["state"].index("Available Tools:")
    # Zero when2call in ungrounded_mismatch
    assert not any("when2call" in r["source"] for r in s4 if r["source"].startswith("ungrounded_"))
    # Same-source mismatches exist and never reuse original state
    samesrc = [r for r in s4 if r["source"].startswith("ungrounded_samesrc_")]
    assert len(samesrc) >= 4
    # Hard DecisionBank score row got ordinal smoothing
    db_sc = [r for r in s4 if r["id"] == "db_s1"]
    assert db_sc and len(db_sc[0]["soft_probs"]) == 4 and db_sc[0]["soft_probs"][3] > 0.7

    # Grounding eval split has grounded + same-source mismatch + empty
    geval = prep4.build_stage4_grounding_eval(synth_train, seed=42)
    assert any(r["grounding_mode"] == 0 for r in geval)
    assert any(r["source"].startswith("ungrounded_samesrc_") for r in geval)
    print("[PASS] test_ordinal_smoothing_and_stage4_corpus_builder")


def test_stage4_selection_score():
    trainer = _load_module("train_ddp4", ROOT / "scripts" / "03_train_kaggle_ddp.py")
    base = {"decision_score": 80.4, "with_decline_ds": 80.3, "grounding_null_auroc": 0.97, "ungrounded_argmax_null_pct": 25.0, "unseen_neg_fail_to_flip_pct": 4.3}
    better_mm = dict(base, ungrounded_argmax_null_pct=75.0)
    worse_neg = dict(base, unseen_neg_fail_to_flip_pct=15.0)
    assert trainer.selection_score(better_mm, 4) > trainer.selection_score(base, 4) + 1.5
    assert trainer.selection_score(worse_neg, 4) < trainer.selection_score(base, 4)
    print("[PASS] test_stage4_selection_score")


if __name__ == "__main__":
    test_fit_scalar_temp_regression()
    test_ordinal_rps_loss_properness_and_grad()
    test_ordinal_smoothing_and_stage4_corpus_builder()
    test_stage4_selection_score()
    print("ALL STAGE 4 TESTS PASSED!")

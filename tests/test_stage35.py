"""
Unit & Regression Tests for Stage 3.5 (State-Grounding + Generic Abstention
+ Answer-Only Uniform OOD Calibration + Conversation-First When2Call).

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
from zenu.dataset_schema import make_record
from zenu.ood_parsers import (
    parse_when2call_pref_row,
    parse_when2call_test_row,
    reformat_when2call_state,
)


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


class DummyTokenizer:
    pad_token_id = 0

    def __call__(self, texts, padding=True, truncation=True, max_length=64, return_tensors="pt"):
        if isinstance(texts, str):
            texts = [texts]
        encoded = []
        for t in texts:
            toks = [1 + (abs(hash(w)) % 200) for w in str(t).split()][:max_length]
            if not toks:
                toks = [1]
            encoded.append(toks)
        ml = max(len(x) for x in encoded)
        ids = torch.zeros((len(encoded), ml), dtype=torch.long)
        mask = torch.zeros((len(encoded), ml), dtype=torch.long)
        for i, x in enumerate(encoded):
            ids[i, : len(x)] = torch.tensor(x, dtype=torch.long)
            mask[i, : len(x)] = 1
        return {"input_ids": ids, "attention_mask": mask}


def test_when2call_conversation_first_and_pref():
    legacy = "Available Tools:\n[{\"name\": \"foo\"}]\n\nConversation:\nuser: hello world"
    reformatted = reformat_when2call_state(legacy)
    assert reformatted.index("Conversation:") < reformatted.index("Available Tools:")
    assert "user: hello world" in reformatted and "foo" in reformatted

    test_row = {
        "uuid": "u1",
        "source": "BFCL",
        "question": "Update my latte to extra sweet",
        "correct_answer": "cannot_answer",
        "tools": [{"name": f"tool_{i}", "desc": "x" * 200} for i in range(15)],
    }
    rt = parse_when2call_test_row(test_row)
    assert rt is not None and rt["target"] == 3
    assert rt["state"].index("Conversation:") < rt["state"].index("Available Tools:")

    pref_row = {
        "tools": [{"name": "get_ico_calendar"}],
        "messages": [{"role": "user", "content": "Show me completed ICOs"}],
        "chosen_response": {"role": "assistant", "content": "<TOOLCALL>[{\"name\": \"get_ico_calendar\"}]</TOOLCALL>"},
        "rejected_response": {"role": "assistant", "content": "Which language do you prefer?"},
    }
    rp = parse_when2call_pref_row(pref_row, "w2c_pref_0")
    assert rp is not None and rp["target"] == 0 and rp["source"] == "when2call_pref"
    assert rp["state"].index("Conversation:") < rp["state"].index("Available Tools:")
    print("[PASS] test_when2call_conversation_first_and_pref")


def test_ungrounded_uniform_loss_behavior():
    # Spiky answer logits on an ungrounded row must incur substantial unif_loss,
    # even when the null slot (index 4) has a huge positive logit!
    spiky = torch.tensor([[5.0, 0.0, 0.0, 0.0, 8.0]], dtype=torch.float32)
    flat = torch.tensor([[0.0, 0.0, 0.0, 0.0, 8.0]], dtype=torch.float32)
    vm = torch.tensor([[True, True, True, True, True]])
    um = torch.tensor([True])
    soft = torch.tensor([[0.03, 0.03, 0.03, 0.03, 0.88]])

    ld_spiky = decision_native_loss(
        spiky, soft_targets=soft, valid_mask=vm,
        ungrounded_mask=um, has_null_slot=True, lambda_ungrounded_unif=0.65,
    )
    ld_flat = decision_native_loss(
        flat, soft_targets=soft, valid_mask=vm,
        ungrounded_mask=um, has_null_slot=True, lambda_ungrounded_unif=0.65,
    )
    assert ld_spiky["unif"].item() > 0.5, ld_spiky
    assert ld_flat["unif"].item() < 1e-5, ld_flat
    print("[PASS] test_ungrounded_uniform_loss_behavior")


def test_stage35_trainer_targets_auroc_and_grads():
    trainer = _load_module("train_ddp35", ROOT / "scripts" / "03_train_kaggle_ddp.py")
    assert abs(trainer.compute_binary_auroc([0.1, 0.2, 0.8, 0.9], [0, 0, 1, 1]) - 1.0) < 1e-6
    assert abs(trainer.compute_binary_auroc([0.9, 0.8, 0.2, 0.1], [0, 0, 1, 1]) - 0.0) < 1e-6
    assert abs(trainer.compute_binary_auroc([0.5, 0.5, 0.5, 0.5], [0, 0, 1, 1]) - 0.5) < 1e-6

    s_low = trainer.selection_score({"decision_score": 80.0, "with_decline_ds": 80.0, "grounding_null_auroc": 0.55, "unseen_neg_fail_to_flip_pct": 5.0}, 35)
    s_high = trainer.selection_score({"decision_score": 80.0, "with_decline_ds": 80.0, "grounding_null_auroc": 0.90, "unseen_neg_fail_to_flip_pct": 5.0}, 35)
    assert s_high > s_low + 2.0

    cfg = ZenuScratchConfig(vocab_size=256, embed_dim=32, d_model=64, n_heads=4, n_kv_heads=2, ffn_dim=128,
                            n_layers=2, n_loops=2, n_registers=2, n_opt_encoder_layers=1, n_set_decoder_layers=1)
    model = ZenuScratch(cfg)
    tok = DummyTokenizer()
    collator = DecisionCollator(tok, max_state_len=32, max_opt_len=12)

    r0 = make_record("ans1", "decisionbank", 0, "real doc", "pick?", ["A", "B", "C", "D"], target=1, has_decline=True)
    r0["grounding_mode"] = 0
    r1 = make_record("unans1", "squad_v2_unans_mcq", 0, "passage", "who?", ["A", "B", "C", "D"], target=4, has_decline=True)
    r1["grounding_mode"] = 1
    r2 = make_record("cb1", "mmlu_closed_book", 0, "", "fact?", ["A", "B", "C", "D"], target=2, has_decline=True)
    r2["grounding_mode"] = 2
    r3 = make_record("ungr1", "ungrounded_empty_decisionbank", 0, "", "pick?", ["A", "B", "C", "D"], target=4, has_decline=True)
    r3["grounding_mode"] = 3

    batch = collator([r0, r1, r2, r3])
    soft = trainer.student_aware_abstention_targets(model, batch, torch.device("cpu"), hard_answerable_peak=0.92)
    assert abs(soft[0, 4].item()) < 1e-6 and abs(soft[0, 1].item() - 0.92) < 1e-5
    assert abs(soft[1, 4].item() - 0.92) < 1e-5
    assert abs(soft[2].sum().item() - 1.0) < 1e-5 and soft[2, 4].item() > 0.0
    assert abs(soft[3, 4].item() - 0.88) < 1e-5 and abs(soft[3, 0].item() - 0.03) < 1e-5

    out = model(
        batch["state_q_ids"], batch["option_ids"],
        state_q_mask=batch["state_q_mask"], option_tok_mask=batch["option_tok_mask"],
        option_valid_mask=batch["option_valid_mask"], include_null=True, q_type=batch["q_types"],
    )
    vm = torch.cat([batch["option_valid_mask"], torch.ones((4, 1), dtype=torch.bool)], dim=1)
    ld = decision_native_loss(
        out["logits"], hard_targets=None, soft_targets=soft, valid_mask=vm,
        ungrounded_mask=(batch["grounding_mode"] == 3), has_null_slot=True,
        lambda_brier=0.50, lambda_ungrounded_unif=0.65,
    )
    assert ld["unif"].item() >= 0.0
    ld["loss"].backward()
    assert torch.isfinite(ld["loss"])
    assert model.null_option_vec.grad is not None and model.null_option_vec.grad.abs().sum().item() > 0.0
    print("[PASS] test_stage35_trainer_targets_auroc_and_grads")


def test_stage35_corpus_builder_offline():
    prep35 = _load_module("prep35", ROOT / "scripts" / "02c_prepare_stage35_data.py")
    synth_train = [
        make_record("db_1", "decisionbank", 0, "Long policy document alpha " * 5, "Choose option", ["a", "b", "c", "d", "e", "f"], target=2),
        make_record("db_2", "decisionbank", 1, "Long policy document beta " * 5, "Is policy met?", ["No", "Yes"], target=1),
        make_record("pc_1", "synthetic_paperclip", 1, "Candidate resume gamma " * 5, "Does candidate meet budget?", ["No", "Yes"], target=0),
        make_record("bq_1", "boolq", 1, "Wikipedia passage delta " * 5, "Does Python support classes?", ["No", "Yes"], target=1),
        make_record("mn_1", "mnli", 0, "Premise text epsilon " * 5, "Relation?", ["E", "N", "C"], target=0),
        make_record("w2_1", "when2call", 0, "Available Tools:\n[{\"name\":\"t1\"}]\n\nConversation:\nuser: run t1", "Action?", ["Call a tool", "Answer directly", "Ask", "Cannot"], target=0),
        make_record("w2_2", "when2call", 0, "Available Tools:\n[{\"name\":\"t1\"}]\n\nConversation:\nuser: what is 2+2", "Action?", ["Call a tool", "Answer directly", "Ask", "Cannot"], target=1),
    ]
    s35 = prep35.build_stage35_train(synth_train, heldout_group_ids=set(), seed=42, skip_external_downloads=True)
    # Must contain synthetic_paperclip AND grounding_mode==3 ungrounded rows AND Conversation-first when2call!
    assert any(r["source"] == "synthetic_paperclip" for r in s35)
    ungr = [r for r in s35 if r["grounding_mode"] == 3]
    assert len(ungr) >= 4
    assert all(r["target"] == len(r["options"]) for r in ungr)
    w2_ans = [r for r in s35 if r["source"] == "when2call"]
    assert w2_ans and w2_ans[0]["state"].index("Conversation:") < w2_ans[0]["state"].index("Available Tools:")

    geval = prep35.build_grounding_eval_split(synth_train, seed=42)
    assert any(r["grounding_mode"] == 0 for r in geval)
    assert any(r["grounding_mode"] == 3 for r in geval)
    print("[PASS] test_stage35_corpus_builder_offline")


if __name__ == "__main__":
    test_when2call_conversation_first_and_pref()
    test_ungrounded_uniform_loss_behavior()
    test_stage35_trainer_targets_auroc_and_grads()
    test_stage35_corpus_builder_offline()
    print("ALL STAGE 3.5 TESTS PASSED!")

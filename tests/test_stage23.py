"""
Unit & Regression Tests for Stage 2, Stage 3, External OOD Parsers, and Diverse Negation.

Runs 100% offline on CPU in <5 seconds with zero HF downloads.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from zenu import ZenuScratch, ZenuScratchConfig, decision_native_loss
from zenu.data_utils import DecisionCollator
from zenu.dataset_schema import QTYPE_CHOICE, QTYPE_SCORE, QTYPE_YESNO, make_record
from zenu.ood_parsers import (
    HELD_OUT_NEG_FAMILIES,
    TRAIN_NEG_FAMILIES,
    is_standard_yesno_options,
    negate_question,
    parse_evalsafe_onet_row,
    parse_opendecisions_row,
    parse_when2call_test_row,
)


def _load_module(name: str, path: Path):
    import types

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


def test_ood_parsers():
    # 1. OpenDecisions choice, noul, score
    od_choice = {
        "id": "jb16-1",
        "family": "llm_router",
        "state": "Turn these expense lines into JSON.",
        "question": {
            "type": "choice",
            "instructions": "Classify the task type.",
            "criteria": {
                "chitchat": "Casual talk.",
                "extraction_json": "Structured JSON extraction.",
            },
        },
        "labels": ["chitchat", "extraction_json"],
        "expected": "extraction_json",
        "language": "en",
        "tier": "easy",
    }
    r1 = parse_opendecisions_row(od_choice)
    assert r1 is not None and r1["q_type"] == QTYPE_CHOICE and r1["target"] == 1
    assert "Structured JSON extraction" in r1["options"][1]

    od_noul = {
        "id": "jb16-2",
        "family": "llm_router",
        "state": "Contains no ID number.",
        "question": {
            "type": "noul",
            "instructions": "Must this route locally?",
            "criteria": {"true": "Has ID.", "false": "No ID."},
        },
        "labels": ["no", "yes"],
        "expected": "no",
        "language": "en",
    }
    r2 = parse_opendecisions_row(od_noul)
    assert r2 is not None and r2["q_type"] == QTYPE_YESNO and r2["target"] == 0
    assert r2["options"][0].startswith("No:") and r2["options"][1].startswith("Yes:")

    od_score = {
        "id": "jb16-3",
        "family": "calibration_gen",
        "state": "Urn has 1 defective in 13.",
        "question": {
            "type": "score",
            "instructions": "How many defective?",
            "criteria": ["None", "One", "Two"],
        },
        "labels": ["0", "1", "2"],
        "expected": "0",
        "target_probs": {"0": 0.85, "1": 0.15, "2": 0.0},
    }
    r3 = parse_opendecisions_row(od_score)
    assert r3 is not None and r3["q_type"] == QTYPE_SCORE and r3["target"] == 0
    assert abs(sum(r3["soft_probs"]) - 1.0) < 1e-6 and r3["soft_probs"][0] > 0.8

    # 2. EvalSafe-O*NET score, noul, choice
    es_score = {
        "case_id": "c1",
        "question_instance_id": "c1::q1",
        "kind": "score",
        "state_json": '"Performance Report for Marcus."',
        "question_json": '{"instruction": "Rate market analysis.", "levels": [{"value": 0, "description": "None"}, {"value": 1, "description": "Good"}]}',
        "consensus": {
            "status": "ok",
            "answer_json": "1",
            "probabilities": [{"option": "0", "probability": 0.2}, {"option": "1", "probability": 0.8}],
        },
    }
    e1 = parse_evalsafe_onet_row(es_score)
    assert e1 is not None and e1["q_type"] == QTYPE_SCORE and e1["target"] == 1
    assert abs(e1["soft_probs"][1] - 0.8) < 1e-6

    es_noul = {
        "case_id": "c1",
        "question_instance_id": "c1::q2",
        "kind": "noul",
        "state_json": '"Report text."',
        "question_json": '{"instruction": "Compared to peers?", "levels": [{"value": 0, "label": "False", "description": "No"}, {"value": 1, "label": "True", "description": "Yes"}]}',
        "consensus": {
            "status": "ok",
            "answer_json": "true",
            "probabilities": [{"option": "false", "probability": 0.1}, {"option": "true", "probability": 0.9}],
        },
    }
    e2 = parse_evalsafe_onet_row(es_noul)
    assert e2 is not None and e2["q_type"] == QTYPE_YESNO and e2["target"] == 1

    # 3. When2Call test
    w2 = {
        "uuid": "u1",
        "source": "BFCL",
        "question": "Update my latte",
        "correct_answer": "cannot_answer",
        "tools": [{"name": "change_drink"}],
    }
    rw = parse_when2call_test_row(w2)
    assert rw is not None and rw["target"] == 3 and "Available Tools:" in rw["state"]
    print("[PASS] test_ood_parsers")


def test_disjoint_negation_families():
    assert set(TRAIN_NEG_FAMILIES).isdisjoint(set(HELD_OUT_NEG_FAMILIES))
    q_sq = "Does the provided context contain enough information to answer: 'Who founded Acme?'?"
    q_bq = "Does Python support multiple inheritance?"
    train_outs = {negate_question(q_bq, f) for f in TRAIN_NEG_FAMILIES}
    unseen_outs = {negate_question(q_bq, f) for f in HELD_OUT_NEG_FAMILIES}
    assert len(train_outs) == len(TRAIN_NEG_FAMILIES)
    assert len(unseen_outs) == len(HELD_OUT_NEG_FAMILIES)
    assert train_outs.isdisjoint(unseen_outs)
    assert "lack sufficient" in negate_question(q_sq, "lexical_aux_not")
    ok, ni, yi = is_standard_yesno_options(["No: not supported", "Yes: supported"])
    assert ok and ni == 0 and yi == 1
    print("[PASS] test_disjoint_negation_families")


def test_stage2_mixed_k_neg_ce_and_sym_grads():
    cfg = ZenuScratchConfig(vocab_size=256, embed_dim=32, d_model=64, n_heads=4, n_kv_heads=2, ffn_dim=128,
                     n_layers=2, n_loops=2, n_registers=2, n_opt_encoder_layers=1, n_set_decoder_layers=1)
    model = ZenuScratch(cfg)
    tok = DummyTokenizer()
    collator = DecisionCollator(tok, max_state_len=32, max_opt_len=12)

    batch_rows = [
        # K=6 DecisionBank row (makes batch K_max=6, testing mixed-K negation!)
        make_record("db1", "decisionbank", 0, "state alpha", "pick one",
                    ["a", "b", "c", "d", "e", "f"], target=4),
        # K=2 Yes/No with negation pair
        make_record("sq1", "squad_v2_abst", 1, "state beta", "Does context answer X?",
                    ["No", "Yes"], target=1,
                    alt_question=negate_question("Does context answer X?", "lexical_aux_not"),
                    is_negation_pair=True),
        # K=3 MNLI with paraphrase pair
        make_record("mn1", "mnli", 0, "state gamma", "evaluate hypothesis",
                    ["Entailed", "Neutral", "Contradicted"], target=0,
                    alt_question="check statement", alt_options=["True", "Unclear", "False"],
                    is_negation_pair=False),
    ]
    batch = collator(batch_rows)
    out = model(
        batch["state_q_ids"], batch["option_ids"],
        state_q_mask=batch["state_q_mask"],
        option_tok_mask=batch["option_tok_mask"],
        option_valid_mask=batch["option_valid_mask"],
        include_null=False,
        q_type=batch["q_types"],
    )
    ab = batch["alt_batch"]
    alt_idx = batch["alt_indices"]
    alt_is_neg = batch["alt_is_neg"]
    out_alt = model(
        ab["state_q_ids"], ab["option_ids"],
        state_q_mask=ab["state_q_mask"],
        option_tok_mask=ab["option_tok_mask"],
        option_valid_mask=ab["option_valid_mask"],
        include_null=False,
        q_type=batch["alt_q_types"],
    )

    k_ans_min = min(batch["option_valid_mask"].shape[1], ab["option_valid_mask"].shape[1])
    m_sym = ~alt_is_neg
    sym_pair = (out["logits"][alt_idx[m_sym], :k_ans_min], out_alt["logits"][m_sym, :k_ans_min])
    sym_vmask = batch["option_valid_mask"][alt_idx[m_sym], :k_ans_min] & ab["option_valid_mask"][m_sym, :k_ans_min]

    is_bin = (batch["option_valid_mask"][alt_idx].sum(dim=-1) == 2) & (ab["option_valid_mask"].sum(dim=-1) == 2)
    m_neg = alt_is_neg & is_bin
    assert m_neg.any(), "Negation row must fire even inside a K=6 mixed batch!"
    idx_neg = alt_idx[m_neg]
    neg_pair = (out["logits"][idx_neg, :2], out_alt["logits"][m_neg, :2])
    neg_flipped_tgts = 1 - batch["targets"][idx_neg]

    loss_dict = decision_native_loss(
        out["logits"],
        hard_targets=batch["targets"],
        valid_mask=batch["option_valid_mask"],
        sym_logits_pair=sym_pair,
        sym_valid_mask=sym_vmask,
        neg_logits_pair=neg_pair,
        neg_flipped_targets=neg_flipped_tgts,
        lambda_brier=0.25,
        lambda_sym=0.50,
        lambda_neg=0.80,
        lambda_neg_ce=0.65,
    )
    assert loss_dict["neg_ce"].item() > 0.0
    assert loss_dict["sym"].item() >= 0.0
    loss_dict["loss"].backward()
    assert torch.isfinite(loss_dict["loss"])
    print("[PASS] test_stage2_mixed_k_neg_ce_and_sym_grads")


def test_stage3_selective_abstention_and_null_grad():
    # Import student_aware_abstention_targets directly from trainer
    trainer = _load_module("train_ddp", ROOT / "scripts" / "03_train_kaggle_ddp.py")
    cfg = ZenuScratchConfig(vocab_size=256, embed_dim=32, d_model=64, n_heads=4, n_kv_heads=2, ffn_dim=128,
                     n_layers=2, n_loops=2, n_registers=2, n_opt_encoder_layers=1, n_set_decoder_layers=1)
    model = ZenuScratch(cfg)
    tok = DummyTokenizer()
    collator = DecisionCollator(tok, max_state_len=32, max_opt_len=12)

    r_unans = make_record("u1", "squad_v2_unans_mcq", 0, "ctx1", "who?", ["A", "B", "C", "D"], target=4, has_decline=True)
    r_unans["allow_student_abstention"] = True

    r_ans = make_record("a1", "decisionbank", 0, "ctx2", "pick?", ["A", "B", "C", "D"], target=2, has_decline=True)
    r_ans["allow_student_abstention"] = False

    r_cb = make_record("cb1", "mmlu_closed_book", 0, "closed book", "fact?", ["A", "B", "C", "D"], target=1, has_decline=True)
    r_cb["allow_student_abstention"] = True

    batch = collator([r_unans, r_ans, r_cb])
    soft = trainer.student_aware_abstention_targets(model, batch, torch.device("cpu"))
    assert soft.shape == (3, 5)
    # Row 0 (explicit Decline): strong decline target (0.92)
    assert soft[0, 4].item() >= 0.90
    # Row 1 (answerable in-context): ZERO Decline mass!
    assert abs(soft[1, 4].item()) < 1e-6
    assert abs(soft[1, :4].sum().item() - 1.0) < 1e-5
    # Row 2 (closed-book): sum == 1.0 and Decline > 0
    assert abs(soft[2].sum().item() - 1.0) < 1e-5 and soft[2, 4].item() > 0.0

    # Verify null_option_vec receives nonzero gradient in Stage 3!
    out = model(
        batch["state_q_ids"], batch["option_ids"],
        state_q_mask=batch["state_q_mask"],
        option_tok_mask=batch["option_tok_mask"],
        option_valid_mask=batch["option_valid_mask"],
        include_null=True,
        q_type=batch["q_types"],
    )
    vm = torch.cat([batch["option_valid_mask"], torch.ones((3, 1), dtype=torch.bool)], dim=1)
    ld = decision_native_loss(out["logits"], hard_targets=None, soft_targets=soft, valid_mask=vm, lambda_brier=0.80)
    ld["loss"].backward()
    assert model.null_option_vec.grad is not None and model.null_option_vec.grad.abs().sum().item() > 0.0
    print("[PASS] test_stage3_selective_abstention_and_null_grad")


def test_stage23_corpus_builder_offline():
    prep = _load_module("prep23", ROOT / "scripts" / "02b_prepare_stage23_data.py")
    synth_train = [
        make_record("db_k6", "decisionbank", 0, "s1", "q1", ["o1", "o2", "o3", "o4", "o5", "o6"], target=2),
        make_record("db_yn", "decisionbank", 1, "s2", "Is policy met?", ["No", "Yes"], target=1),
        make_record("sq_1", "squad_v2_abst", 1, "s3", "Does the provided context contain enough information to answer: 'Who?'?", ["No", "Yes"], target=0),
        make_record("w2c_1", "when2call", 0, "s4", "action?", ["a", "b", "c", "d"], target=0),
    ]
    s2 = prep.build_stage2_train(synth_train, seed=42)
    # K=6 row should appear twice with sample_weight=1.35
    k6_rows = [r for r in s2 if r["id"].startswith("db_k6")]
    assert len(k6_rows) == 2 and all(abs(r["sample_weight"] - 1.35) < 1e-6 for r in k6_rows)
    # DecisionBank Yes/No row should now have a diverse train negation!
    db_yn_rows = [r for r in s2 if r["id"] == "db_yn"]
    assert len(db_yn_rows) == 1 and db_yn_rows[0]["is_negation_pair"] and db_yn_rows[0]["alt_question"]
    # Ensure NO unseen family string leaks into Stage 2 train
    for r in s2:
        aq = r["alt_question"]
        assert "Would it be incorrect to answer" not in aq
        assert "rule out an affirmative" not in aq
        assert "Is it NOT the case that the answer" not in aq

    unseen = prep.build_unseen_neg_eval(synth_train, seed=42)
    assert len(unseen) >= 2 and all(r["is_negation_pair"] for r in unseen)

    s3 = prep.build_stage3_train(synth_train, heldout_group_ids=set(), seed=42, skip_external_downloads=True)
    assert len(s3) >= 4
    assert all(r["has_decline"] is True and r["allow_student_abstention"] is False for r in s3)
    print("[PASS] test_stage23_corpus_builder_offline")


if __name__ == "__main__":
    test_ood_parsers()
    test_disjoint_negation_families()
    test_stage2_mixed_k_neg_ce_and_sym_grads()
    test_stage3_selective_abstention_and_null_grad()
    test_stage23_corpus_builder_offline()
    print("ALL STAGE 2/3 & OOD TESTS PASSED!")

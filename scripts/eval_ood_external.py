"""
Step 0 & Step 5 — Zero-GPU External OOD Benchmark Evaluator for Zenu.

Evaluates any Zenu checkpoint (local dir or HF repo) on true held-out external
benchmarks using Muse's verified fast CPU path (bf16-autocast backbone + fp32 head
+ option-embedding cache + resumable JSONL predictions), OR CUDA FP16 if a GPU is
present:

  1. jgeuter/OpenDecisions (default/test, 2,352 rows) — AA Decision Index proxy
       * Overall, English-only vs all languages, by type / family / tier / K
       * 100-item 3x option-order permutation symmetry verification
  2. typesafeAI/evalsafe-onet (questions/test) — cleanly excluded from Stage 0/1/2/3!
       * Decision Score vs OpenAI+Anthropic consensus + Soft Brier/KL + by kind
  3. nvidia/When2Call (test/mcq + optional test/llm_judge) — tool routing OOD test
       * Decision Score + per-class recall (tool_call, direct, request_for_info, cannot_answer)
  4. Unseen-Phrasing Negation Probe (when --val_dataset is provided)
       * Strictly uses HELD_OUT_NEG_FAMILIES never seen in Stage 2/3 training!

Usage (CPU, 0 GPU hours):
  python scripts/eval_ood_external.py \
      --model_dir ~/workspace/zenu/stage1/checkpoint-final \
      --output_dir ~/workspace/zenu/eval_ood_stage1 \
      --benchmarks opendecisions evalsafe when2call_mcq \
      --val_dataset ~/workspace/zenu/corpus
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
from datasets import load_dataset, load_from_disk
from huggingface_hub import snapshot_download
from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from zenu import (
    ZenuEttin,
    aa_decision_score,
    aa_symmetry_score,
    selective_accuracy_curve,
)
from zenu.data_utils import format_state_question
from zenu.ood_parsers import (
    HELD_OUT_NEG_FAMILIES,
    is_standard_yesno_options,
    negate_question,
    parse_evalsafe_onet_row,
    parse_opendecisions_row,
    parse_when2call_test_row,
)


class CachedZenuScorer:
    """Fast CPU-friendly scorer with bf16 backbone autocast + fp32 decision head + option cache."""

    def __init__(
        self,
        model: ZenuEttin,
        tokenizer: Any,
        device: torch.device,
        max_state_len: int = 1024,
        max_opt_len: int = 64,
        cpu_bf16: bool = True,
        temp_override: Optional[Dict[int, float]] = None,
    ):
        self.model = model.to(device).eval()
        self.tok = tokenizer
        self.device = device
        self.max_state_len = max_state_len
        self.max_opt_len = max_opt_len
        self.cpu_bf16 = cpu_bf16 and (device.type == "cpu")
        self.temp_override = temp_override or {}
        self._opt_cache: Dict[str, torch.Tensor] = {}

    def _encode_unique_options(self, options: List[str]) -> torch.Tensor:
        """Encode options using an in-memory text->embedding cache (fp32 on device)."""
        missing = [o for o in set(options) if o not in self._opt_cache]
        if missing:
            for start in range(0, len(missing), 64):
                chunk = missing[start : start + 64]
                enc = self.tok(
                    [c if c else "None" for c in chunk],
                    padding=True,
                    truncation=True,
                    max_length=self.max_opt_len,
                    return_tensors="pt",
                )
                ids = enc["input_ids"].to(self.device)
                mask = enc["attention_mask"].bool().to(self.device)
                with torch.no_grad():
                    if self.device.type == "cuda":
                        with torch.amp.autocast("cuda", dtype=torch.float16):
                            h = self.model._run_backbone_tokens(ids, mask)
                    elif self.cpu_bf16:
                        with torch.amp.autocast("cpu", dtype=torch.bfloat16):
                            h = self.model._run_backbone_tokens(ids, mask)
                    else:
                        h = self.model._run_backbone_tokens(ids, mask)
                    pooled = self.model._pool_option_tokens(h.float(), mask).cpu()
                for text, vec in zip(chunk, pooled):
                    self._opt_cache[text] = vec
        return torch.stack([self._opt_cache[o] for o in options], dim=0).unsqueeze(0).to(self.device)

    @torch.no_grad()
    def score(
        self,
        state: str,
        question: str,
        options: List[str],
        q_type: int = 0,
        include_null: bool = False,
    ) -> Tuple[List[float], List[float]]:
        """Returns (probs, raw_logits) as Python float lists."""
        sq = self.tok(
            format_state_question(state, question, q_type),
            truncation=True,
            max_length=self.max_state_len,
            return_tensors="pt",
        )
        sq_ids = sq["input_ids"].to(self.device)
        sq_mask = sq["attention_mask"].bool().to(self.device)
        opt_vecs = self._encode_unique_options(options)  # [1, K, D] fp32

        if self.device.type == "cuda":
            with torch.amp.autocast("cuda", dtype=torch.float16):
                mem, summ, fmask = self.model.encode_state_question(sq_ids, sq_mask)
                out = self.model.score_options_from_memory(
                    mem, summ, fmask, opt_vecs, include_null=include_null, q_type=q_type
                )
        elif self.cpu_bf16:
            # Backbone + loop in bf16 for ~2.5x CPU speedup; set-decision head in fp32
            with torch.amp.autocast("cpu", dtype=torch.bfloat16):
                mem, summ, fmask = self.model.encode_state_question(sq_ids, sq_mask)
            out = self.model.score_options_from_memory(
                mem.float(), summ.float(), fmask, opt_vecs.float(), include_null=include_null, q_type=q_type
            )
        else:
            mem, summ, fmask = self.model.encode_state_question(sq_ids, sq_mask)
            out = self.model.score_options_from_memory(
                mem, summ, fmask, opt_vecs, include_null=include_null, q_type=q_type
            )

        raw = out["raw_logits"][0].float().cpu()
        if q_type in self.temp_override:
            T = max(float(self.temp_override[q_type]), 1e-4)
            probs = F.softmax(raw / T, dim=-1)
        else:
            probs = out["probs"][0].float().cpu()
        return probs.tolist(), raw.tolist()


def _metrics_from_preds(rows: List[Dict[str, Any]], has_decline: bool = False) -> Dict[str, Any]:
    if not rows:
        return {"n": 0}
    max_k = max(len(r["probs"]) for r in rows)
    P = torch.zeros((len(rows), max_k), dtype=torch.float32)
    T = torch.zeros((len(rows),), dtype=torch.long)
    soft_briers: List[float] = []

    for i, r in enumerate(rows):
        p = r["probs"]
        if has_decline:
            # Put decline probability in the last slot max_k - 1
            k_ans = len(p) - 1
            P[i, :k_ans] = torch.tensor(p[:k_ans], dtype=torch.float32)
            P[i, max_k - 1] = float(p[-1])
        else:
            P[i, : len(p)] = torch.tensor(p, dtype=torch.float32)
        T[i] = int(r["target"])

        sp = r.get("soft_probs") or []
        if sp and len(sp) == (len(p) - 1 if has_decline else len(p)):
            p_ans = torch.tensor(p[: len(sp)], dtype=torch.float32)
            if has_decline:
                p_ans = p_ans / p_ans.sum().clamp(min=1e-8)
            sp_t = torch.tensor(sp, dtype=torch.float32)
            soft_briers.append(float((p_ans - sp_t).pow(2).sum().item()))

    res = aa_decision_score(P, T, has_decline=has_decline)
    res["n"] = len(rows)
    if soft_briers:
        res["soft_brier"] = round(sum(soft_briers) / len(soft_briers), 4)
        res["n_soft"] = len(soft_briers)
    if not has_decline:
        res["selective_curve"] = selective_accuracy_curve(P, T)
    return res


def _load_existing_jsonl(path: Path) -> Dict[str, Dict[str, Any]]:
    done: Dict[str, Dict[str, Any]] = {}
    if path.exists():
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                    done[str(obj["uid"])] = obj
                except Exception:
                    continue
    return done


def run_benchmark(
    name: str,
    records: List[Dict[str, Any]],
    scorer: CachedZenuScorer,
    out_dir: Path,
    include_null: bool = False,
    run_perm_sym: bool = False,
) -> Dict[str, Any]:
    tag = f"{name}{'_decline' if include_null else ''}"
    pred_path = out_dir / f"preds_{tag}.jsonl"
    done = _load_existing_jsonl(pred_path)
    t0 = time.time()

    if len(done) < len(records):
        print(f"[{tag}] Scoring {len(records) - len(done):,} remaining / {len(records):,} total rows...", flush=True)
        with pred_path.open("a", encoding="utf-8") as f:
            for idx, rec in enumerate(records):
                uid = f"{idx}:{rec['id']}"
                if uid in done:
                    continue
                probs, raw = scorer.score(
                    rec["state"], rec["question"], rec["options"],
                    q_type=rec["q_type"], include_null=include_null,
                )
                entry = {
                    "uid": uid,
                    "id": rec["id"],
                    "q_type": rec["q_type"],
                    "k": len(rec["options"]),
                    "target": rec["target"],
                    "soft_probs": rec.get("soft_probs", []),
                    "probs": [round(x, 6) for x in probs],
                    "raw_logits": [round(x, 5) for x in raw],
                    "meta": rec.get("meta", {}),
                }
                f.write(json.dumps(entry, ensure_ascii=False) + "\n")
                done[uid] = entry
                if len(done) % 200 == 0:
                    f.flush()
                    elapsed = time.time() - t0
                    print(f"  [{tag}] {len(done)}/{len(records)} ({elapsed:.1f}s)", flush=True)
    else:
        print(f"[{tag}] Loaded all {len(done):,} cached predictions from {pred_path.name}.", flush=True)

    ordered = [done[f"{i}:{r['id']}"] for i, r in enumerate(records) if f"{i}:{r['id']}" in done]
    summary: Dict[str, Any] = {"overall": _metrics_from_preds(ordered, has_decline=include_null)}

    # Breakdowns
    qtype_names = {0: "choice", 1: "yesno", 2: "score"}
    by_qt = defaultdict(list)
    by_k = defaultdict(list)
    for r in ordered:
        by_qt[qtype_names.get(r["q_type"], str(r["q_type"]))].append(r)
        k = r["k"]
        kb = "K=2" if k == 2 else ("K=3-5" if k <= 5 else "K=6+")
        by_k[kb].append(r)
    summary["by_qtype"] = {k: _metrics_from_preds(v, has_decline=include_null) for k, v in sorted(by_qt.items())}
    summary["by_k"] = {k: _metrics_from_preds(v, has_decline=include_null) for k, v in sorted(by_k.items())}

    # Benchmark-specific slices
    if name == "opendecisions":
        for field in ("language", "family", "tier"):
            groups = defaultdict(list)
            for r in ordered:
                groups[str(r["meta"].get(field, "unknown"))].append(r)
            summary[f"by_{field}"] = {
                k: _metrics_from_preds(v, has_decline=include_null)
                for k, v in sorted(groups.items(), key=lambda kv: -len(kv[1]))
            }
        # Explicit English-only headline
        en_rows = [r for r in ordered if str(r["meta"].get("language", "")).lower().startswith("en")]
        if en_rows:
            summary["english_only"] = _metrics_from_preds(en_rows, has_decline=include_null)

    elif name == "evalsafe":
        by_kind = defaultdict(list)
        for r in ordered:
            by_kind[str(r["meta"].get("kind", "unknown"))].append(r)
        summary["by_kind"] = {k: _metrics_from_preds(v, has_decline=include_null) for k, v in sorted(by_kind.items())}

    elif name.startswith("when2call"):
        by_cls = defaultdict(list)
        for r in ordered:
            by_cls[str(r["meta"].get("correct_answer", r["target"]))].append(r)
        summary["by_class"] = {k: _metrics_from_preds(v, has_decline=include_null) for k, v in sorted(by_cls.items())}

    # Optional 3x permutation symmetry check (100 multi-option items)
    if run_perm_sym and not include_null:
        rng = random.Random(42)
        sym_forms = []
        for rec in records:
            if len(sym_forms) >= 100:
                break
            if len(rec["options"]) < 3:
                continue
            p0, _ = scorer.score(rec["state"], rec["question"], rec["options"], q_type=rec["q_type"])
            forms = [p0]
            for _ in range(2):
                perm = list(range(len(rec["options"])))
                rng.shuffle(perm)
                inv = [0] * len(perm)
                for pos, orig in enumerate(perm):
                    inv[orig] = pos
                p_perm, _ = scorer.score(
                    rec["state"], rec["question"], [rec["options"][j] for j in perm], q_type=rec["q_type"]
                )
                forms.append([p_perm[inv[j]] for j in range(len(perm))])
            sym_forms.append(forms)
        if sym_forms:
            summary["permutation_symmetry"] = aa_symmetry_score(sym_forms)

    return summary


def run_unseen_negation_probe(
    val_dataset_path: str,
    scorer: CachedZenuScorer,
    out_dir: Path,
    max_per_source: int = 120,
) -> Dict[str, Any]:
    """
    Evaluate negation complementarity STRICTLY on HELD_OUT_NEG_FAMILIES
    (phrasings never seen during Stage 2/3 training!).
    """
    p = Path(val_dataset_path)
    if p.is_file() and p.suffix == ".parquet":
        ds = load_dataset("parquet", data_files=str(p), split="train")
    elif p.exists():
        ds_obj = load_from_disk(str(p))
        ds = ds_obj["validation"] if "validation" in ds_obj else ds_obj
    else:
        ds_obj = load_dataset(val_dataset_path)
        ds = ds_obj["validation"] if "validation" in ds_obj else ds_obj

    rng = random.Random(2026)
    by_src: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for row in ds:
        ok, no_idx, yes_idx = is_standard_yesno_options(row.get("options") or [])
        tgt = int(row.get("target", -1))
        if not ok or tgt not in (0, 1):
            continue
        by_src[str(row.get("source", "unknown"))].append(dict(row))

    probe_items: List[Tuple[str, Dict[str, Any], str]] = []
    for src, rows in sorted(by_src.items()):
        rng.shuffle(rows)
        for i, r in enumerate(rows[:max_per_source]):
            fam = HELD_OUT_NEG_FAMILIES[i % len(HELD_OUT_NEG_FAMILIES)]
            probe_items.append((src, r, fam))

    if not probe_items:
        return {"error": "No standard Yes/No rows found in validation dataset"}

    print(f"[unseen_negation] Scoring {len(probe_items)} Yes/No rows across {len(HELD_OUT_NEG_FAMILIES)} UNSEEN phrasing families...", flush=True)
    results = []
    for src, r, fam in probe_items:
        ok, no_idx, yes_idx = is_standard_yesno_options(r["options"])
        p_orig, _ = scorer.score(r["state"], r["question"], r["options"], q_type=1)
        q_neg = negate_question(r["question"], fam)
        p_neg, _ = scorer.score(r["state"], q_neg, r["options"], q_type=1)

        pred_orig = 1 if p_orig[yes_idx] >= p_orig[no_idx] else 0
        pred_neg = 1 if p_neg[yes_idx] >= p_neg[no_idx] else 0
        gold_yes = 1 if int(r["target"]) == yes_idx else 0
        comp_err = abs(p_orig[yes_idx] + p_neg[yes_idx] - 1.0)
        results.append({
            "source": src,
            "family": fam,
            "orig_correct": int(pred_orig == gold_yes),
            "neg_correct": int(pred_neg == (1 - gold_yes)),
            "flipped": int(pred_orig != pred_neg),
            "both_correct": int(pred_orig == gold_yes and pred_neg == (1 - gold_yes)),
            "comp_err": comp_err,
        })

    def agg(items: List[Dict[str, Any]]) -> Dict[str, Any]:
        n = len(items)
        if n == 0:
            return {"n": 0}
        return {
            "n": n,
            "orig_acc_pct": round(100.0 * sum(x["orig_correct"] for x in items) / n, 2),
            "neg_acc_pct": round(100.0 * sum(x["neg_correct"] for x in items) / n, 2),
            "fail_to_flip_pct": round(100.0 * sum(1 - x["flipped"] for x in items) / n, 2),
            "both_correct_pct": round(100.0 * sum(x["both_correct"] for x in items) / n, 2),
            "mean_comp_err_pp": round(100.0 * sum(x["comp_err"] for x in items) / n, 2),
        }

    by_fam = defaultdict(list)
    by_s = defaultdict(list)
    for x in results:
        by_fam[x["family"]].append(x)
        by_s[x["source"]].append(x)

    out = {
        "overall": agg(results),
        "by_unseen_family": {k: agg(v) for k, v in sorted(by_fam.items())},
        "by_source": {k: agg(v) for k, v in sorted(by_s.items())},
    }
    (out_dir / "unseen_negation_probe.json").write_text(json.dumps(out, indent=2))
    return out


def main():
    ap = argparse.ArgumentParser(description="Zero-GPU External OOD Benchmark Evaluator for Zenu")
    ap.add_argument("--model_dir", type=str, required=True, help="Local checkpoint dir or HF repo id")
    ap.add_argument("--output_dir", type=str, default="./eval_ood_out")
    ap.add_argument(
        "--benchmarks",
        nargs="+",
        default=["opendecisions", "evalsafe", "when2call_mcq"],
        choices=["opendecisions", "evalsafe", "when2call_mcq", "when2call_judge"],
    )
    ap.add_argument("--val_dataset", type=str, default="", help="Optional Stage 0 corpus path/parquet for unseen-phrasing negation probe")
    ap.add_argument("--max_items", type=int, default=0, help="0 = full benchmark; >0 caps each benchmark for quick test")
    ap.add_argument("--max_state_len", type=int, default=1536)
    ap.add_argument("--evalsafe_max_len", type=int, default=2560, help="EvalSafe-O*NET reports average ~10K chars (~2,300 tok)")
    ap.add_argument("--also_eval_decline", action="store_true", help="Also run each benchmark with include_null=True")
    ap.add_argument("--no_cpu_bf16", action="store_true", help="Disable CPU bf16 autocast (run strict fp32)")
    ap.add_argument("--temp_override", type=float, default=0.0, help="Optional global temperature override (e.g. 1.26)")
    args = ap.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    mpath = Path(args.model_dir)
    if not mpath.exists():
        mpath = Path(snapshot_download(repo_id=args.model_dir, local_dir=str(out_dir / "_model_cache")))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        # Avoid KVM/OpenMP oversubscription stalls
        torch.set_num_threads(min(os.cpu_count() or 2, 4))

    model = ZenuEttin.load_zenu(mpath, map_location="cpu")
    tokenizer = AutoTokenizer.from_pretrained(str(mpath))
    temp_map = {0: args.temp_override, 1: args.temp_override, 2: args.temp_override} if args.temp_override > 0 else {}

    scorer = CachedZenuScorer(
        model, tokenizer, device,
        max_state_len=args.max_state_len,
        cpu_bf16=(not args.no_cpu_bf16),
        temp_override=temp_map,
    )

    report: Dict[str, Any] = {
        "model_dir": str(args.model_dir),
        "device": str(device),
        "cpu_bf16": scorer.cpu_bf16,
        "max_state_len": args.max_state_len,
        "evalsafe_max_len": args.evalsafe_max_len,
        "model_temps": [round(float(t), 4) for t in model.log_temps.exp().tolist()],
        "temp_override": args.temp_override if args.temp_override > 0 else None,
        "benchmarks": {},
    }

    for bm in args.benchmarks:
        records: List[Dict[str, Any]] = []
        if bm == "opendecisions":
            ds = load_dataset("jgeuter/OpenDecisions", "default", split="test")
            for row in ds:
                rec = parse_opendecisions_row(row)
                if rec is not None:
                    records.append(rec)
        elif bm == "evalsafe":
            ds = load_dataset("typesafeAI/evalsafe-onet", "questions", split="test")
            for row in ds:
                rec = parse_evalsafe_onet_row(row)
                if rec is not None:
                    records.append(rec)
        elif bm == "when2call_mcq":
            ds = load_dataset("nvidia/When2Call", "test", split="mcq")
            for row in ds:
                rec = parse_when2call_test_row(row)
                if rec is not None:
                    records.append(rec)
        elif bm == "when2call_judge":
            ds = load_dataset("nvidia/When2Call", "test", split="llm_judge")
            for row in ds:
                rec = parse_when2call_test_row(row)
                if rec is not None:
                    records.append(rec)

        if args.max_items > 0:
            records = records[: args.max_items]

        prev_len = scorer.max_state_len
        if bm == "evalsafe":
            scorer.max_state_len = args.evalsafe_max_len
        try:
            report["benchmarks"][bm] = run_benchmark(
                bm, records, scorer, out_dir,
                include_null=False,
                run_perm_sym=(bm == "opendecisions"),
            )
            if args.also_eval_decline:
                report["benchmarks"][f"{bm}_with_decline"] = run_benchmark(
                    bm, records, scorer, out_dir,
                    include_null=True,
                    run_perm_sym=False,
                )
        finally:
            scorer.max_state_len = prev_len

    if args.val_dataset:
        report["unseen_negation_probe"] = run_unseen_negation_probe(args.val_dataset, scorer, out_dir)

    summary_path = out_dir / "ood_eval_summary.json"
    summary_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n=== Saved full OOD report to {summary_path} ===", flush=True)
    for bm, res in report["benchmarks"].items():
        ov = res.get("overall", {})
        extra = ""
        if "english_only" in res:
            en = res["english_only"]
            extra = f" | EN-only={en.get('decision_score')} (n={en.get('n')})"
        print(
            f"  {bm:22s}: DS={ov.get('decision_score')} | Acc={ov.get('accuracy_pct')}% | "
            f"Brier={ov.get('brier')} | ECE={ov.get('ece_pct')}% | n={ov.get('n')}{extra}",
            flush=True,
        )
    if "unseen_negation_probe" in report:
        un = report["unseen_negation_probe"].get("overall", {})
        print(
            f"  {'unseen_negation':22s}: orig={un.get('orig_acc_pct')}% | neg={un.get('neg_acc_pct')}% | "
            f"fail_to_flip={un.get('fail_to_flip_pct')}% | both_ok={un.get('both_correct_pct')}% | "
            f"comp_err={un.get('mean_comp_err_pp')}pp",
            flush=True,
        )


if __name__ == "__main__":
    main()

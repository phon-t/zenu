"""
Stage 4 — Model Souping (Optional) + Per-Type Temperature Calibration (CPU-Ready, Zero GPU Required).

Supports BOTH:
  - Single-checkpoint post-hoc calibration (e.g., Stage 3 final -> fits Choice/YesNo/Score T >= 1.0)
  - Multi-checkpoint Model Souping (e.g., seed42 + seed101 averaged in float32, then calibrated)

Uses fast CPU bf16 autocast + fp32 head when run without a GPU, accepts local parquet directories,
HuggingFace save_to_disk directories, or HF repos, verifies before-vs-after ECE/Brier/Decision Score
on validation, and defaults HF uploads to private=True.

Usage (CPU, 0 GPU hours):
  python scripts/04_soup_and_calibrate.py \
      --checkpoints ~/workspace/zenu/stage3/checkpoint-final \
      --dataset_repo ~/workspace/zenu/corpus \
      --output_dir ~/workspace/zenu/release/zenu-v1-calibrated
"""

from __future__ import annotations

import argparse
import shutil
import copy
import json
import os
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import load_dataset, load_from_disk
from huggingface_hub import HfApi, snapshot_download
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from zenu import ZenuEttin, aa_decision_score
from zenu.data_utils import DecisionCollator, UnifiedDecisionDataset


def resolve_ckpt(path_or_repo: str, cache_dir: Path, idx: int) -> Path:
    p = Path(path_or_repo)
    if p.exists():
        return p
    return Path(snapshot_download(repo_id=path_or_repo, local_dir=str(cache_dir / f"ckpt_{idx}")))


def load_corpus(dataset_repo: str):
    p = Path(dataset_repo)
    if p.exists() and (p / "calibration.parquet").exists():
        files = {
            k: str(p / f"{k}.parquet")
            for k in ("train", "validation", "calibration")
            if (p / f"{k}.parquet").exists()
        }
        return load_dataset("parquet", data_files=files)
    if p.exists():
        return load_from_disk(dataset_repo)
    return load_dataset(dataset_repo)


def soup_models(models: List[nn.Module], weights: List[float]) -> nn.Module:
    assert len(models) == len(weights)
    if len(models) == 1:
        return copy.deepcopy(models[0])
    w_sum = sum(weights)
    weights = [w / w_sum for w in weights]
    souped = copy.deepcopy(models[0])
    with torch.no_grad():
        for name, param in souped.named_parameters():
            acc = torch.zeros_like(param.data, dtype=torch.float32)
            for m, w in zip(models, weights):
                acc.add_(m.state_dict()[name].data.float(), alpha=w)
            param.data.copy_(acc.to(param.dtype))
    return souped


def fit_scalar_temp(
    raw_logits_list: List[torch.Tensor],
    targets_list: List[int],
    min_temp: float = 0.25,
    max_temp: float = 10.0,
    init_temp: float = 1.3,
) -> float:
    """
    Fit scalar temperature T in (min_temp, max_temp) minimizing 0.5*NLL + 0.5*Brier
    on variable-K logits.

    Uses smooth sigmoid parameterization (never hits a zero-gradient clamp boundary!)
    and explicit torch.enable_grad() so callers inside no_grad() cannot silently disable LBFGS.
    """
    import math
    from collections import defaultdict

    by_k_lgs: Dict[int, List[torch.Tensor]] = defaultdict(list)
    by_k_tgts: Dict[int, List[int]] = defaultdict(list)
    for lg, y in zip(raw_logits_list, targets_list):
        if 0 <= y < lg.shape[0]:
            by_k_lgs[int(lg.shape[0])].append(lg.detach().float())
            by_k_tgts[int(lg.shape[0])].append(int(y))

    total_n = sum(len(v) for v in by_k_tgts.values())
    if total_n == 0:
        return 1.0

    grouped = [
        (torch.stack(by_k_lgs[k], dim=0), torch.tensor(by_k_tgts[k], dtype=torch.long), k)
        for k in sorted(by_k_lgs)
    ]

    # Inverse-sigmoid initialization at init_temp strictly inside (min_temp, max_temp)
    p0 = min(max((init_temp - min_temp) / (max_temp - min_temp), 1e-4), 1.0 - 1e-4)
    u0 = math.log(p0 / (1.0 - p0))

    with torch.enable_grad():
        raw_u = nn.Parameter(torch.tensor([u0], dtype=torch.float32))
        opt = torch.optim.LBFGS([raw_u], lr=0.5, max_iter=80, line_search_fn="strong_wolfe")

        def _get_T() -> torch.Tensor:
            return min_temp + (max_temp - min_temp) * torch.sigmoid(raw_u)

        def closure():
            opt.zero_grad()
            T = _get_T()
            loss_sum = torch.zeros((), dtype=torch.float32)
            for lgs_k, ys_k, k in grouped:
                sc = lgs_k / T
                log_p = F.log_softmax(sc, dim=-1)
                p = log_p.exp()
                nll = F.nll_loss(log_p, ys_k, reduction="sum")
                oh = F.one_hot(ys_k, num_classes=k).float()
                brier = (p - oh).pow(2).sum()
                loss_sum = loss_sum + 0.5 * nll + 0.5 * brier
            loss = loss_sum / float(total_n)
            loss.backward()
            return loss

        opt.step(closure)
        return float(_get_T().detach().item())


@torch.no_grad()
def collect_raw_logits(
    model: ZenuEttin,
    split_ds,
    collator: DecisionCollator,
    device: torch.device,
    cpu_bf16: bool = True,
    batch_size: int = 16,
) -> Tuple[Dict[int, List[torch.Tensor]], Dict[int, List[int]]]:
    by_type_logits: Dict[int, List[torch.Tensor]] = {0: [], 1: [], 2: []}
    by_type_targets: Dict[int, List[int]] = {0: [], 1: [], 2: []}

    loader = DataLoader(
        UnifiedDecisionDataset(split_ds, shuffle_options=False),
        batch_size=batch_size, shuffle=False, collate_fn=collator,
    )
    for batch in loader:
        sq_ids = batch["state_q_ids"].to(device)
        sq_mask = batch["state_q_mask"].to(device)
        opt_ids = batch["option_ids"].to(device)
        opt_tmask = batch["option_tok_mask"].to(device)
        opt_vmask = batch["option_valid_mask"].to(device)
        q_types = batch["q_types"].to(device)

        if device.type == "cuda":
            with torch.amp.autocast("cuda", dtype=torch.float16):
                out = model(
                    sq_ids, opt_ids,
                    state_q_mask=sq_mask, option_tok_mask=opt_tmask,
                    option_valid_mask=opt_vmask, include_null=False, q_type=q_types,
                )
        elif cpu_bf16:
            with torch.amp.autocast("cpu", dtype=torch.bfloat16):
                mem, summ, fmask = model.encode_state_question(sq_ids, sq_mask)
                ov = model.encode_options(opt_ids, opt_tmask)
            out = model.score_options_from_memory(
                mem.float(), summ.float(), fmask, ov.float(),
                option_valid_mask=opt_vmask, include_null=False, q_type=q_types,
            )
        else:
            out = model(
                sq_ids, opt_ids,
                state_q_mask=sq_mask, option_tok_mask=opt_tmask,
                option_valid_mask=opt_vmask, include_null=False, q_type=q_types,
            )

        raw = out["raw_logits"].float().cpu()
        vm = batch["option_valid_mask"]
        tgts = batch["targets"]
        qts = batch["q_types"]
        for i in range(raw.shape[0]):
            k_i = int(vm[i].sum().item())
            t_i = int(tgts[i].item())
            qt = int(qts[i].item())
            if qt in by_type_logits and 0 <= t_i < k_i:
                by_type_logits[qt].append(raw[i, :k_i])
                by_type_targets[qt].append(t_i)
    return by_type_logits, by_type_targets


def eval_logits_with_temps(
    by_type_logits: Dict[int, List[torch.Tensor]],
    by_type_targets: Dict[int, List[int]],
    temps: Dict[int, float],
) -> Dict[str, Dict[str, float]]:
    qnames = {0: "choice", 1: "yesno", 2: "score"}
    all_p, all_t = [], []
    out: Dict[str, Dict[str, float]] = {}
    for qt in (0, 1, 2):
        lgs = by_type_logits[qt]
        tgs = by_type_targets[qt]
        if not lgs:
            continue
        T = temps.get(qt, 1.0)
        max_k = max(lg.shape[0] for lg in lgs)
        P = torch.zeros((len(lgs), max_k), dtype=torch.float32)
        for i, lg in enumerate(lgs):
            P[i, : lg.shape[0]] = F.softmax(lg / T, dim=-1)
        Y = torch.tensor(tgs, dtype=torch.long)
        out[qnames[qt]] = aa_decision_score(P, Y, has_decline=False)
        out[qnames[qt]]["n"] = len(tgs)
        # Pad to 17 for global aggregate
        P17 = torch.zeros((len(lgs), 17), dtype=torch.float32)
        P17[:, :max_k] = P
        all_p.append(P17)
        all_t.append(Y)
    if all_p:
        out["overall"] = aa_decision_score(torch.cat(all_p, dim=0), torch.cat(all_t, dim=0), has_decline=False)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoints", nargs="+", required=True)
    ap.add_argument("--weights", nargs="+", type=float, default=None)
    ap.add_argument("--dataset_repo", type=str, required=True)
    ap.add_argument("--output_dir", type=str, default="./release/zenu-final")
    ap.add_argument("--push_hf_repo", type=str, default="")
    ap.add_argument("--public", action="store_true", help="Make HF repo public (default: private)")
    ap.add_argument("--max_cal_samples", type=int, default=5001)
    ap.add_argument("--max_val_samples", type=int, default=5000)
    ap.add_argument("--max_state_len", type=int, default=1536)
    ap.add_argument("--no_cpu_bf16", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = out_dir / "_soup_cache"

    ckpt_dirs = [resolve_ckpt(c, cache_dir, i) for i, c in enumerate(args.checkpoints)]
    models = [ZenuEttin.load_zenu(d, map_location="cpu") for d in ckpt_dirs]
    weights = args.weights if args.weights else [1.0 / len(models)] * len(models)

    print(f"Souping {len(models)} checkpoint(s) with weights {weights} ...", flush=True)
    souped = soup_models(models, weights)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        torch.set_num_threads(min(os.cpu_count() or 2, 4))
    souped = souped.to(device).eval()
    cpu_bf16 = (device.type == "cpu") and (not args.no_cpu_bf16)

    tokenizer = AutoTokenizer.from_pretrained(str(ckpt_dirs[0]))
    ds_dict = load_corpus(args.dataset_repo)
    cal_split = ds_dict["calibration"] if "calibration" in ds_dict else ds_dict["validation"]
    cal_split = cal_split.select(range(min(len(cal_split), args.max_cal_samples)))
    collator = DecisionCollator(tokenizer, max_state_len=args.max_state_len, max_opt_len=64)

    print(f"Collecting calibration logits on {len(cal_split):,} rows (device={device}, cpu_bf16={cpu_bf16})...", flush=True)
    cal_logits, cal_targets = collect_raw_logits(souped, cal_split, collator, device, cpu_bf16=cpu_bf16)

    old_temps = {qt: float(souped.log_temps.data[qt].exp().item()) for qt in (0, 1, 2)}
    fitted_by_id: Dict[int, float] = {}
    fitted: Dict[str, float] = {}
    for qt, label in [(0, "choice"), (1, "yesno"), (2, "score")]:
        T = fit_scalar_temp(cal_logits[qt], cal_targets[qt], min_temp=0.25, max_temp=10.0, init_temp=1.3)
        with torch.no_grad():
            souped.log_temps.data[qt] = float(torch.log(torch.tensor(T)).item())
        fitted_by_id[qt] = T
        fitted[label] = round(T, 4)

    print(f"Fitted per-type calibration temperatures ([0.25, 10.0]): {json.dumps(fitted)}", flush=True)

    # Verify before-vs-after on validation split if available
    cal_report: Dict[str, object] = {"fitted_temps": fitted, "previous_temps": {k: round(v, 4) for k, v in old_temps.items()}}
    if "validation" in ds_dict and args.max_val_samples > 0:
        val_split = ds_dict["validation"].select(range(min(len(ds_dict["validation"]), args.max_val_samples)))
        print(f"Verifying before-vs-after calibration on {len(val_split):,} validation rows...", flush=True)
        val_logits, val_targets = collect_raw_logits(souped, val_split, collator, device, cpu_bf16=cpu_bf16)
        cal_report["val_before"] = eval_logits_with_temps(val_logits, val_targets, old_temps)
        cal_report["val_after"] = eval_logits_with_temps(val_logits, val_targets, fitted_by_id)
        print("Validation BEFORE:", json.dumps(cal_report["val_before"].get("overall", {})), flush=True)
        print("Validation AFTER :", json.dumps(cal_report["val_after"].get("overall", {})), flush=True)

    (out_dir / "calibration_report.json").write_text(json.dumps(cal_report, indent=2), encoding="utf-8")
    souped.save_zenu(out_dir, extra_meta={"souped_from": args.checkpoints, "fitted_temps": fitted})
    tokenizer.save_pretrained(str(out_dir))

    if args.push_hf_repo:
        api = HfApi()
        want_private = not args.public
        _cache = out_dir / "_soup_cache"
        if _cache.exists():
            shutil.rmtree(_cache)
            print(f"Removed {_cache} before HF upload", flush=True)
        api.create_repo(repo_id=args.push_hf_repo, exist_ok=True, repo_type="model", private=want_private)
        info_pre = api.repo_info(repo_id=args.push_hf_repo, repo_type="model")
        if want_private and not info_pre.private:
            raise RuntimeError(f"Refusing upload: HF repo {args.push_hf_repo} is NOT private!")
        api.upload_folder(
            folder_path=str(out_dir),
            repo_id=args.push_hf_repo,
            repo_type="model",
            commit_message=f"Stage 4 Calibrated release (temps={fitted})",
        )
        info_post = api.repo_info(repo_id=args.push_hf_repo, repo_type="model")
        if want_private and not info_post.private:
            raise RuntimeError(f"Post-upload check failed: {args.push_hf_repo} is NOT private!")
        print(f"Pushed release to https://huggingface.co/{args.push_hf_repo} (verified private={info_post.private})", flush=True)


if __name__ == "__main__":
    main()

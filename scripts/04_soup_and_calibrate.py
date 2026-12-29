"""
Stage 4 — Model Souping (Convex Weight Averaging) + Per-Type Temperature Calibration.

Combines 2-3 checkpoints (e.g., independent Stage 3 seeds or Stage 2 + Stage 3 checkpoints)
in float32 weight space, fits per-question-type temperatures (Choice, Yes/No, Score;
clamped T >= 1.0 to prevent over-sharpening per 'Releasing the Inner Jev'), and pushes
the final production release weights to HuggingFace Hub!

Usage:
  python scripts/04_soup_and_calibrate.py \
      --checkpoints YOUR_HF_USER/zenu-s3-seed42 YOUR_HF_USER/zenu-s3-seed101 \
      --weights 0.5 0.5 \
      --dataset_repo YOUR_HF_USER/zenu-corpus-v1 \
      --output_dir ./release/zenu-ettin85m-v1 \
      --push_hf_repo YOUR_HF_USER/zenu-ettin85m-v1
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path
from typing import List

import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import load_dataset, load_from_disk
from huggingface_hub import HfApi, snapshot_download
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from zenu import ZenuEttin
from zenu.data_utils import DecisionCollator, UnifiedDecisionDataset


def resolve_ckpt(path_or_repo: str, cache_dir: Path, idx: int) -> Path:
    p = Path(path_or_repo)
    if p.exists():
        return p
    return Path(snapshot_download(repo_id=path_or_repo, local_dir=str(cache_dir / f"ckpt_{idx}")))


def soup_models(models: List[nn.Module], weights: List[float]) -> nn.Module:
    assert len(models) == len(weights)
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


def fit_scalar_temp(raw_logits_list: List[torch.Tensor], targets_list: List[int], min_temp: float = 1.0) -> float:
    """Fit temperature T >= min_temp minimizing 0.5*NLL + 0.5*Brier on variable-K logits."""
    if not raw_logits_list:
        return 1.0
    log_t = nn.Parameter(torch.zeros(1))
    opt = torch.optim.LBFGS([log_t], lr=0.1, max_iter=80)

    def closure():
        opt.zero_grad()
        T = torch.exp(log_t).clamp(min=min_temp, max=10.0)
        losses = []
        for lg, y in zip(raw_logits_list, targets_list):
            if y < 0 or y >= lg.shape[0]:
                continue
            sc = lg / T
            p = F.softmax(sc, dim=-1)
            oh = F.one_hot(torch.tensor(y), num_classes=lg.shape[0]).float()
            nll = -F.log_softmax(sc, dim=-1)[y]
            brier = (p - oh).pow(2).sum()
            losses.append(0.5 * nll + 0.5 * brier)
        loss = torch.stack(losses).mean() if losses else (log_t * 0.0).sum()
        loss.backward()
        return loss

    opt.step(closure)
    return float(torch.exp(log_t).clamp(min=min_temp, max=10.0).item())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoints", nargs="+", required=True)
    ap.add_argument("--weights", nargs="+", type=float, default=None)
    ap.add_argument("--dataset_repo", type=str, required=True)
    ap.add_argument("--output_dir", type=str, default="./release/zenu-final")
    ap.add_argument("--push_hf_repo", type=str, default="")
    ap.add_argument("--max_cal_samples", type=int, default=4000)
    args = ap.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = out_dir / "_soup_cache"

    ckpt_dirs = [resolve_ckpt(c, cache_dir, i) for i, c in enumerate(args.checkpoints)]
    models = [ZenuEttin.load_zenu(d, map_location="cpu") for d in ckpt_dirs]
    weights = args.weights if args.weights else [1.0 / len(models)] * len(models)

    print(f"Souping {len(models)} checkpoints with weights {weights} ...", flush=True)
    souped = soup_models(models, weights)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    souped = souped.to(device).eval()

    tokenizer = AutoTokenizer.from_pretrained(str(ckpt_dirs[0]))
    ds_dict = load_from_disk(args.dataset_repo) if Path(args.dataset_repo).exists() else load_dataset(args.dataset_repo)
    cal_split = ds_dict["calibration"] if "calibration" in ds_dict else ds_dict["validation"]
    cal_split = cal_split.select(range(min(len(cal_split), args.max_cal_samples)))

    # Collect raw logits per question type (0=choice, 1=yesno, 2=score)
    by_type_logits = {0: [], 1: [], 2: []}
    by_type_targets = {0: [], 1: [], 2: []}
    collator = DecisionCollator(tokenizer, max_state_len=1024, max_opt_len=64)

    with torch.no_grad():
        for qt in (0, 1, 2):
            sub_idx = [i for i, r in enumerate(cal_split) if int(r.get("q_type", 0)) == qt]
            if not sub_idx:
                continue
            loader = DataLoader(
                UnifiedDecisionDataset(cal_split.select(sub_idx), shuffle_options=False),
                batch_size=16, shuffle=False, collate_fn=collator,
            )
            for batch in loader:
                out = souped(
                    batch["state_q_ids"].to(device),
                    batch["option_ids"].to(device),
                    state_q_mask=batch["state_q_mask"].to(device),
                    option_tok_mask=batch["option_tok_mask"].to(device),
                    option_valid_mask=batch["option_valid_mask"].to(device),
                    include_null=False,
                    q_type=qt,
                )
                raw = out["raw_logits"].float().cpu()
                vm = batch["option_valid_mask"]
                tgts = batch["targets"]
                for i in range(raw.shape[0]):
                    k_i = int(vm[i].sum().item())
                    t_i = int(tgts[i].item())
                    if 0 <= t_i < k_i:
                        by_type_logits[qt].append(raw[i, :k_i])
                        by_type_targets[qt].append(t_i)

    fitted = {}
    with torch.no_grad():
        for qt, label in [(0, "choice"), (1, "yesno"), (2, "score")]:
            T = fit_scalar_temp(by_type_logits[qt], by_type_targets[qt], min_temp=1.0)
            souped.log_temps.data[qt] = float(torch.log(torch.tensor(T)).item())
            fitted[label] = round(T, 4)

    print(f"Fitted per-type calibration temperatures (T >= 1.0): {json.dumps(fitted)}", flush=True)
    souped.save_zenu(out_dir, extra_meta={"souped_from": args.checkpoints, "fitted_temps": fitted})
    tokenizer.save_pretrained(str(out_dir))

    if args.push_hf_repo:
        api = HfApi()
        api.create_repo(repo_id=args.push_hf_repo, exist_ok=True, repo_type="model")
        api.upload_folder(
            folder_path=str(out_dir),
            repo_id=args.push_hf_repo,
            repo_type="model",
            commit_message=f"Stage 4 Souped & Calibrated release (temps={fitted})",
        )
        print(f"Pushed final release to https://huggingface.co/{args.push_hf_repo}", flush=True)


if __name__ == "__main__":
    main()

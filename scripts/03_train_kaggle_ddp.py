"""
Production Kaggle 2x T4 DDP Trainer for Zenu-Ettin85M / Zenu-60M / 95M.

Built specifically for Kaggle Free 2x T4 (16GB VRAM each, sm_75 Turing, 12h max session):
  - Multi-GPU DDP via `torchrun --nproc_per_node=2 scripts/03_train_kaggle_ddp.py ...`
  - Strict FP16 mixed precision (`torch.amp.autocast('cuda', dtype=torch.float16)`) + GradScaler
    (NEVER uses BF16 on T4!).
  - Supports all 3 staged training phases (verified critical in our ablations!):
      * `--stage 1`: Broad Skew-KL + CE Distillation (learn accuracy & multi-hop routing first!)
      * `--stage 2`: Symmetry & Negation Consistency Post-Training (JSD + Negation + mild Brier)
      * `--stage 3`: Student-Aware Abstention Relabeling + Proper Brier Calibration (protects 50.0 AA floor!)
  - Auto-saves & pushes checkpoints to HuggingFace Hub every `--save_every_steps` AND
    gracefully exits + uploads at `--max_hours` (default 11.2h) before Kaggle's 12h kill!
  - Seamless `--resume_from_hf YOUR_HF_USER/zenu-ettin85m-ckpt` across sessions.

Example Kaggle 2x T4 launch command:
  torchrun --nproc_per_node=2 scripts/03_train_kaggle_ddp.py \
      --arch ettin85m \
      --stage 1 \
      --dataset_repo YOUR_HF_USER/zenu-corpus-v1 \
      --hf_repo_id YOUR_HF_USER/zenu-ettin85m-stage1 \
      --epochs 2 \
      --batch_size 8 \
      --grad_accum 4 \
      --max_state_len 1024 \
      --lr_backbone 3e-5 \
      --lr_head 1.5e-4 \
      --max_hours 11.2
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from datasets import load_dataset, load_from_disk
from huggingface_hub import HfApi, snapshot_download
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from zenu import (
    ZenuEttin,
    ZenuScratch,
    aa_decision_score,
    build_model,
    decision_native_loss,
)
from zenu.data_utils import DecisionCollator, UnifiedDecisionDataset


def setup_ddp():
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        rank = int(os.environ["RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        local_rank = int(os.environ["LOCAL_RANK"])
        torch.cuda.set_device(local_rank)
        dist.init_process_group("nccl")
        return rank, world_size, local_rank, torch.device(f"cuda:{local_rank}")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return 0, 1, 0, device


def ddp_barrier():
    """All ranks wait here; rank0-only eval/save must be bracketed by this
    so other ranks cannot race into the next DDP forward (NCCL desync)."""
    if dist.is_initialized():
        dist.barrier()


def cleanup_ddp():
    if dist.is_initialized():
        dist.destroy_process_group()


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def upload_checkpoint_to_hf(local_dir: Path, hf_repo_id: str, commit_msg: str, private: bool = True):
    if not hf_repo_id:
        return
    try:
        api = HfApi()
        api.create_repo(repo_id=hf_repo_id, exist_ok=True, repo_type="model", private=private)
        api.upload_folder(
            folder_path=str(local_dir),
            repo_id=hf_repo_id,
            repo_type="model",
            commit_message=commit_msg,
        )
        print(f"[HF-SYNC] Uploaded {local_dir} -> https://huggingface.co/{hf_repo_id} (private={private})", flush=True)
    except Exception as e:
        print(f"[HF-SYNC WARN] Upload failed (will retry next checkpoint): {e}", flush=True)


@torch.no_grad()
def student_aware_abstention_targets(
    model_raw,
    batch: Dict,
    device: torch.device,
    margin_threshold: float = 0.65,
) -> torch.Tensor:
    """
    Stage 3 Student-Aware Abstention target builder (FIXED: respects per-row allow_student_abstention!).

    Three clean regimes so null_option_vec wakes up WITHOUT hurting answerable scores:
      1. Explicit Decline / Unanswerable rows (g == K, e.g. SQuAD-v2 unanswerable MCQ):
           -> Strong Decline target (0.92 on slot K, 0.08 smoothed across valid options).
      2. Answerable in-context rows (allow_student_abstention == False, e.g. DecisionBank,
         contrastive SQuAD-v2 answerable MCQ, When2Call, MNLI, BoolQ, Paperclip):
           -> ZERO Decline mass! Uses original teacher soft_probs (if present) or smoothed
              gold one-hot (0.94 on gold, 0.06 on distractors, 0.00 on Decline slot K; softened fix #5).
      3. Closed-book / epistemic rows (allow_student_abstention == True and 0 <= g < K,
         e.g. MMLU auxiliary_train):
           -> Probes the student itself! If student gets it wrong -> 0.85 Decline;
              if right but low-confidence (< margin_threshold) -> 0.35 Decline;
              if right and confident -> 0.92 gold / 0.04 Decline.
    """
    model_raw.eval()
    sq_ids = batch["state_q_ids"].to(device, non_blocking=True)
    sq_mask = batch["state_q_mask"].to(device, non_blocking=True)
    opt_ids = batch["option_ids"].to(device, non_blocking=True)
    opt_tmask = batch["option_tok_mask"].to(device, non_blocking=True)
    opt_vmask = batch["option_valid_mask"].to(device, non_blocking=True)
    tgts = batch["targets"].to(device, non_blocking=True)
    orig_soft = batch["soft_probs"].to(device, non_blocking=True)
    has_soft = batch["has_soft"].to(device, non_blocking=True)
    allow_abst = batch.get(
        "allow_student_abstention",
        torch.zeros(tgts.shape[0], dtype=torch.bool),
    ).to(device, non_blocking=True)

    B = tgts.shape[0]
    K = opt_vmask.shape[1]
    new_soft = torch.zeros((B, K + 1), dtype=torch.float32, device=device)

    # Only run the student probe forward if at least one row needs closed-book probing
    needs_probe = allow_abst & (tgts >= 0) & (tgts < K)
    pred_p = torch.zeros(B, dtype=torch.float32, device=device)
    pred_idx = torch.zeros(B, dtype=torch.long, device=device)
    if needs_probe.any():
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
            out = model_raw(
                sq_ids, opt_ids,
                state_q_mask=sq_mask,
                option_tok_mask=opt_tmask,
                option_valid_mask=opt_vmask,
                include_null=True,
                q_type=batch["q_types"].to(device),
            )
        probs = out["probs"].float()  # [B, K+1]
        ans_p = probs[:, :K]
        # Renormalize answer-only probs so student confidence isn't depressed by early null mass
        ans_p = ans_p / ans_p.sum(dim=-1, keepdim=True).clamp(min=1e-7)
        pred_p, pred_idx = ans_p.max(dim=-1)

    for i in range(B):
        g = int(tgts[i].item())
        valid_k = max(int(opt_vmask[i].sum().item()), 1)

        if g == K:
            # Explicit unanswerable / Decline gold item -> strong Decline target
            new_soft[i, K] = 0.92
            new_soft[i, :valid_k] = 0.08 / valid_k
        elif not bool(allow_abst[i].item()):
            # Answerable in-context item -> NEVER push mass onto Decline!
            if bool(has_soft[i].item()) and orig_soft[i, :valid_k].sum().item() > 1e-6:
                sp = orig_soft[i, :valid_k].float()
                new_soft[i, :valid_k] = sp / sp.sum().clamp(min=1e-7)
                new_soft[i, K] = 0.0
            elif 0 <= g < valid_k:
                if valid_k == 1:
                    new_soft[i, 0] = 1.0
                else:
                    new_soft[i, :valid_k] = 0.06 / (valid_k - 1)
                    new_soft[i, g] = 0.94
                new_soft[i, K] = 0.0
            else:
                new_soft[i, K] = 0.92
                new_soft[i, :valid_k] = 0.08 / valid_k
        elif 0 <= g < valid_k:
            # Closed-book epistemic item -> Student-Aware Abstention!
            p_i = float(pred_p[i].item())
            idx_i = int(pred_idx[i].item())
            if idx_i == g and p_i >= margin_threshold:
                new_soft[i, g] = 0.92
                new_soft[i, K] = 0.04
                rem = 0.04 / max(valid_k - 1, 1)
                for k in range(valid_k):
                    if k != g:
                        new_soft[i, k] = rem
            elif idx_i == g:
                new_soft[i, g] = 0.60
                new_soft[i, K] = 0.35
                rem = 0.05 / max(valid_k - 1, 1)
                for k in range(valid_k):
                    if k != g:
                        new_soft[i, k] = rem
            else:
                new_soft[i, K] = 0.85
                new_soft[i, g] = 0.11
                rem = 0.04 / max(valid_k - 1, 1)
                for k in range(valid_k):
                    if k != g:
                        new_soft[i, k] = rem
        else:
            new_soft[i, K] = 0.92
            new_soft[i, :valid_k] = 0.08 / valid_k

    model_raw.train()
    return new_soft


@torch.no_grad()
def selection_score(val_m: Dict, stage: int) -> float:
    """Fix #4: joint best-checkpoint metric. Stage 3 must not pick a checkpoint
    from before abstention wakes, so blend with_decline_ds; penalize unseen
    negation fail-to-flip in stages >=2. Final checkpoint is always saved too."""
    ds = float(val_m.get("decision_score", 0.0))
    score = ds
    if stage >= 3 and "with_decline_ds" in val_m:
        score = 0.5 * ds + 0.5 * float(val_m["with_decline_ds"])
    if stage >= 2 and "unseen_neg_fail_to_flip_pct" in val_m:
        score -= 0.05 * float(val_m["unseen_neg_fail_to_flip_pct"])
    return score


@torch.no_grad()
def evaluate_val(
    model_raw,
    val_loader,
    device: torch.device,
    max_batches: int = 160,
    eval_with_decline: bool = False,
    unseen_neg_loader=None,
) -> Dict[str, float]:
    model_raw.eval()
    all_probs, all_tgts = [], []
    all_probs_dec, all_tgts_dec = [], []
    null_probs_sum = 0.0
    null_count = 0

    for i, batch in enumerate(val_loader):
        if i >= max_batches:
            break
        sq_ids = batch["state_q_ids"].to(device, non_blocking=True)
        sq_mask = batch["state_q_mask"].to(device, non_blocking=True)
        opt_ids = batch["option_ids"].to(device, non_blocking=True)
        opt_tmask = batch["option_tok_mask"].to(device, non_blocking=True)
        opt_vmask = batch["option_valid_mask"].to(device, non_blocking=True)
        tgts = batch["targets"]
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
            out = model_raw(
                sq_ids, opt_ids,
                state_q_mask=sq_mask,
                option_tok_mask=opt_tmask,
                option_valid_mask=opt_vmask,
                include_null=False,
                q_type=batch["q_types"].to(device),
            )
        probs = out["probs"].float().cpu()
        valid = tgts >= 0
        if valid.any():
            B_v, K_v = probs[valid].shape
            padded = torch.zeros((B_v, 17), dtype=torch.float32)
            padded[:, :K_v] = probs[valid]
            all_probs.append(padded)
            all_tgts.append(tgts[valid])

        if eval_with_decline:
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
                out_d = model_raw(
                    sq_ids, opt_ids,
                    state_q_mask=sq_mask,
                    option_tok_mask=opt_tmask,
                    option_valid_mask=opt_vmask,
                    include_null=True,
                    q_type=batch["q_types"].to(device),
                )
            pd = out_d["probs"].float().cpu()
            null_probs_sum += float(pd[:, -1].sum().item())
            null_count += int(pd.shape[0])
            if valid.any():
                pv = pd[valid]
                B_v, K_v = pv.shape
                padded_d = torch.zeros((B_v, 17), dtype=torch.float32)
                padded_d[:, : K_v - 1] = pv[:, : K_v - 1]
                padded_d[:, 16] = pv[:, -1]
                all_probs_dec.append(padded_d)
                all_tgts_dec.append(tgts[valid])

    if not all_probs:
        res = {"decision_score": 0.0, "accuracy_pct": 0.0, "ece_pct": 0.0, "brier": 1.0}
    else:
        res = aa_decision_score(torch.cat(all_probs, dim=0), torch.cat(all_tgts, dim=0), has_decline=False)

    if eval_with_decline and all_probs_dec:
        dec_m = aa_decision_score(torch.cat(all_probs_dec, dim=0), torch.cat(all_tgts_dec, dim=0), has_decline=True)
        res["with_decline_ds"] = dec_m["decision_score"]
        res["with_decline_abst_pct"] = dec_m["abstention_rate_pct"]
        res["mean_null_prob_pct"] = round(100.0 * null_probs_sum / max(null_count, 1), 2)

    # Optional unseen-phrasing negation check during Stage 2/3
    if unseen_neg_loader is not None:
        n_tot, n_fail, n_both = 0, 0, 0
        comp_sum = 0.0
        for batch in unseen_neg_loader:
            if "alt_batch" not in batch:
                continue
            ab = batch["alt_batch"]
            alt_idx = batch["alt_indices"].to(device)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
                o1 = model_raw(
                    batch["state_q_ids"].to(device), batch["option_ids"].to(device),
                    state_q_mask=batch["state_q_mask"].to(device),
                    option_tok_mask=batch["option_tok_mask"].to(device),
                    option_valid_mask=batch["option_valid_mask"].to(device),
                    include_null=False, q_type=batch["q_types"].to(device),
                )
                o2 = model_raw(
                    ab["state_q_ids"].to(device), ab["option_ids"].to(device),
                    state_q_mask=ab["state_q_mask"].to(device),
                    option_tok_mask=ab["option_tok_mask"].to(device),
                    option_valid_mask=ab["option_valid_mask"].to(device),
                    include_null=False, q_type=batch["alt_q_types"].to(device),
                )
            p1 = F.softmax(o1["logits"][alt_idx, :2].float(), dim=-1).cpu()
            p2 = F.softmax(o2["logits"][:, :2].float(), dim=-1).cpu()
            tg = batch["targets"][batch["alt_indices"]].cpu()
            for j in range(p1.shape[0]):
                y = int(tg[j].item())
                if y not in (0, 1):
                    continue
                pred1 = int(p1[j].argmax().item())
                pred2 = int(p2[j].argmax().item())
                n_tot += 1
                if pred1 == pred2:
                    n_fail += 1
                if pred1 == y and pred2 == (1 - y):
                    n_both += 1
                comp_sum += abs(float(p1[j, 1].item()) + float(p2[j, 1].item()) - 1.0)
        if n_tot > 0:
            res["unseen_neg_fail_to_flip_pct"] = round(100.0 * n_fail / n_tot, 2)
            res["unseen_neg_both_correct_pct"] = round(100.0 * n_both / n_tot, 2)
            res["unseen_neg_comp_err_pp"] = round(100.0 * comp_sum / n_tot, 2)

    model_raw.train()
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", type=str, default="ettin85m", choices=["ettin85m", "zenu60m", "zenu95m"])
    ap.add_argument("--backbone_id", type=str, default="jhu-clsp/ettin-encoder-68m")
    ap.add_argument("--stage", type=int, default=1, choices=[1, 2, 3])
    ap.add_argument("--dataset_repo", type=str, required=True, help="HF dataset repo or local path")
    ap.add_argument("--init_from_hf", type=str, default="", help="Load weights from prior stage HF repo/dir")
    ap.add_argument("--resume_from_hf", type=str, default="", help="Resume exact step+optimizer from HF repo/dir")
    ap.add_argument("--hf_repo_id", type=str, default="", help="Destination HF model repo for auto-sync")
    ap.add_argument("--output_dir", type=str, default="./checkpoints/zenu")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch_size", type=int, default=8, help="Per-GPU micro-batch size (8 fits T4 16GB at 1024 ctx)")
    ap.add_argument("--grad_accum", type=int, default=4)
    ap.add_argument("--max_state_len", type=int, default=1024)
    ap.add_argument("--max_opt_len", type=int, default=64)
    ap.add_argument("--lr_backbone", type=float, default=3e-5)
    ap.add_argument("--lr_head", type=float, default=1.5e-4)
    ap.add_argument("--weight_decay", type=float, default=0.01)
    ap.add_argument("--warmup_ratio", type=float, default=0.05)
    ap.add_argument("--n_loops", type=int, default=3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--save_every_steps", type=int, default=400)
    ap.add_argument("--eval_every_steps", type=int, default=400)
    ap.add_argument("--max_hours", type=float, default=11.2, help="Graceful stop before Kaggle 12h timeout")
    ap.add_argument("--max_train_samples", type=int, default=0, help="0 = use all")
    ap.add_argument("--freeze_log_temps", action="store_true", help="Freeze learned log_temps (fit post-hoc in Stage 4)")
    ap.add_argument("--skip_stage2_auto_subsample", action="store_true", help="Use full curated Stage 2 dataset without re-subsampling")
    ap.add_argument("--public_hf_repo", action="store_true", help="Make auto-created HF repo public (default: private)")
    args = ap.parse_args()

    rank, world_size, local_rank, device = setup_ddp()
    is_main = rank == 0
    set_seed(args.seed + rank)
    t_session_start = time.time()

    out_dir = Path(args.output_dir)
    if is_main:
        out_dir.mkdir(parents=True, exist_ok=True)
        print(f"=== Zenu Kaggle 2x T4 Trainer | Stage {args.stage} | World={world_size} | Arch={args.arch} ===", flush=True)

    # 1. Resolve checkpoint source (resume_from_hf > init_from_hf > fresh build)
    ckpt_local: Optional[Path] = None
    src = args.resume_from_hf or args.init_from_hf
    if src:
        if Path(src).exists():
            ckpt_local = Path(src)
        else:
            if is_main:
                print(f"Downloading checkpoint from HF Hub: {src} ...", flush=True)
                ckpt_local = Path(snapshot_download(repo_id=src, local_dir=str(out_dir / "_dl_ckpt")))
            if dist.is_initialized():
                dist.barrier()
            ckpt_local = out_dir / "_dl_ckpt"

    # 2. Load Tokenizer & Model
    tok_id = args.backbone_id if args.arch == "ettin85m" else "jhu-clsp/ettin-encoder-68m"
    tokenizer = AutoTokenizer.from_pretrained(tok_id)

    if ckpt_local is not None and (ckpt_local / "zenu_config.json").exists():
        model = ZenuEttin.load_zenu(ckpt_local, map_location="cpu")
        if is_main:
            print(f"Loaded weights from {ckpt_local}", flush=True)
    else:
        if args.arch == "ettin85m":
            model = build_model("ettin85m", backbone_id=args.backbone_id, n_loops=args.n_loops)
        else:
            model = build_model(args.arch, vocab_size=len(tokenizer), n_loops=args.n_loops)

    if args.freeze_log_temps or args.stage >= 2:
        # Stage 1 showed learned log_temps stayed ~1.0 while Stage 4 post-hoc LBFGS slashed ECE.
        model.log_temps.requires_grad_(False)
        if is_main:
            print("[CONFIG] Frozen log_temps (will fit per-type temperatures post-hoc in Stage 4).", flush=True)

    if is_main:
        print("Parameter Breakdown:", json.dumps(model.parameter_breakdown(), indent=2), flush=True)

    model = model.to(device)
    model_raw = model
    if world_size > 1:
        model = DDP(model, device_ids=[local_rank], output_device=local_rank, find_unused_parameters=True)

    # 3. Load Dataset (supports HF repo, save_to_disk dir, OR Kaggle auto-extracted parquet dir)
    ds_path = Path(args.dataset_repo)
    if ds_path.exists() and (ds_path / "train.parquet").exists():
        data_files = {
            k: str(ds_path / f"{k}.parquet")
            for k in ("train", "validation", "calibration", "unseen_neg_eval")
            if (ds_path / f"{k}.parquet").exists()
        }
        ds_dict = load_dataset("parquet", data_files=data_files)
    elif ds_path.exists():
        ds_dict = load_from_disk(args.dataset_repo)
    else:
        ds_dict = load_dataset(args.dataset_repo)

    train_records = ds_dict["train"]
    if args.max_train_samples > 0:
        train_records = train_records.select(range(min(args.max_train_samples, len(train_records))))
    val_records = ds_dict["validation"]

    # Stage 2 auto-subsample ONLY if using raw Stage 0 corpus (skip for curated 02b_prepare_stage23_data corpus!)
    is_curated_s2 = args.skip_stage2_auto_subsample or ("unseen_neg_eval" in ds_dict)
    if args.stage == 2 and not is_curated_s2:
        try:
            alt_col = train_records["alt_question"]  # columnar access, no row scan
        except Exception:
            alt_col = [r.get("alt_question") for r in train_records]
        sym_idx = [i for i, a in enumerate(alt_col) if a]
        other_idx = [i for i, a in enumerate(alt_col) if not a]
        rng = random.Random(args.seed)
        keep_other = rng.sample(other_idx, min(len(other_idx), max(len(sym_idx), 25000)))
        train_records = train_records.select(sym_idx + keep_other)
        if is_main:
            print(f"[Stage 2] Auto-subsampled symmetry dataset: {len(sym_idx):,} paired + {len(keep_other):,} replay rows.", flush=True)
    elif args.stage == 2 and is_main:
        print(f"[Stage 2] Using full curated Stage 2 dataset ({len(train_records):,} train rows).", flush=True)

    train_ds = UnifiedDecisionDataset(train_records, shuffle_options=True, seed=args.seed + rank)
    val_ds = UnifiedDecisionDataset(val_records, shuffle_options=False)
    collator = DecisionCollator(tokenizer, max_state_len=args.max_state_len, max_opt_len=args.max_opt_len)

    train_sampler = DistributedSampler(train_ds, num_replicas=world_size, rank=rank, shuffle=True) if world_size > 1 else None
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        sampler=train_sampler,
        shuffle=(train_sampler is None),
        collate_fn=collator,
        num_workers=2,
        pin_memory=(device.type == "cuda"),
        drop_last=True,
    )
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, collate_fn=collator, num_workers=2)
    unseen_neg_loader = None
    if args.stage >= 2 and "unseen_neg_eval" in ds_dict and len(ds_dict["unseen_neg_eval"]) > 0:
        unseen_neg_loader = DataLoader(
            UnifiedDecisionDataset(ds_dict["unseen_neg_eval"], shuffle_options=False),
            batch_size=args.batch_size, shuffle=False, collate_fn=collator, num_workers=2,
        )

    # 4. Separate LRs for pretrained backbone vs decision/loop head
    bb_params, head_params = [], []
    for name, p in model_raw.named_parameters():
        if not p.requires_grad:
            continue
        if name.startswith("backbone."):
            bb_params.append(p)
        else:
            head_params.append(p)
    lr_mult = {1: 1.0, 2: 0.4, 3: 0.25}[args.stage]
    param_groups = [
        {"params": bb_params, "lr": args.lr_backbone * lr_mult},
        {"params": head_params, "lr": args.lr_head * lr_mult},
    ]
    optimizer = torch.optim.AdamW([g for g in param_groups if g["params"]], weight_decay=args.weight_decay)

    total_opt_steps = max(1, (len(train_loader) * args.epochs) // args.grad_accum)
    warmup_steps = int(total_opt_steps * args.warmup_ratio)

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / max(1, warmup_steps)
        progress = float(step - warmup_steps) / max(1, total_opt_steps - warmup_steps)
        return max(0.05, 0.5 * (1.0 + math.cos(math.pi * progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    # Restore exact optimizer/step state when resuming mid-stage
    global_step = 0
    start_epoch = 0
    best_val_ds = -1.0
    if args.resume_from_hf and ckpt_local is not None and (ckpt_local / "trainer_state.pt").exists():
        st = torch.load(ckpt_local / "trainer_state.pt", map_location="cpu", weights_only=False)
        optimizer.load_state_dict(st["optimizer"])
        scheduler.load_state_dict(st["scheduler"])
        if "scaler" in st and device.type == "cuda":
            scaler.load_state_dict(st["scaler"])
        global_step = int(st.get("global_step", 0))
        start_epoch = int(st.get("epoch", 0))
        best_val_ds = float(st.get("best_val_ds", -1.0))
        if is_main:
            print(f"[RESUME] Resumed at epoch={start_epoch}, global_step={global_step}, best_val_ds={best_val_ds:.2f}", flush=True)

    # Stage-specific loss weights (scientifically grounded + direct flipped-target negation CE!)
    stage_cfg = {
        1: dict(alpha_hard=0.25, lambda_brier=0.0, lambda_sym=0.0, lambda_neg=0.0, lambda_neg_ce=0.0),
        2: dict(alpha_hard=0.25, lambda_brier=0.25, lambda_sym=0.50, lambda_neg=0.80, lambda_neg_ce=0.65),
        3: dict(alpha_hard=0.15, lambda_brier=0.80, lambda_sym=0.25, lambda_neg=0.40, lambda_neg_ce=0.35),
    }[args.stage]

    # 5. Training Loop
    model.train()
    optimizer.zero_grad(set_to_none=True)
    running_loss = 0.0
    micro_step = 0
    stop_early = False

    for epoch in range(start_epoch, args.epochs):
        if train_sampler is not None:
            train_sampler.set_epoch(epoch)

        for step_in_ep, batch in enumerate(train_loader):
            # Skip already-completed steps when resuming mid-epoch
            expected_opt_step = (epoch * len(train_loader) + step_in_ep) // args.grad_accum
            if expected_opt_step < global_step:
                continue

            sq_ids = batch["state_q_ids"].to(device, non_blocking=True)
            sq_mask = batch["state_q_mask"].to(device, non_blocking=True)
            opt_ids = batch["option_ids"].to(device, non_blocking=True)
            opt_tmask = batch["option_tok_mask"].to(device, non_blocking=True)
            opt_vmask = batch["option_valid_mask"].to(device, non_blocking=True)
            targets = batch["targets"].to(device, non_blocking=True)
            weights = batch["sample_weights"].to(device, non_blocking=True)
            raw_soft = batch["soft_probs"].to(device, non_blocking=True)
            raw_has_soft = batch["has_soft"].to(device, non_blocking=True)

            include_null = True if args.stage == 3 else batch["include_null"]
            soft_row_mask = None
            if args.stage == 3:
                soft_targets = student_aware_abstention_targets(model_raw, batch, device)
                soft_row_mask = torch.ones(targets.shape[0], dtype=torch.bool, device=device)
                valid_loss_mask = torch.cat(
                    [opt_vmask, torch.ones((opt_vmask.shape[0], 1), dtype=torch.bool, device=device)], dim=1
                )
            else:
                # Per-row mask: mixed batches keep soft supervision on soft rows.
                soft_targets = raw_soft
                soft_row_mask = raw_has_soft
                valid_loss_mask = (
                    torch.cat([opt_vmask, torch.ones((opt_vmask.shape[0], 1), dtype=torch.bool, device=device)], dim=1)
                    if include_null
                    else opt_vmask
                )

            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
                out = model(
                    sq_ids, opt_ids,
                    state_q_mask=sq_mask,
                    option_tok_mask=opt_tmask,
                    option_valid_mask=opt_vmask,
                    include_null=include_null,
                    q_type=batch["q_types"].to(device),
                )

                sym_pair = None
                sym_vmask = None
                neg_pair = None
                neg_flipped_tgts = None
                neg_flipped_soft = None
                dummy_alt_logits = None
                if args.stage >= 2 and "alt_batch" not in batch:
                    # DDP ranks must run the same number of forwards: a batch
                    # with no alt rows on one rank but alt rows on the other
                    # desyncs the reducer and NCCL times out (Stage 2 v3).
                    out_dummy = model(
                        sq_ids[:1], opt_ids[:1],
                        state_q_mask=sq_mask[:1],
                        option_tok_mask=opt_tmask[:1],
                        option_valid_mask=opt_vmask[:1],
                        include_null=include_null,
                        q_type=batch["q_types"][:1].to(device),
                    )
                    dummy_alt_logits = out_dummy["logits"]
                if args.stage >= 2 and "alt_batch" in batch:
                    ab = batch["alt_batch"]
                    alt_idx = batch["alt_indices"].to(device)
                    alt_is_neg = batch["alt_is_neg"].to(device)
                    ab_vmask = ab["option_valid_mask"].to(device)
                    out_alt = model(
                        ab["state_q_ids"].to(device),
                        ab["option_ids"].to(device),
                        state_q_mask=ab["state_q_mask"].to(device),
                        option_tok_mask=ab["option_tok_mask"].to(device),
                        option_valid_mask=ab_vmask,
                        include_null=include_null,
                        q_type=batch["alt_q_types"].to(device),
                    )
                    # Slice strictly over answer options (never mix padded or null slots into sym_pair)
                    k_ans_min = min(opt_vmask.shape[1], ab_vmask.shape[1])
                    if (~alt_is_neg).any():
                        m = ~alt_is_neg
                        sym_pair = (
                            out["logits"][alt_idx[m], :k_ans_min],
                            out_alt["logits"][m, :k_ans_min],
                        )
                        sym_vmask = opt_vmask[alt_idx[m], :k_ans_min] & ab_vmask[m, :k_ans_min]

                    # Negation pairs: strictly binary rows (valid_k == 2), sliced to [:2] even in mixed-K / Stage 3!
                    is_bin_alt = (opt_vmask[alt_idx].sum(dim=-1) == 2) & (ab_vmask.sum(dim=-1) == 2)
                    m_neg = alt_is_neg & is_bin_alt
                    if m_neg.any():
                        idx_neg = alt_idx[m_neg]
                        neg_pair = (
                            out["logits"][idx_neg, :2],
                            out_alt["logits"][m_neg, :2],
                        )
                        t_orig = targets[idx_neg]
                        valid_t = (t_orig == 0) | (t_orig == 1)
                        neg_flipped_tgts = torch.where(valid_t, 1 - t_orig, torch.full_like(t_orig, -1))
                        if raw_has_soft[idx_neg].any() and raw_soft.shape[-1] >= 2:
                            sp_neg = torch.zeros((idx_neg.shape[0], 2), dtype=torch.float32, device=device)
                            hs = raw_has_soft[idx_neg]
                            sp_neg[hs, 0] = raw_soft[idx_neg[hs], 1].float()
                            sp_neg[hs, 1] = raw_soft[idx_neg[hs], 0].float()
                            neg_flipped_soft = sp_neg

                loss_dict = decision_native_loss(
                    out["logits"],
                    hard_targets=None if args.stage == 3 else targets,
                    soft_targets=soft_targets,
                    soft_row_mask=soft_row_mask,
                    valid_mask=valid_loss_mask,
                    sample_weights=weights,
                    sym_logits_pair=sym_pair,
                    sym_valid_mask=sym_vmask,
                    neg_logits_pair=neg_pair,
                    neg_flipped_targets=neg_flipped_tgts,
                    neg_flipped_soft=neg_flipped_soft,
                    **stage_cfg,
                )
                loss = loss_dict["loss"] / args.grad_accum
                if dummy_alt_logits is not None:
                    loss = loss + 0.0 * dummy_alt_logits.float().sum()

            scaler.scale(loss).backward()
            running_loss += float(loss_dict["loss"].item())
            micro_step += 1

            if micro_step % args.grad_accum == 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()
                global_step += 1

                if is_main and global_step % 50 == 0:
                    avg_l = running_loss / (50 * args.grad_accum)
                    running_loss = 0.0
                    elapsed_h = (time.time() - t_session_start) / 3600.0
                    print(
                        f"  [Ep {epoch+1}/{args.epochs} | Step {global_step}/{total_opt_steps}] "
                        f"loss={avg_l:.4f} (ce={loss_dict['ce']:.3f}, kl={loss_dict['kl']:.3f}, "
                        f"brier={loss_dict['brier']:.3f}, sym={loss_dict['sym']:.3f}, "
                        f"neg={loss_dict['neg']:.3f}, neg_ce={loss_dict['neg_ce']:.3f}) "
                        f"| lr={scheduler.get_last_lr()[0]:.2e} | {elapsed_h:.2f}h",
                        flush=True,
                    )

                # Evaluate & Save Checkpoint. Every rank must agree on
                # time_up and wait while rank0 evals/saves, otherwise rank1
                # races into the next DDP forward and NCCL desyncs/hangs.
                should_eval = args.eval_every_steps > 0 and global_step % args.eval_every_steps == 0
                should_save = args.save_every_steps > 0 and global_step % args.save_every_steps == 0
                elapsed_h = (time.time() - t_session_start) / 3600.0
                time_up = elapsed_h >= args.max_hours
                if dist.is_initialized():
                    flag = torch.tensor([1 if time_up else 0], device=device)
                    dist.broadcast(flag, src=0)
                    time_up = bool(flag.item())

                if should_eval or time_up:
                    ddp_barrier()
                if (should_eval or time_up) and is_main:
                    val_m = evaluate_val(
                        model_raw, val_loader, device,
                        eval_with_decline=(args.stage == 3),
                        unseen_neg_loader=unseen_neg_loader,
                    )
                    print(f"  [VAL step {global_step}] {json.dumps(val_m)}", flush=True)
                    sel = selection_score(val_m, args.stage)
                    if sel > best_val_ds:
                        best_val_ds = sel
                        val_m = {**val_m, "selection_score": round(sel, 3)}
                        best_dir = out_dir / "best"
                        model_raw.save_zenu(best_dir, extra_meta={"stage": args.stage, "step": global_step, "val": val_m})
                        tokenizer.save_pretrained(str(best_dir))

                if (should_save or time_up) and is_main:
                    latest_dir = out_dir / "latest"
                    model_raw.save_zenu(latest_dir, extra_meta={"stage": args.stage, "step": global_step})
                    tokenizer.save_pretrained(str(latest_dir))
                    torch.save(
                        {
                            "optimizer": optimizer.state_dict(),
                            "scheduler": scheduler.state_dict(),
                            "scaler": scaler.state_dict(),
                            "global_step": global_step,
                            "epoch": epoch,
                            "best_val_ds": best_val_ds,
                        },
                        latest_dir / "trainer_state.pt",
                    )
                    upload_checkpoint_to_hf(
                        latest_dir, args.hf_repo_id,
                        f"Stage {args.stage} step {global_step} (best_val_ds={best_val_ds:.2f})",
                        private=(not args.public_hf_repo),
                    )

                if should_eval or should_save or time_up:
                    ddp_barrier()  # release ranks held during rank0 eval/save
                if time_up:
                    stop_early = True
                    break

        if stop_early:
            if is_main:
                print(f"[SAFE-STOP] Reached --max_hours={args.max_hours}h cleanly. Resume next Kaggle session with --resume_from_hf {args.hf_repo_id}", flush=True)
            break

    # Final save & upload at end of stage (non-main ranks wait at barrier)
    ddp_barrier()
    if is_main and not stop_early:
        final_dir = out_dir / "final"
        val_m = evaluate_val(
            model_raw, val_loader, device,
            eval_with_decline=(args.stage == 3),
            unseen_neg_loader=unseen_neg_loader,
        )
        print(f"=== Stage {args.stage} Complete | Final Val: {json.dumps(val_m)} ===", flush=True)
        model_raw.save_zenu(final_dir, extra_meta={"stage": args.stage, "step": global_step, "val": val_m})
        tokenizer.save_pretrained(str(final_dir))
        upload_checkpoint_to_hf(
            final_dir, args.hf_repo_id,
            f"Stage {args.stage} FINAL (val_ds={val_m['decision_score']:.2f})",
            private=(not args.public_hf_repo),
        )
    ddp_barrier()
    cleanup_ddp()


if __name__ == "__main__":
    main()

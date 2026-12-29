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


def upload_checkpoint_to_hf(local_dir: Path, hf_repo_id: str, commit_msg: str):
    if not hf_repo_id:
        return
    try:
        api = HfApi()
        api.create_repo(repo_id=hf_repo_id, exist_ok=True, repo_type="model")
        api.upload_folder(
            folder_path=str(local_dir),
            repo_id=hf_repo_id,
            repo_type="model",
            commit_message=commit_msg,
        )
        print(f"[HF-SYNC] Uploaded {local_dir} -> https://huggingface.co/{hf_repo_id}", flush=True)
    except Exception as e:
        print(f"[HF-SYNC WARN] Upload failed (will retry next checkpoint): {e}", flush=True)


@torch.no_grad()
def student_aware_abstention_targets(
    model_raw,
    batch: Dict,
    device: torch.device,
    margin_threshold: float = 0.55,
) -> torch.Tensor:
    """
    Stage 3 secret weapon: probes the STUDENT itself on the batch and builds soft targets
    that route errors / uncertain predictions onto the explicit Null/Decline slot (last index),
    directly protecting the 50.0 AA Decision Score floor!
    """
    model_raw.eval()
    sq_ids = batch["state_q_ids"].to(device, non_blocking=True)
    sq_mask = batch["state_q_mask"].to(device, non_blocking=True)
    opt_ids = batch["option_ids"].to(device, non_blocking=True)
    opt_tmask = batch["option_tok_mask"].to(device, non_blocking=True)
    opt_vmask = batch["option_valid_mask"].to(device, non_blocking=True)
    tgts = batch["targets"].to(device, non_blocking=True)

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
    B, K_plus_1 = probs.shape
    K = K_plus_1 - 1
    ans_p = probs[:, :K]
    pred_p, pred_idx = ans_p.max(dim=-1)
    new_soft = torch.zeros_like(probs)

    for i in range(B):
        g = int(tgts[i].item())
        valid_k = int(opt_vmask[i].sum().item())
        if g == K or g < 0:
            # Known unknowable item -> strong decline target
            new_soft[i, K] = 0.90
            rem = 0.10 / max(valid_k, 1)
            new_soft[i, :valid_k] = rem
        elif pred_idx[i].item() == g and pred_p[i].item() >= margin_threshold:
            new_soft[i, g] = 0.88
            new_soft[i, K] = 0.08
            rem = 0.04 / max(valid_k - 1, 1)
            for k in range(valid_k):
                if k != g:
                    new_soft[i, k] = rem
        elif pred_idx[i].item() == g:
            new_soft[i, g] = 0.55
            new_soft[i, K] = 0.40
            rem = 0.05 / max(valid_k - 1, 1)
            for k in range(valid_k):
                if k != g:
                    new_soft[i, k] = rem
        else:
            # Student got this wrong -> teach student to abstain rather than hallucinate!
            new_soft[i, K] = 0.82
            new_soft[i, g] = 0.14
            rem = 0.04 / max(valid_k - 1, 1)
            for k in range(valid_k):
                if k != g:
                    new_soft[i, k] = rem
    model_raw.train()
    return new_soft


@torch.no_grad()
def evaluate_val(model_raw, val_loader, device: torch.device, max_batches: int = 80) -> Dict[str, float]:
    model_raw.eval()
    all_probs, all_tgts = [], []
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
                include_null=batch["include_null"],
                q_type=batch["q_types"].to(device),
            )
        probs = out["probs"].float().cpu()
        # Evaluate rows with valid hard targets
        valid = tgts >= 0
        if valid.any():
            # Pad to fixed width 17 for clean concatenation across variable-K batches
            B_v, K_v = probs[valid].shape
            padded = torch.zeros((B_v, 17), dtype=torch.float32)
            padded[:, :K_v] = probs[valid]
            all_probs.append(padded)
            all_tgts.append(tgts[valid])

    model_raw.train()
    if not all_probs:
        return {"decision_score": 0.0, "accuracy_pct": 0.0, "ece_pct": 0.0, "brier": 1.0}
    return aa_decision_score(torch.cat(all_probs, dim=0), torch.cat(all_tgts, dim=0), has_decline=False)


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

    if is_main:
        print("Parameter Breakdown:", json.dumps(model.parameter_breakdown(), indent=2), flush=True)

    model = model.to(device)
    model_raw = model
    if world_size > 1:
        model = DDP(model, device_ids=[local_rank], output_device=local_rank, find_unused_parameters=True)

    # 3. Load Dataset
    if Path(args.dataset_repo).exists():
        ds_dict = load_from_disk(args.dataset_repo)
    else:
        ds_dict = load_dataset(args.dataset_repo)

    train_records = ds_dict["train"]
    if args.max_train_samples > 0:
        train_records = train_records.select(range(min(args.max_train_samples, len(train_records))))
    val_records = ds_dict["validation"]

    # Stage 2 prioritizes rows with symmetry/negation pairs mixed with core replay
    if args.stage == 2:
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
            print(f"[Stage 2] Symmetry dataset: {len(sym_idx):,} paired + {len(keep_other):,} replay rows.", flush=True)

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
    val_loader = DataLoader(val_ds, batch_size=args.batch_size * 2, shuffle=False, collate_fn=collator, num_workers=2)

    # 4. Separate LRs for pretrained backbone vs decision/loop head
    bb_params, head_params = [], []
    for name, p in model_raw.named_parameters():
        if not p.requires_grad:
            continue
        if name.startswith("backbone."):
            bb_params.append(p)
        else:
            head_params.append(p)
    lr_mult = {1: 1.0, 2: 0.4, 3: 0.2}[args.stage]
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

    # Stage-specific loss weights (scientifically grounded in our ablations!)
    stage_cfg = {
        1: dict(alpha_hard=0.25, lambda_brier=0.0, lambda_sym=0.0, lambda_neg=0.0),
        2: dict(alpha_hard=0.25, lambda_brier=0.25, lambda_sym=0.60, lambda_neg=0.80),
        3: dict(alpha_hard=0.15, lambda_brier=0.80, lambda_sym=0.25, lambda_neg=0.40),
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
                soft_targets = batch["soft_probs"].to(device, non_blocking=True)
                soft_row_mask = batch["has_soft"].to(device, non_blocking=True)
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
                neg_pair = None
                if args.stage >= 2 and "alt_batch" in batch:
                    ab = batch["alt_batch"]
                    alt_idx = batch["alt_indices"].to(device)
                    alt_is_neg = batch["alt_is_neg"].to(device)
                    out_alt = model(
                        ab["state_q_ids"].to(device),
                        ab["option_ids"].to(device),
                        state_q_mask=ab["state_q_mask"].to(device),
                        option_tok_mask=ab["option_tok_mask"].to(device),
                        option_valid_mask=ab["option_valid_mask"].to(device),
                        include_null=include_null,
                        q_type=batch["alt_q_types"].to(device),
                    )
                    k_min = min(out["logits"].shape[-1], out_alt["logits"].shape[-1])
                    if (~alt_is_neg).any():
                        m = ~alt_is_neg
                        sym_pair = (out["logits"][alt_idx[m]][:, :k_min],
                                    out_alt["logits"][m][:, :k_min])
                    if alt_is_neg.any():
                        # Yes/No rows: options are [No, Yes] at indices 0/1 even
                        # when the batch is padded to a larger K_max.
                        m = alt_is_neg
                        neg_pair = (out["logits"][alt_idx[m]][:, :2],
                                    out_alt["logits"][m][:, :2])

                loss_dict = decision_native_loss(
                    out["logits"],
                    hard_targets=None if args.stage == 3 else targets,
                    soft_targets=soft_targets,
                    soft_row_mask=soft_row_mask,
                    valid_mask=valid_loss_mask,
                    sample_weights=weights,
                    sym_logits_pair=sym_pair,
                    neg_logits_pair=neg_pair,
                    **stage_cfg,
                )
                loss = loss_dict["loss"] / args.grad_accum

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
                        f"brier={loss_dict['brier']:.3f}, sym={loss_dict['sym']:.3f}, neg={loss_dict['neg']:.3f}) "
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
                    val_m = evaluate_val(model_raw, val_loader, device)
                    print(f"  [VAL step {global_step}] {json.dumps(val_m)}", flush=True)
                    if val_m["decision_score"] > best_val_ds:
                        best_val_ds = val_m["decision_score"]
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
                        f"Stage {args.stage} step {global_step} (best_val_ds={best_val_ds:.2f})"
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
        val_m = evaluate_val(model_raw, val_loader, device)
        print(f"=== Stage {args.stage} Complete | Final Val: {json.dumps(val_m)} ===", flush=True)
        model_raw.save_zenu(final_dir, extra_meta={"stage": args.stage, "step": global_step, "val": val_m})
        tokenizer.save_pretrained(str(final_dir))
        upload_checkpoint_to_hf(final_dir, args.hf_repo_id, f"Stage {args.stage} FINAL (val_ds={val_m['decision_score']:.2f})")
    ddp_barrier()
    cleanup_ddp()


if __name__ == "__main__":
    main()

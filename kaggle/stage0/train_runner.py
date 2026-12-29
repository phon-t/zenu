"""
Kaggle 2x T4 Autonomous Kernel Runner Template (for Muse).

Muse edits the `CONFIG` block below (or generates a stage-specific copy), sets
`HF_TOKEN` in Kaggle Secrets (or env), and pushes via `kaggle kernels push -p kaggle/`.
This script:
  1. Verifies 2x T4 GPUs are attached.
  2. Clones the user's GitHub repo containing `zenu_kaggle_kit`.
  3. Installs T4-safe dependencies (explicitly avoiding FlashAttention-2).
  4. Launches the requested stage (0=dataset, 0b=distill, 1/2/3=DDP train, 4=soup, 5=eval).
  5. Syncs all checkpoints & logs to HuggingFace Hub so nothing is lost at 12h timeout.
"""

import os
import shutil
import subprocess
import sys

# ============================================================================
# MUSE: EDIT ONLY THIS BLOCK FOR EACH KAGGLE RUN
# ============================================================================
GITHUB_REPO_URL = "https://github.com/phon-t/zenu.git"
HF_DATASET_REPO = "Phon-t/zenu-corpus-v1"
HF_MODEL_BASE = "Phon-t/zenu-ettin85m"

# Choose one of: "stage0_data", "stage0b_distill", "stage1", "stage2", "stage3", "stage4_soup", "stage5_eval"
RUN_MODE = "stage0_data"
SEED = 42
RESUME_STAGE = False  # Set True if resuming a previous 11.2h Kaggle session for the same stage
# ============================================================================


def sh(cmd: str, check: bool = True):
    print(f"\n>>> {cmd}", flush=True)
    subprocess.run(cmd, shell=True, check=check)


def get_hf_token() -> str:
    # Works with Kaggle User Secrets OR plain env var
    tok = os.environ.get("HF_TOKEN", "")
    if not tok:
        try:
            from kaggle_secrets import UserSecretsClient
            tok = UserSecretsClient().get_secret("HF_TOKEN")
        except Exception:
            pass
    if not tok:
        raise RuntimeError("HF_TOKEN not found! Add HF_TOKEN to Kaggle Secrets before running.")
    os.environ["HF_TOKEN"] = tok
    os.environ["HUGGING_FACE_HUB_TOKEN"] = tok
    return tok


def main():
    if RUN_MODE != "stage0_data":
        get_hf_token()
    else:
        print("[runner] Stage0 workaround: no HF token needed, saving to Kaggle output.", flush=True)
    # Kaggle PCIe 2x T4 stability: prevent NCCL P2P/IB hangs
    os.environ.setdefault("NCCL_P2P_DISABLE", "1")
    os.environ.setdefault("NCCL_IB_DISABLE", "1")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    # Stage 0 runs on a CPU kernel: nvidia-smi does not exist there and
    # check=True would crash the run before it starts. Guard it.
    if RUN_MODE == "stage0_data":
        print("[runner] CPU stage: skipping nvidia-smi.", flush=True)
    elif shutil.which("nvidia-smi"):
        sh("nvidia-smi", check=False)
    else:
        print("[runner][WARN] nvidia-smi not found; is a GPU attached to this kernel?", flush=True)

    work_dir = "/kaggle/working/zenu"
    if not os.path.exists(work_dir):
        sh(f"git clone {GITHUB_REPO_URL} {work_dir}")
    os.chdir(work_dir)

    sh("pip install -q transformers datasets huggingface_hub safetensors scikit-learn" if RUN_MODE=="stage0_data" else "pip install -q -r requirements_kaggle.txt")
    sh("python tests/test_smoke.py")

    if RUN_MODE == "stage0_data":
        sh(
            f"python scripts/01_build_dataset.py "
            f"--output_dir /kaggle/working/zenu_corpus "
            f"--max_per_source 200000 --synthetic_docs 6000"
        )

    elif RUN_MODE == "stage0b_distill":
        sh(
            f"python scripts/02_teacher_distill.py "
            f"--hf_dataset_repo {HF_DATASET_REPO} "
            f"--teacher_model Qwen/Qwen3.5-9B-Instruct "
            f"--output_hf_repo {HF_DATASET_REPO}-soft "
            f"--max_rows 80000 --max_hours 10.5"
        )

    elif RUN_MODE == "stage1":
        repo = f"{HF_MODEL_BASE}-s1-seed{SEED}"
        resume = f"--resume_from_hf {repo}" if RESUME_STAGE else ""
        sh(
            f"torchrun --nproc_per_node=2 scripts/03_train_kaggle_ddp.py "
            f"--arch ettin85m --stage 1 --seed {SEED} "
            f"--dataset_repo {HF_DATASET_REPO} --hf_repo_id {repo} {resume} "
            f"--epochs 2 --batch_size 8 --grad_accum 4 --max_state_len 1024 "
            f"--lr_backbone 3e-5 --lr_head 1.5e-4 --n_loops 3 "
            f"--save_every_steps 400 --eval_every_steps 400 --max_hours 11.2"
        )

    elif RUN_MODE == "stage2":
        prev = f"{HF_MODEL_BASE}-s1-seed{SEED}"
        repo = f"{HF_MODEL_BASE}-s2-seed{SEED}"
        init_arg = f"--resume_from_hf {repo}" if RESUME_STAGE else f"--init_from_hf {prev}"
        sh(
            f"torchrun --nproc_per_node=2 scripts/03_train_kaggle_ddp.py "
            f"--arch ettin85m --stage 2 --seed {SEED} "
            f"--dataset_repo {HF_DATASET_REPO} --hf_repo_id {repo} {init_arg} "
            f"--epochs 1 --batch_size 6 --grad_accum 6 --max_state_len 1024 "
            f"--lr_backbone 1.5e-5 --lr_head 6e-5 --n_loops 3 "
            f"--save_every_steps 300 --eval_every_steps 300 --max_hours 11.2"
        )

    elif RUN_MODE == "stage3":
        prev = f"{HF_MODEL_BASE}-s2-seed{SEED}"
        repo = f"{HF_MODEL_BASE}-s3-seed{SEED}"
        init_arg = f"--resume_from_hf {repo}" if RESUME_STAGE else f"--init_from_hf {prev}"
        sh(
            f"torchrun --nproc_per_node=2 scripts/03_train_kaggle_ddp.py "
            f"--arch ettin85m --stage 3 --seed {SEED} "
            f"--dataset_repo {HF_DATASET_REPO} --hf_repo_id {repo} {init_arg} "
            f"--epochs 1 --batch_size 6 --grad_accum 6 --max_state_len 1024 "
            f"--lr_backbone 8e-6 --lr_head 3e-5 --n_loops 3 "
            f"--save_every_steps 300 --eval_every_steps 300 --max_hours 11.2"
        )

    elif RUN_MODE == "stage4_soup":
        sh(
            f"python scripts/04_soup_and_calibrate.py "
            f"--checkpoints {HF_MODEL_BASE}-s3-seed42 {HF_MODEL_BASE}-s3-seed101 "
            f"--weights 0.5 0.5 "
            f"--dataset_repo {HF_DATASET_REPO} "
            f"--output_dir /kaggle/working/release "
            f"--push_hf_repo {HF_MODEL_BASE}-v1"
        )

    elif RUN_MODE == "stage5_eval":
        sh(
            f"python scripts/05_evaluate_suite.py "
            f"--model_dir {HF_MODEL_BASE}-v1 "
            f"--output_json /kaggle/working/eval_report.json "
            f"--max_items 2352 "
            f"--push_card_to_hf {HF_MODEL_BASE}-v1"
        )

    else:
        raise ValueError(f"Unknown RUN_MODE={RUN_MODE}")


if __name__ == "__main__":
    main()

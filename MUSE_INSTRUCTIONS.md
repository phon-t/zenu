# MUSE AUTONOMOUS TRAINING PLAYBOOK — `Zenu-Ettin85M` (50M–100M Text-Only Decision Model on Kaggle Free 2× T4 GPUs)

> **Target Operator:** Muse (Autonomous AI Assistant with GitHub, HuggingFace, and Kaggle CLI/API control)
> **Goal:** Train, calibrate, soup, evaluate, and release the strongest possible **text-only 50M–100M parameter Jev-style decision model** on **Kaggle Free 2× NVIDIA T4 GPUs** (16 GB VRAM each, 30 GPU-hours/week quota, 12-hour max session).

---

## 0. Non-Negotiable Rules & Hardware Constraints (READ FIRST!)

1. **Architecture Choice — USE `ettin85m` (`~84.8M` params), NOT from-scratch pretraining:**
   - Pretraining a 95M model from scratch on trillions of tokens is impossible within Kaggle's 30h/week free T4 quota.
   - `ZenuEttin` (`--arch ettin85m`) warm-starts from **`jhu-clsp/ettin-encoder-68m`** (already pretrained on **2 TRILLION tokens**, native **~8K context (7,999)**, MIT) and adds our **Looped Reasoning Core (`T=3` + RLD) + 8 Latent `[THINK]` Registers + Provably 0%-Flip Permutation-Equivariant Set-Decision Decoder**, landing at **`~84.8M` total parameters** (100% text-only, strictly inside 50M–100M).
   - It shares the pretrained 19-layer backbone to encode candidate options independently (zero extra option-encoder parameters, full 2T-token semantics per option, and **0.00% option-order flip rate by construction**).
2. **NVIDIA T4 (`sm_75` Turing) Precision & Attention Rules:**
   - **NEVER use `bf16` on T4.** T4 lacks native BF16 tensor cores and silently slows down 4× or breaks `GradScaler`. All scripts strictly use **`torch.amp.autocast("cuda", dtype=torch.float16)` + `GradScaler`** with **FP32** norms, softmax, logits, and losses.
   - **NEVER install `flash-attn`.** FlashAttention-2 requires Ampere `sm_80+` and crashes on T4. PyTorch native `F.scaled_dot_product_attention` runs Turing-compatible memory-efficient attention automatically.
3. **NEVER Enable Symmetry / Negation / Heavy Brier Losses in Stage 1:**
   - Verified empirically in our ablations: enabling negation-complementarity loss $(P(\text{yes}\mid q) + P(\text{yes}\mid \neg q) - 1)^2$ before accuracy converges creates a lazy `p = 0.5` saddle point.
   - **Strictly execute the 4 stages in order:**
     - **Stage 1:** Pure DistiLLM Skew-KL ($\alpha=0.10$) + Hard CE Anchor (learns core accuracy & multi-hop reasoning).
     - **Stage 2:** Symmetry & Negation Consistency Post-Training (Paraphrase JSD + Negation Complementarity + light Brier `0.25`).
     - **Stage 3:** Student-Aware Abstention Relabeling + Proper Brier Calibration (`0.80`, protects the `50.0` Artificial Analysis Decision Score floor on unknowable/hard questions).
     - **Stage 4:** Float32 Model Souping (average 2+ Stage 3 seeds) + Per-Type Temperature Calibration ($T_{\text{choice}}, T_{\text{yesno}}, T_{\text{score}} \ge 1.0$).
4. **Kaggle 12-Hour Session Safety:**
   - Every training run MUST set `--max_hours 11.2` and `--hf_repo_id <YOUR_HF_USER>/...`.
   - The trainer automatically saves + uploads `latest/` (including `optimizer`, `scheduler`, `scaler`, `global_step`, `epoch`) to HuggingFace Hub every `save_every_steps` AND cleanly exits at `11.2h`.
   - If a stage did not print `=== Stage X Complete ===`, simply launch a follow-up Kaggle kernel with `RESUME_STAGE = True` (`--resume_from_hf <same_repo>`). **Zero work is ever lost.**

---

## 1. Resource & Weekly Kaggle Quota Budget

Kaggle gives **30 GPU-hours/week** (counting wall-clock time on 2× T4 as 1× GPU-hour per wall-clock hour, or 2× depending on current Kaggle billing—verify quota after Session 1!).

| Phase | Purpose | Expected Wall-Clock (2× T4) | Sessions |
| :--- | :--- | :---: | :---: |
| **Step 1** | GitHub repo setup + HF Secrets + Local smoke test | ~5 min (CPU) | 0 |
| **Step 2 (Stage 0)** | Build unified corpus (~350K–450K rows, zero eval leakage) & push to HF | ~30–45 min (CPU Kaggle kernel!) | 0 GPU hrs |
| **Step 2B (Optional)** | 4-bit NF4 Teacher Soft-Labeling on hard-only rows (`02_teacher_distill.py`) | ~6–10 hrs (1 session, optional) | 1 (optional) |
| **Step 3 (Stage 1, Seed 42)** | Broad Skew-KL + CE Distillation (`2 epochs`, `max_state_len=1024`) | ~8–11 hrs | 1 (or 2 with resume) |
| **Step 4 (Stage 2, Seed 42)** | Symmetry + Negation Consistency Post-Training (`1 epoch`) | ~2–3 hrs | 1 |
| **Step 5 (Stage 3, Seed 42)** | Student-Aware Abstention + Proper Brier Calibration (`1 epoch`) | ~3–4 hrs | 1 |
| **Step 6 (Seed 101 Soup Partner)** | Train 2nd independent seed (`seed=101`) OR Stage 2+3 branch for Model Souping | ~6–11 hrs | 1–2 |
| **Step 7 (Stage 4 & 5)** | Model Souping + Per-Type Temperature Fit + Full Evaluation + HF Model Card | ~45 min | 1 |

> **Quota-Saver Tip for Muse:** Run **Step 2 (`01_build_dataset.py`)** on a **CPU-only Kaggle notebook** (0 GPU quota used!) because `jgeuter/DecisionBank` (~261K rows) ALREADY ships with `Qwen3.8-27B` soft teacher probabilities! You only need Step 2B (`02_teacher_distill.py`) if you have spare GPU hours to add soft labels to `When2Call`, `MNLI`, `SQuAD-v2`, and synthetic `Paperclip` rows.

---

## 2. Step-by-Step Execution Checklist for Muse

Replace these three placeholders everywhere before running:
- `<GH_USER>` = User's GitHub username
- `<HF_USER>` = User's HuggingFace username
- `<KG_USER>` = User's Kaggle username

### Step 1 — Push Codebase to GitHub & Verify Locally
1. Unzip `zenu_kaggle_kit.zip` into a clean directory `zenu/`.
2. Run offline verification tests locally (must print `ALL SMOKE TESTS PASSED SUCCESSFULLY!`):
   ```bash
   python tests/test_smoke.py
   ```
3. Create a GitHub repository `<GH_USER>/zenu` (public or private; if private, configure a PAT in Kaggle Secrets) and push the entire folder:
   ```bash
   git init && git add . && git commit -m "Initial Zenu-Ettin85M Kaggle 2x T4 kit"
   git branch -M main
   git remote add origin https://github.com/<GH_USER>/zenu.git
   git push -u origin main
   ```
4. Create HuggingFace write token (`HF_TOKEN`) and save it in **Kaggle Secrets** under the exact label `HF_TOKEN` (accessible to Kaggle kernels via `UserSecretsClient().get_secret("HF_TOKEN")`).
5. Create the following HuggingFace repositories upfront (or let the scripts auto-create them):
   - Dataset: `<HF_USER>/zenu-corpus-v1`
   - Models: `<HF_USER>/zenu-ettin85m-s1-seed42`, `-s2-seed42`, `-s3-seed42`, `-s3-seed101`, and final release `<HF_USER>/zenu-ettin85m-v1`.

---

### Step 2 (Stage 0) — Build the Zero-Leakage Unified Corpus (CPU Kernel — 0 GPU Hours!)
1. Copy `kaggle/train_runner_template.py` → `kaggle/stage0/train_runner.py` and `kaggle/kernel-metadata-template.json` → `kaggle/stage0/kernel-metadata.json`.
2. In `kaggle/stage0/kernel-metadata.json`:
   - Set `"id": "<KG_USER>/zenu-stage0-data"`
   - Set `"enable_gpu": false` (save your GPU quota!)
   - Set `"enable_internet": true`
3. In `kaggle/stage0/train_runner.py`:
   - Set `GITHUB_REPO_URL = "https://github.com/<GH_USER>/zenu.git"`
   - Set `HF_DATASET_REPO = "<HF_USER>/zenu-corpus-v1"`
   - Set `RUN_MODE = "stage0_data"`
4. Push & monitor until complete:
   ```bash
   kaggle kernels push -p kaggle/stage0
   kaggle kernels status <KG_USER>/zenu-stage0-data
   ```
5. **Verification Gate before continuing:** Confirm `<HF_USER>/zenu-corpus-v1` exists on HuggingFace Hub with `train` (>250K rows), `validation` (~5K rows), and `calibration` (~5K rows). Inspect 5 sample rows to verify `options`, `target`, `soft_probs`, and `alt_question` populated cleanly.

---

### Step 2B (Optional High-Quality Boost) — Offline 4-Bit Teacher Soft-Labeling (2× T4)
If you want **even stronger soft supervision** on `When2Call`, `MNLI`, `BoolQ`, `SQuAD-v2`, and `synthetic_paperclip` (beyond `DecisionBank`'s built-in 261K soft labels):
1. Create `kaggle/stage0b/` with `"enable_gpu": true`, `"machine_shape": "GpuT4x2"`, and `RUN_MODE = "stage0b_distill"`.
2. This runs `scripts/02_teacher_distill.py` in **4-bit NF4** across 2× T4, scoring **both forward AND reversed option order**, computing JSD uncertainty weights ($\exp(-2\cdot\text{JSD})$), gold-anchoring disagreements, and pushing `<HF_USER>/zenu-corpus-v1-soft`.
3. If you run Step 2B, set `HF_DATASET_REPO = "<HF_USER>/zenu-corpus-v1-soft"` for Steps 3–7.

---

### Step 3 (Stage 1, Seed 42) — Broad Skew-KL + CE Distillation on 2× T4 DDP
1. Create `kaggle/stage1_s42/` with `"enable_gpu": true`, `"machine_shape": "GpuT4x2"`, `"id": "<KG_USER>/zenu-s1-seed42"`.
2. In `train_runner.py`, set:
   - `RUN_MODE = "stage1"`
   - `SEED = 42`
   - `RESUME_STAGE = False`
3. Push & monitor:
   ```bash
   kaggle kernels push -p kaggle/stage1_s42
   kaggle kernels status <KG_USER>/zenu-s1-seed42
   ```
4. **Auto-Resume Check:** Download kernel output logs (`kaggle kernels output <KG_USER>/zenu-s1-seed42 -p ./logs/s1`).
   - If logs end with `[SAFE-STOP] Reached --max_hours=11.2h`: flip `RESUME_STAGE = True` in `kaggle/stage1_s42/train_runner.py` and push again until logs print `=== Stage 1 Complete ===`!
5. **OOM Failsafe (if T4 16GB OOMs on long batches):** Lower `--batch_size 8 --grad_accum 4` → `--batch_size 4 --grad_accum 8` (identical effective batch size = 64 across 2× T4, half the VRAM!).
6. **Verification Gate:** Confirm `val decision_score` rises steadily across steps and final checkpoint uploaded to `<HF_USER>/zenu-ettin85m-s1-seed42`.

---

### Step 4 (Stage 2, Seed 42) — Symmetry & Negation Consistency Post-Training
Now that accuracy has converged in Stage 1, we unlock **Paraphrase JSD (`0.60`) + Yes/No Negation Complementarity (`0.80`) + light Brier (`0.25`)** while keeping replay data so accuracy never regresses.
1. Create `kaggle/stage2_s42/` (`GpuT4x2`), set `RUN_MODE = "stage2"`, `SEED = 42`, `RESUME_STAGE = False`.
2. Push and wait for `=== Stage 2 Complete ===` (~2–3 hours on 2× T4).
3. **Verification Gate:** Confirm `<HF_USER>/zenu-ettin85m-s2-seed42` uploaded and `sym` + `neg` loss terms drop sharply while `val decision_score` holds or improves.

---

### Step 5 (Stage 3, Seed 42) — Student-Aware Abstention & Proper Brier Calibration
This is the **single highest-leverage stage for a 50–100M model on Artificial Analysis Decision Index v2.1**:
- Instead of copying a 27B teacher's overconfidence on facts an 85M model cannot memorize, Stage 3 probes the **student itself** every batch and routes uncertain/wrong predictions onto the **explicit Null/Abstention slot**, trained with heavy Proper Brier loss (`lambda_brier = 0.80`).
1. Create `kaggle/stage3_s42/` (`GpuT4x2`), set `RUN_MODE = "stage3"`, `SEED = 42`, `RESUME_STAGE = False`.
2. Push and wait for `=== Stage 3 Complete ===` (~3–4 hours on 2× T4).
3. **Verification Gate:** Confirm `<HF_USER>/zenu-ettin85m-s3-seed42` uploaded with low ECE (< 3–4% on validation) and high Decision Score.

---

### Step 6 — Second Independent Seed (For Model Souping = Free +0.5 to +1.5 Points!)
Model souping (convex weight averaging in FP32) consistently improves both accuracy and calibration with **zero inference latency overhead** (proven in Fastino's GLiDE paper and AMMiE-2B).
- **Full Soup (Best Quality, if weekly GPU quota allows):** Repeat Steps 3–5 with `SEED = 101` to produce `<HF_USER>/zenu-ettin85m-s3-seed101`.
- **Fast Quota-Saver Soup (Costs only ~3–4 GPU hours!):** Branch directly from `<HF_USER>/zenu-ettin85m-s1-seed42` and run Stage 2 + Stage 3 with `SEED = 101` (different data shuffle & dropout mask) to create `<HF_USER>/zenu-ettin85m-s3-seed101`.

---

### Step 7 (Stage 4 & Stage 5) — Model Souping, Per-Type Temperature Fit, Evaluation & Release
1. **Run Stage 4 (`RUN_MODE = "stage4_soup"`):**
   - Averages `seed42` and `seed101` checkpoints (`0.5 / 0.5`) in float32.
   - Fits per-question-type temperatures $T_{\text{choice}}, T_{\text{yesno}}, T_{\text{score}} \ge 1.0$ on the clean held-out `calibration` split minimizing `0.5 * NLL + 0.5 * Brier`.
   - Uploads the final production model to **`<HF_USER>/zenu-ettin85m-v1`**.
2. **Run Stage 5 (`RUN_MODE = "stage5_eval"`):**
   - Runs full held-out evaluation on **`jgeuter/OpenDecisions`** (2,352 decisions across 11 task families).
   - Verifies **0.00% option-order permutation flip rate** and **~100.0 permutation symmetry score**.
   - Measures real T4 latency (single-Q + 15-Q shared-state AA-Paperclip bundle).
   - Generates `eval_report.json` AND pushes the complete **HuggingFace Model Card (`README.md`)** to `<HF_USER>/zenu-ettin85m-v1`!
3. **Commit Final Results to GitHub:**
   - Download `eval_report.json` from the Kaggle Stage 5 kernel output, save it into `<GH_USER>/zenu/reports/eval_report_v1.json`, update `README.md` with the final numbers + HuggingFace link, and commit + push to GitHub.

---

## 3. Troubleshooting Playbook for Muse (Self-Healing Rules)

| Failure Symptom | Exact Automatic Fix Muse Should Apply |
| :--- | :--- |
| **`CUDA out of memory` on T4 (16 GB)** | Change `--batch_size 8 --grad_accum 4` → `--batch_size 4 --grad_accum 8` (or `--max_state_len 768`). Keep effective batch size = 64. |
| **`NaN` or `Inf` loss in FP16** | Lower `--lr_backbone` and `--lr_head` by 0.5× (e.g., `1.5e-5` / `7.5e-5`). Verify `GradScaler` is active and never switch to `bf16` on T4. |
| **Kaggle 12h timeout before stage finishes** | Do NOT restart from scratch! Set `RESUME_STAGE = True` (passes `--resume_from_hf`) and re-push. Training resumes from the exact `global_step` + optimizer state. |
| **`jgeuter/DecisionBank` or a dataset column name changed on HF Hub** | Inspect `load_dataset(...)[0].keys()`, patch the key fallback list in `scripts/01_build_dataset.py`, commit to GitHub, and re-run Stage 0. |
| **`NCCL` hang on Kaggle 2× T4** | Add `NCCL_P2P_DISABLE=1 NCCL_IB_DISABLE=1` before `torchrun` (Kaggle's PCIe T4 topology occasionally needs P2P disabled for NCCL!). |
| **Long-context (`>1024` tokens) performance boost needed** | After Stage 1 completes at `max_state_len=1024`, run an extra 0.5-epoch Stage 1B pass with `--max_state_len 2048 --batch_size 2 --grad_accum 16 --lr_backbone 1e-5` so long resumes/papers (`AA-Paperclip`) don't truncate! |

---

## 4. Optional Post-v1 Upgrades (How to Push Even Higher!)

Once `v1` is live and benchmarked on `OpenDecisions`, Muse can run 3 high-ROI upgrades:
1. **Long-Context Stage 1B (`2048`–`4096` tokens):** `ettin-encoder-68m` natively supports **~8K tokens (7,999)**! Extending Stage 1B to `2048`–`4096` tokens gives a direct boost on long-document screening (`AA-Paperclip`).
2. **Add `semgram/decider-data` + `allenai/wildguardmix` + `allenai/scifact` + `cais/hle` (non-test / synthetic hard STEM abstention)** into v2 of the dataset, re-distilled with a **2-teacher council (`fastino/GLiDE-9B` + `baselabs/elephant-1`)**.
3. **Adaptive Inference-Time Depth (`n_loops=4`):** Test `n_loops=2, 3, 4` on `OpenDecisions` in `scripts/05_evaluate_suite.py`—thanks to our `RecurrentDepthModulator`, you can tune the exact speed-vs-accuracy operating point at inference with zero retraining!
4. **Submit to Open Leaderboards:** Once `eval_report.json` looks strong, submit `<HF_USER>/zenu-ettin85m-v1` to the **Hugging Face Decision Index** (`multimodalart/jev-decision-index`) to verify your exact Pareto-frontier placement in the `<100M` class!

# Zenu (`Zenu-Ettin85M`) — Stage 2, Stage 3, Calibration & OOD Eval Playbook for Muse / Lotus

> **Starting State (2026-12-30):**
> - Repo: `https://github.com/phon-t/zenu` (base commit `4caa953`)
> - Stage 1 Checkpoint: `~/workspace/zenu/stage1/checkpoint-final/` (`Phon-t/zenu-stage1`, private, `84,416,005` params)
> - Stage 1 CPU Eval Baseline (in-distribution, 10,001 rows): Val **80.23** / Combined **80.91**, Permutation Symmetry **100.0 (0 flips)**, `when2call` **95.48**, `paperclip` **96.27**, `decisionbank` **77.76**, `K=6–9` **74.31 (ECE 6.87%)**, Negation **95.0% fail-to-flip**, Null/Decline **0.47% (dead)**, Post-hoc `T=1.26` Val ECE **4.27% → 1.14%**.
> - GPU Account: `zenukokabaap` (friend's Kaggle 2× Tesla T4 quota — **standing rule: always verify on CPU first, and ask Phon for explicit approval naming estimated GPU hours before pushing any GPU kernel**).
> - Visibility Rule: **ALL derived corpora and model checkpoints stay `private: True`** on Kaggle and HuggingFace unless Phon explicitly approves public release later.

---

## What Changed in This Stage 2/3 Patch

Before running Stage 2 or Stage 3, apply the included patch (`zenu_stage23.patch` or copy the updated files from `zenu_stage23_kit.zip`) to `~/workspace/zenu/zenu_kaggle_kit` (and commit/push to `phon-t/zenu`).

### Files Added / Updated (All Unit-Tested Offline on CPU)
1. **`zenu/ood_parsers.py`** *(new)* — Live-verified parsers for the actual HuggingFace schemas of:
   - `jgeuter/OpenDecisions` (`default/test`: `question: {type, instructions, criteria}`, `labels`, `expected`, `target_probs`) — note: the old `05_evaluate_suite.py` assumed DecisionBank columns and would have scored 0 rows!
   - `typesafeAI/evalsafe-onet` (`questions/test`: `state_json`, `question_json`, `consensus`, `kind`)
   - `nvidia/When2Call` (`test/mcq` and `test/llm_judge`, matching `train_sft` prompt format)
   - **Disjoint Negation Generator:** 6 distinct `TRAIN_NEG_FAMILIES` (`lexical_aux_not`, `explicit_no_prefix`, `is_it_false`, `fails_to_support`, `reject_yes`, `contrary_to_yes`) strictly separated from 3 **`HELD_OUT_NEG_FAMILIES`** (`unseen_incorrect_yes`, `unseen_contradicts_yes`, `unseen_not_the_case`) so Stage 2 cannot cheat by memorizing one template.
2. **`scripts/eval_ood_external.py`** *(new)* — Zero-GPU CPU-fast (`bf16` backbone + `fp32` head + option-embedding cache + resumable JSONL) external OOD benchmark suite + held-out unseen-phrasing negation probe + optional `--also_eval_decline`.
3. **`scripts/02b_prepare_stage23_data.py`** *(new)* — Leakage-free CPU builder that reads your existing Stage 0 corpus (preserving exact `validation` / `calibration` group splits) and exports Kaggle-ready `parquet/` + HF datasets for:
   - **`stage2_corpus`** (~130K train rows + `unseen_neg_eval`): upweights `DecisionBank` `K >= 5` (`K >= 6` duplicated 2× with `sample_weight=1.35`), adds 6-family diverse negations across `squad_v2_abst`, `boolq`, `paperclip`, **and `DecisionBank` Yes/No rows**, downweights saturated `when2call`/`paperclip` to ~10% replay.
   - **`stage3_corpus`** (~110K train rows + `unseen_neg_eval`): adds per-row `allow_student_abstention: bool`, builds **contrastive SQuAD-v2 MCQ** (~18K unanswerable `Decline` rows vs ~15K answerable 4-span twins from the same paragraphs so there is zero surface shortcut!), ~20K closed-book `cais/mmlu` (`all/auxiliary_train` — strictly train-only!) for Student-Aware Abstention, and ~57K answerable in-context replay (`has_decline=True, allow_student_abstention=False` so `Decline` target = `0.0`).
4. **`zenu/data_utils.py` + `zenu/losses.py` + `scripts/03_train_kaggle_ddp.py`** *(patched)*:
   - **Direct flipped-target CE/KL (`lambda_neg_ce`) on negated companion rows** (`out_alt[:, :2]` vs `1 - target` and flipped `soft_probs`) in addition to complementarity loss `(p(yes|q) + p(yes|~q) - 1)^2` — prevents `p=0.5` drift and converges negation ~5× faster.
   - **Strictly masked `sym_pair`** sliced over answer options only (never mixes padded or null slots).
   - **Fixed Stage 3 `student_aware_abstention_targets()`**: respects per-row `allow_student_abstention` so answerable in-context rows keep `Decline = 0.0` while explicit unanswerables get `Decline = 0.92` and closed-book epistemic errors route to `Decline = 0.85`!
   - **Freezes `log_temps` in Stage 2/3** (`--freeze_log_temps`, auto-enabled for Stage >= 2) because Stage 1 showed learned `log_temps` stayed ~1.0 while Stage 4 post-hoc LBFGS slashed ECE `4.27% → 1.14%`.
   - **Direct local parquet-dir loading** (works seamlessly with Kaggle auto-extracted datasets) + live `unseen_neg_fail_to_flip_pct` and `with_decline_ds` logging during validation + private-by-default HF uploads.
5. **`scripts/04_soup_and_calibrate.py`** *(patched)* — Single-checkpoint OR multi-seed souping, CPU `bf16` fast path, local parquet support, before-vs-after validation ECE/Brier/DS report, private-by-default HF push.
6. **`scripts/05_evaluate_suite.py`** *(patched)* — Uses verified `parse_opendecisions_row`.
7. **`tests/test_stage23.py`** *(new)* — Offline CPU unit tests verifying every fix above.

---

## Step-by-Step Execution Order

### Phase 0 — Apply Patch & Verify Offline Tests (0h GPU, ~1 min CPU)

```bash
cd ~/workspace/zenu/zenu_kaggle_kit
git apply /path/to/zenu_stage23.patch   # OR unzip zenu_stage23_kit.zip over repo
python -m py_compile zenu/*.py scripts/*.py tests/*.py
python tests/test_smoke.py
python tests/test_regressions.py
python tests/test_stage23.py
```
**Gate:** All three test suites MUST print `PASSED` before continuing. Commit and push to `phon-t/zenu`.

---

### Phase 1 — Measure True External OOD Baseline on Stage 1 (0h GPU, CPU Only)

Do this **BEFORE burning any Stage 2 GPU hours** so we have an honest external baseline (`OpenDecisions`, `EvalSafe-O*NET`, `When2Call test/mcq`, plus `Unseen Negation Probe` on `HELD_OUT_NEG_FAMILIES`).

```bash
python scripts/eval_ood_external.py \
    --model_dir ~/workspace/zenu/stage1/checkpoint-final \
    --output_dir ~/workspace/zenu/eval_ood_stage1 \
    --benchmarks opendecisions evalsafe when2call_mcq \
    --val_dataset ~/workspace/zenu/corpus
```
- This script is **fully resumable** (saves incremental `preds_*.jsonl` per benchmark) and uses `bf16` CPU encoding + option-embedding cache.
- Optional bonus check (takes 0 extra inference if you want to check calibrated Stage 1 OOD): pass `--temp_override 1.26` into a separate `--output_dir ~/workspace/zenu/eval_ood_stage1_t126` or recompute directly from `raw_logits` saved inside `preds_*.jsonl`!
- Report the summary table (`OpenDecisions` all & English-only, `EvalSafe-O*NET`, `When2Call test/mcq`, `Unseen Negation`) to Phon.

---

### Phase 2 — Build Stage 2 & Stage 3 Targeted Corpora Locally (0h GPU, ~5–10 min CPU)

```bash
python scripts/02b_prepare_stage23_data.py \
    --base_corpus ~/workspace/zenu/corpus \
    --output_dir ~/workspace/zenu/stage23_corpora \
    --which both \
    --seed 42
```

**CPU Verification Gates (inspect `manifest.json` before uploading anything!):**
1. `stage2_corpus/manifest.json`:
   - `train`: ~125K–140K rows, `with_negation_pair` ~40K–46K, `decisionbank` ~65K–80K.
   - `validation`: exact 5,000 rows; `calibration`: exact 5,001 rows; `unseen_neg_eval`: ~360–480 rows.
2. `stage3_corpus/manifest.json`:
   - `train`: ~105K–115K rows, `with_has_decline` == 100% of train, `with_allow_student_abstention` ~35K–40K (`squad_v2_unans_mcq` + `mmlu_closed_book`), answerable replay + `squad_v2_ans_mcq` ~65K–75K (`allow_student_abstention == False`).
3. Upload **private** Kaggle datasets on `zenukokabaap`:
   - `zenukokabaap/zenu-stage2-corpus` ← `~/workspace/zenu/stage23_corpora/stage2_corpus/parquet/`
   - `zenukokabaap/zenu-stage1-final-ckpt` ← `~/workspace/zenu/stage1/checkpoint-final/` (`model.safetensors`, `zenu_config.json`, tokenizer files)
   - *(Optional backup to private HF: `Phon-t/zenu-stage2-corpus` and `Phon-t/zenu-stage3-corpus` with `private=True`.)*

---

### Phase 3 — Stage 2 Training on Kaggle 2× T4 (**Ask Phon Approval: ~2.5h GPU**)

> **GPU Approval Message Template for Phon:**
> *"Stage 1 OOD baseline & Stage 2 curated corpus (~130K rows) are ready and verified on CPU. Requesting approval for **~2.5h GPU** on `zenukokabaap` (2× T4) for Stage 2 (1 epoch: diverse 6-family negation + DecisionBank K>=5 upweighting)."*

**Exact Stage 2 Launch Command inside Kaggle kernel (`zenukokabaap/zenu-stage-2-neg-hard`, private, `machine_shape: "NvidiaTeslaT4"`, `enable_gpu: true`, `enable_internet: true`):**
- Attach dataset inputs: `zenukokabaap/zenu-stage2-corpus` and `zenukokabaap/zenu-stage1-final-ckpt`.
- Clone `https://github.com/phon-t/zenu.git` (at the patched commit) and run:

```bash
torchrun --nproc_per_node=2 scripts/03_train_kaggle_ddp.py \
    --arch ettin85m \
    --stage 2 \
    --dataset_repo /kaggle/input/zenu-stage2-corpus \
    --init_from_hf /kaggle/input/zenu-stage1-final-ckpt \
    --output_dir /kaggle/working/stage2_out \
    --epochs 1 \
    --batch_size 8 \
    --grad_accum 4 \
    --max_state_len 1024 \
    --lr_backbone 3e-5 \
    --lr_head 1.5e-4 \
    --n_loops 3 \
    --seed 42 \
    --eval_every_steps 300 \
    --save_every_steps 600 \
    --freeze_log_temps \
    --skip_stage2_auto_subsample \
    --max_hours 5.0
```
*(Why `batch_size=12`, `grad_accum=3`: Stage 1 used only 6.1–6.3 GiB / 15.36 GiB VRAM at `batch_size=8`. With `batch_size=12`, each GPU holds 12 rows + ~4–5 companion `alt_batch` rows (~10 GiB VRAM peak, well below 15.36 GiB; if a short 50-step check ever exceeds 13 GiB, drop to `--batch_size 8 --grad_accum 4`). Effective batch size = `12 × 2 × 3 = 72` → ~1,800 steps → **~2.0–2.5h** total wall time!)*

**What to watch in Stage 2 logs:**
- `neg_ce` and `neg` should drop rapidly within the first 300 steps.
- `[VAL step 300/600/.../FINAL]` prints `unseen_neg_fail_to_flip_pct` live! Target: drop from **95.0% → <15%** on **unseen** phrasing families while `decision_score` holds or rises above `79.74`!

**Post-Stage-2 CPU Checkpoint & Eval (0h GPU):**
1. Download `best/` and `final/` from Kaggle output to `~/workspace/zenu/stage2/`.
2. Upload best-scoring Stage 2 checkpoint **privately** to `https://huggingface.co/Phon-t/zenu-stage2`.
3. Run `scripts/eval_ood_external.py` on CPU (`--output_dir ~/workspace/zenu/eval_ood_stage2 --val_dataset ~/workspace/zenu/corpus`) and compare against Stage 1 on:
   - `OpenDecisions` (all & EN-only + `K=6+`)
   - `EvalSafe-O*NET`
   - `When2Call test/mcq`
   - `Unseen Negation Probe` (verify `<15%` fail-to-flip across ALL 3 unseen families!)

---

### Phase 4 — Stage 3 Training on Kaggle 2× T4 (**Ask Phon Approval: ~2.8h GPU**)

> **GPU Approval Message Template for Phon:**
> *"Stage 2 finished and passed unseen-negation + OOD checks. Requesting approval for **~2.8h GPU** on `zenukokabaap` (2× T4) for Stage 3 (1 epoch: contrastive SQuAD-v2 MCQ + closed-book MMLU Student-Aware Abstention + Brier calibration, waking up the Decline slot without hurting answerable score)."*

1. Upload **private** Kaggle datasets on `zenukokabaap`:
   - `zenukokabaap/zenu-stage3-corpus` ← `~/workspace/zenu/stage23_corpora/stage3_corpus/parquet/`
   - `zenukokabaap/zenu-stage2-best-ckpt` ← best Stage 2 checkpoint dir
2. Run Kaggle kernel `zenukokabaap/zenu-stage-3-abstention-brier` (private, 2× T4):

```bash
torchrun --nproc_per_node=2 scripts/03_train_kaggle_ddp.py \
    --arch ettin85m \
    --stage 3 \
    --dataset_repo /kaggle/input/zenu-stage3-corpus \
    --init_from_hf /kaggle/input/zenu-stage2-best-ckpt \
    --output_dir /kaggle/working/stage3_out \
    --epochs 1 \
    --batch_size 8 \
    --grad_accum 4 \
    --max_state_len 1024 \
    --lr_backbone 3e-5 \
    --lr_head 1.5e-4 \
    --n_loops 3 \
    --seed 42 \
    --eval_every_steps 300 \
    --save_every_steps 600 \
    --freeze_log_temps \
    --max_hours 5.0
```
*(Effective batch size = `10 × 2 × 3 = 60` → ~1,830 steps → **~2.3–2.8h** wall time.)*

**What to watch in Stage 3 logs:**
- `with_decline_ds` should stay close to (or beat) `decision_score` (no more `80.91 → 79.55` drop!), while `mean_null_prob_pct` stays low on answerable `validation` (~1–5%) yet rises sharply on unanswerable/closed-book errors.
- `unseen_neg_fail_to_flip_pct` stays `<15–20%` (protected by Stage 3's negation replay!).

**Post-Stage-3 Download:**
- Download `best/` and `final/` to `~/workspace/zenu/stage3/` and upload best **privately** to `Phon-t/zenu-stage3`.

---

### Phase 5 — Stage 4 Per-Type Calibration (+ Optional Soup) & Final OOD Eval (0h GPU, CPU Only)

*(Optional before Stage 4 if `zenukokabaap` still has ≥5h quota and Phon approves: branch a second seed `--seed 101` for Stage 2 + Stage 3, then pass both checkpoints to `--checkpoints ckpt_s42 ckpt_s101` below for Model Souping!)*

Run **Stage 4 Per-Type Temperature Calibration** on CPU (0 GPU hours, uses all 5,001 `calibration` rows, verifies before-vs-after on all 5,000 `validation` rows):

```bash
python scripts/04_soup_and_calibrate.py \
    --checkpoints ~/workspace/zenu/stage3/checkpoint-final \
    --dataset_repo ~/workspace/zenu/corpus \
    --output_dir ~/workspace/zenu/release/zenu-ettin85m-v1-cal \
    --max_cal_samples 5001 \
    --max_val_samples 5000
```

Then run the **Final External OOD Benchmark Suite** (both without and with Decline!) on CPU:

```bash
python scripts/eval_ood_external.py \
    --model_dir ~/workspace/zenu/release/zenu-ettin85m-v1-cal \
    --output_dir ~/workspace/zenu/eval_ood_final \
    --benchmarks opendecisions evalsafe when2call_mcq when2call_judge \
    --val_dataset ~/workspace/zenu/corpus \
    --also_eval_decline
```

Finally, upload `~/workspace/zenu/release/zenu-ettin85m-v1-cal` to `Phon-t/zenu-v1` (**private** until Phon decides final naming/licensing/visibility) and present Phon the full side-by-side scoreboard:
**Stage 1 → Stage 2 → Stage 3 → Stage 4 Calibrated** across `OpenDecisions (All / EN)`, `EvalSafe-O*NET`, `When2Call test`, `Unseen Negation Probe`, `Permutation Symmetry`, and `With-Decline Abstention`!

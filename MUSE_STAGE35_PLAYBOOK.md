# Zenu (`Zenu-Ettin85M`) — Stage 3.5 Grounding, Generic Abstention & OOD Calibration Playbook for Muse / Lotus

> **Base Commit:** `https://github.com/phon-t/zenu` `0ce18a8` (includes all Stage 2/3 audit + DDP/eval launch fixes).
> **Starting Checkpoint:** `~/workspace/zenu/stage3_out/stage3_out/final` (step 1718; Val DS **80.34 → 80.49** / ECE **2.23%** with per-`qtype` temps; OpenDecisions **60.12** / ECE **16.86%**; Unseen Negation **5.41%** fail-to-flip / **83.33%** both-correct; Mismatched-state null AUROC **0.580**; Empty-state mean conf **77.6%**).
> **Standing Rules:** Apply **`zenu_stage35.patch` only** (never unzip over repo). Verify all tests & `manifest.json` on CPU first. Keep ALL Kaggle datasets and HF uploads **`private=True`** (verified via API, never default public helper). Confirm GPU hours with Phon before any burn on `zenukokabaap`.

---

## Why Stage 3.5 Exists (3 Live Forensic Discoveries)

Your Stage 3 calibration + grounding probe plus live HuggingFace schema checks uncovered the **exact three bottlenecks** holding back OOD benchmarks:

1. **Empty/Mismatched-State Confidence Shortcut (`77.6%` empty-state confidence, `0.580` null AUROC):**
   - Because Stage 3 only put `Decline` on SQuAD short spans and one static `"Closed-book factual knowledge question..."` string, `null_option_vec` became format-triggered, and on unfamiliar/mismatched documents Zenu fell back on `question + options` priors at ~77% confidence.
   - **Stage 3.5 Fix (`grounding_mode = 3` + `lambda_ungrounded_unif = 0.65`):** ~24K mismatched-state (65%) and empty-state (35%, 6 varied phrasings) rows drawn across **ALL formats** (`DecisionBank` choice/yesno/score, `synthetic_paperclip`, `boolq`, `mnli`, `when2call`), supervised simultaneously for:
     - `Decline = 0.88` on `[K+1]` logits (`include_null=True`), **AND**
     - **Uniform `1/K` distribution** (`0.5*KL + 0.5*Brier`) on answer-only `[:K]` logits (zero extra forward passes!) so even with `include_null=False` (like `OpenDecisions` / `EvalSafe`), Zenu stops outputting 77% confidence when evidence is missing/unfamiliar!
2. **`When2Call test/mcq` User-Query Truncation (`53.22` DS / `39.52%` ECE vs `95.48` in-dist):**
   - Live inspection showed **29% of `When2Call test/mcq` rows have `tools` > 3,200 chars (up to 7,544 chars!)**, and `Available Tools:` was placed *before* `Conversation:\nuser: ...`, chopping off the user's question at `max_state_len=1024`!
   - **Stage 3.5 Fix:** `zenu/ood_parsers.py` now puts **`Conversation:` FIRST and `Available Tools:` SECOND** for `train_pref`, reformatted `train_sft`, and `test/mcq` + ingests `nvidia/When2Call` `train_pref/train` (balanced across `tool_call`, `request_for_info`, `cannot_answer`).
3. **`EvalSafe-O*NET` 60% Document Truncation (`53.33` DS / `35.25%` ECE):**
   - Live inspection showed **100/100 `EvalSafe-O*NET` reports are ~10,040 chars (~2,300 tokens)**! At `max_state_len=1024`, Zenu only read the first ~40% of every report.
   - **Stage 3.5 Fix:** Train Stage 3.5 at **`--max_state_len 1536`** (Stage 3 used only 7.3 / 15.4 GiB VRAM at 1024; `ettin-encoder-68m` natively supports 8,192 tokens) and evaluate `EvalSafe-O*NET` at **`--evalsafe_max_len 2560`**!
4. **Cut Answerable SQuAD-MCQ Over-Abstention (`14.0% → <2%`):**
   - Rebalances contrastive SQuAD-v2 MCQ to **15,000 answerable (`sample_weight=1.35`, `Decline=0.0`)** vs **9,000 unanswerable (`Decline=0.92`)**, softens hard-only answerable peak to `0.92`, and uses 6 varied minimal states on 8,000 closed-book MMLU `auxiliary_train` rows.

---

## Step-by-Step Execution Order

### Phase 0 — Save Stage 3 Calibrated Backup & Pull 2 Free Diagnostics (0h GPU, CPU Only)

Before starting Stage 3.5, lock in your verified Stage 3 checkpoint as a clean fallback:
1. Bake the already-measured per-`qtype` temperatures (`log_temps = [0.3035, 0.1457, 0.4702]`, effective `choice=1.355, yesno=1.157, score=1.600`) into a copy `~/workspace/zenu/stage3_cal/` and upload **privately** (`private=True` verified via HF API) to `Phon-t/zenu-stage3-cal`.
2. From existing cached Stage 1/3 eval JSONs (0 inference): report `OpenDecisions` **`english_only`** vs non-English score, and `When2Call test/mcq` per-class recall.

---

### Phase 1 — Apply `zenu_stage35.patch` & Verify All 4 Offline Test Suites (0h GPU, ~1 min CPU)

```bash
cd ~/workspace/zenu/zenu_kaggle_kit
git apply --check /path/to/zenu_stage35.patch
git apply /path/to/zenu_stage35.patch
python -m py_compile zenu/*.py scripts/*.py tests/*.py
python tests/test_smoke.py
python tests/test_regressions.py
python tests/test_stage23.py
python tests/test_stage35.py
```
**Gate:** All 4 test suites must print `PASSED`. Commit and push to `phon-t/zenu`.

---

### Phase 2 — Build Stage 3.5 Corpus Locally & Verify Manifest (0h GPU, ~5–8 min CPU)

```bash
python scripts/02c_prepare_stage35_data.py \
    --base_corpus ~/workspace/zenu/corpus \
    --output_dir ~/workspace/zenu/stage35_corpus \
    --seed 42
```

**Manifest Verification Gates (built-in assertions + manual check of `manifest.json`):**
- `train`: **~105K–110K rows**
  - `by_grounding_mode["3"]` (mismatched/empty ungrounded): ~23K–24K across `decisionbank`, `synthetic_paperclip`, `boolq`, `mnli`, `when2call`
  - `by_grounding_mode["1"]` (unanswerable SQuAD MCQ): ~9K
  - `by_grounding_mode["2"]` (varied closed-book MMLU aux): ~8K
  - `by_grounding_mode["0"]` (answerable replay + 15K answerable SQuAD MCQ + 10K–11K Conversation-first When2Call + 26K DecisionBank + 16K diverse negations): ~65K–69K
  - `synthetic_paperclip > 0` and zero `group_id` overlap with `validation`/`calibration` (asserted automatically!).
- `validation`: 5,000 | `calibration`: 5,001 | `unseen_neg_eval`: ~444 | `grounding_eval`: 400 (200 grounded + 200 mismatched/empty twins).

**Upload Private Kaggle Datasets on `zenukokabaap`:**
1. `zenukokabaap/zenu-stage35-corpus` ← `~/workspace/zenu/stage35_corpus/parquet/` (private)
2. `zenukokabaap/zenu-stage3-final-ckpt` ← `~/workspace/zenu/stage3_out/stage3_out/final/` — **ship `model.safetensors` as `model.bin` (per Stage 2 v1 lesson!)**, have runner rename back to `model.safetensors` and assert exact byte size `337,683,924` B before launching!

---

### Phase 3 — Stage 3.5 Training on Kaggle 2× T4 (**Estimated: ~2.8–3.1h GPU**)

> **GPU Pricing Check (grounded in Stage 3 measured `5.05 s/step` at `1024` ctx, peak VRAM `7.28 GiB`):**
> - ~108K rows / 64 per step = **~1,685 steps** (1 epoch).
> - At `--max_state_len 1536` (dynamic batch padding only stretches batches containing a long doc): **~5.8–6.3 s/step → ~2.7–3.0h**, peak VRAM **~9–11 GiB / 15.36 GiB**. *(If VRAM ever exceeds 13 GiB or step time >7 s, `--max_state_len 1280` is a safe fallback.)*

**Exact Stage 3.5 Launch Command inside Kaggle kernel (`zenukokabaap/zenu-stage-35-grounding`, private, `machine_shape: "NvidiaTeslaT4"`, `enable_gpu: true`, `enable_internet: true`):**

```bash
torchrun --nproc_per_node=2 scripts/03_train_kaggle_ddp.py \
    --arch ettin85m \
    --stage 35 \
    --dataset_repo /kaggle/input/zenu-stage35-corpus \
    --init_from_hf /kaggle/working/stage3_ckpt_unpacked \
    --output_dir /kaggle/working/stage35_out \
    --epochs 1 \
    --batch_size 8 \
    --grad_accum 4 \
    --max_state_len 1536 \
    --lr_backbone 3e-5 \
    --lr_head 1.5e-4 \
    --n_loops 3 \
    --seed 42 \
    --eval_every_steps 300 \
    --save_every_steps 600 \
    --freeze_log_temps \
    --max_hours 5.0
```

**What to watch live in `[VAL step 300 / 600 / ... / FINAL]`:**
- `grounding_null_auroc`: should jump from **0.580 → 0.85–0.93+**!
- `ungrounded_mean_conf_pct`: should drop sharply from **~77% → ~30–45%**!
- `decision_score` & `with_decline_ds`: both should stay **~79–80+** (with `mean_null_prob_pct` quiet at ~0.2–2% on answerable val).
- `unseen_neg_fail_to_flip_pct`: should remain **<6–8%** (protected by negation replay!).

Download both `best/` and `final/` to `~/workspace/zenu/stage35_out/`.

---

### Phase 4 — Stage 4 Per-`qtype` Calibration + Full OOD & Grounding Verification (0h GPU, CPU Only)

1. **Fit & bake per-`qtype` temperatures on `calibration` (5,001 rows) and verify on `validation` (5,000 rows):**
```bash
python scripts/04_soup_and_calibrate.py \
    --checkpoints ~/workspace/zenu/stage35_out/final \
    --dataset_repo ~/workspace/zenu/corpus \
    --output_dir ~/workspace/zenu/release/zenu-v1-stage35-cal \
    --max_cal_samples 5001 \
    --max_val_samples 5000 \
    --max_state_len 1536
```
*(Also compare `best` vs `final` on val + `grounding_eval` if they differ meaningfully.)*

2. **Run Final External OOD Board + Grounding Probe (CPU, resumable):**
   - `OpenDecisions` (2,352, report BOTH `overall` and `english_only`!)
   - `When2Call test/mcq` (now Conversation-first at `max_state_len=1536`!)
   - `EvalSafe-O*NET` (at `--evalsafe_max_len 2560` — even a 1,500-row stratified slice first if full 7,500 CPU time is long, then full!)
   - `Unseen Negation Probe` (444 rows, `HELD_OUT_NEG_FAMILIES`)
   - Your **Abstention & Grounding Probe** (verify: SQuAD answerable MCQ over-abstention dropped from `14% → <3%`, mismatched-state AUROC jumped `0.58 → >0.85`, empty-state mean confidence dropped `77.6% → ~35–45%`!).

```bash
python scripts/eval_ood_external.py \
    --model_dir ~/workspace/zenu/release/zenu-v1-stage35-cal \
    --output_dir ~/workspace/zenu/eval_ood_stage35_cal \
    --benchmarks opendecisions when2call_mcq evalsafe \
    --max_state_len 1536 \
    --evalsafe_max_len 2560 \
    --val_dataset ~/workspace/zenu/corpus \
    --also_eval_decline
```

3. Upload the verified final release checkpoint **privately** (`private=True` verified via HF API) to `Phon-t/zenu-v1-cal` and report the complete **Stage 1 → Stage 3 Cal → Stage 3.5 Cal** scoreboard to Phon!

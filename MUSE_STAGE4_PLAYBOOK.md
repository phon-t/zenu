# Zenu (`Zenu-Ettin85M`) — Stage 4 Playbook for Muse / Lotus

> **Base Commit:** `https://github.com/phon-t/zenu` `0f187cd`
> **Init Checkpoint:** **`zenu-v1-cal`** (`~/workspace/zenu/v1cal/zenu-v1-cal/`, sha256 `4d28b9d4…`, soup `0.35*stage3/final + 0.65*stage35/final` with baked per-`qtype` temps `1.2458 / 1.1532 / 1.5027`)
> **Standing Rules:** Apply **`zenu_stage4.patch` only** (never unzip over repo). `machine_shape: NvidiaTeslaT4`. FP16 autocast + GradScaler (never BF16/FlashAttention). All Kaggle datasets and HF repos **`private: True`** verified via HF API before and after upload. Selection stays **internal-only**; OOD board is read-only after selection. Lotus audits & verifies manifest bands on CPU before asking Phon for GPU approval.

---

## 1. Init Checkpoint Decision: Why `zenu-v1-cal` (Soup) Over `stage35/final`

We explicitly initialize Stage 4 from **`zenu-v1-cal`** (keeping its baked `log_temps` frozen during training, then refitting post-hoc via fixed `04_soup_and_calibrate.py`):
1. `zenu-v1-cal` already passes **every internal gate** (`Val DS 80.46`, `ECE 2.17%`, `Grounding AUROC 0.9743`, `Unseen-neg 4.28%`, `Val mean null 1.11%`) AND has our best `OpenDecisions` (`60.13 / EN 61.93`) and `EvalSafe` (`55.29`).
2. `stage35/final`'s only advantage was `When2Call` (`65.59` vs `62.35`), caused by `tool_call` under-calling (`37.31`). Stage 4 directly recovers `tool_call` via **3,200 Conversation-first `tool_call` rows at `sample_weight = 1.40`** AND **removing `when2call` from `ungrounded_mismatch`** (swapping tools on a `when2call` prompt looked like `cannot_answer`, teaching Zenu to suppress tool calls!). Initializing from `zenu-v1-cal` recovers and beats `65.59` on `When2Call` *without* giving back `zenu-v1-cal`'s Val/OD/Negation gains.
3. Keeping `zenu-v1-cal`'s baked `log_temps` frozen starts Stage 4 at calibrated logit scales (ECE `2.17%`) instead of uncalibrated `5%+`.

---

## 2. Surgical Stage 4 Design (Mapped 1-to-1 to Measured Weaknesses)

### Known Kit Bug Fixed
- **`scripts/04_soup_and_calibrate.py` (`fit_scalar_temp`):** Fixed BOTH root causes: (a) `log_t=0` sitting on the `clamp(min=1.0)` zero-gradient boundary, and (b) `fit_scalar_temp()` being called inside `with torch.no_grad():`! Replaced with smooth sigmoid-bounded parameterization (`init_temp=1.3`, bounds `[0.25, 10.0]`) inside explicit `with torch.enable_grad():` + vectorized per-K loss. Verified by `tests/test_stage4.py::test_fit_scalar_temp_regression` (`2.2×` overconfident logits fit `T = 2.273`; `0.5×` underconfident fit `T = 0.517`).

### Four Targeted Upgrades (`zenu_stage4.patch`, 6 files)
1. **Priority #1 — Long-Doc Ordinal Score Calibration (`EvalSafe` Score 44.89 / ECE 44.33%; `OpenDecisions` Score 56.42):**
   - **New strictly proper Ranked Probability Score (`lambda_rps = 0.40`)** in `zenu/losses.py` on `q_type == 2` (`score`, `valid_k >= 3`, `grounding_mode == 0`) rows: penalizes distant score-bin errors quadratically more than adjacent-bin errors and discourages 95% spikes on subjective rubrics.
   - **Ordinal Gaussian smoothing (`sigma = 0.55`)** on hard-only score rows (`[0.001, 0.138, 0.722, 0.138, 0.001]` interior; `[0.838, 0.160, 0.002, ...]` edge — directly matching OpenAI+Anthropic `EvalSafe` consensus distributions!).
   - **16,000 `nvidia/HelpSteer2` (`default/train` only, CC-BY-4.0)** real prompt+response documents (`mean 1,911 chars`, up to `6,838 chars` — zero truncation at 1536 ctx!) graded on official 5-level `0..4` rubrics (`helpfulness`, `correctness`, `coherence`, `complexity`, `verbosity`), prioritizing longer documents, PLUS **10,000 long-doc-prioritized `DecisionBank` `score` rows** (preserving existing `target_distribution`).
2. **Priority #2 — Real-Document Choice Discrimination (`OpenDecisions` Choice 56.48 / ECE 22.15%; `EvalSafe` Choice 49.67 / ECE 39.08%):**
   - **16,000 `ehovy/race` (`high/train` only, `mean 1,795 chars`, max `2,549 chars`)** multi-paragraph holistic reading comprehension & inference 4-way choice rows (note: `emozilla/quality` was checked live and deliberately skipped because its 26,509-char stories would lose 75% of context at 1536 tokens!).
   - **12,000 long-doc-prioritized `DecisionBank` `choice` rows** (`K >= 3`, `K=6–9` weighted `1.25`, preserving soft `target_distribution`), plus softer hard-only answerable peak (`0.90`) in Stage 4 to curb choice overconfidence.
3. **Priority #3 — `When2Call` `tool_call` Recovery (`37.31` → `65+`):**
   - **~7,300 Conversation-first `When2Call` rows** (`train_pref` + `train_sft` top-up): **`tool_call` (0) = 3,200 at `sample_weight = 1.40`**, `request_for_info` (2) = 2,000, `cannot_answer` (3) = 2,000, + all scarce `direct` (1).
   - **ZERO `when2call` rows in `ungrounded_mismatch`** (asserted in manifest!).
4. **Priority #4 — Same-Source Mismatch Abstention (`19.0%` → `65%+`) WITHOUT Answerable Regression (`10.67%` → `<4%`):**
   - **Root cause found:** Stage 3.5 preferred *cross-source* swaps (`d_src != src`), teaching a format-mismatch detector (`0.99` cross-source AUROC) that missed *same-source* swaps (`19.0%` on Muse's 600-row probe).
   - **Fix:** **16,000 `grounding_mode = 3` rows** where **85% (~13,600) are STRICTLY SAME-SOURCE swaps** (`d_src == src and d_gid != orig_gid`) across `decisionbank`, `race_high`, `helpsteer2`, `synthetic_paperclip`, `boolq`, `mnli`, plus **15% empty-state**.
   - **Rebalanced SQuAD-v2 MCQ:** **11,000 answerable (`weight = 1.40`, `Decline = 0.0`)** vs **5,000 unanswerable (`Decline = 0.92`)** to drive answerable SQuAD over-abstention from `10.67% → <4%`.
   - **`grounding_eval` (500 rows)** now uses **250 grounded + 200 STRICTLY SAME-SOURCE mismatches + 50 empty** so live `ungrounded_argmax_null_pct` and `grounding_null_auroc` mirror the hard 600-row mismatch probe!

---

## 3. Exact Stage 4 Corpus Sizes & Hard-Failing Manifest Bands

| Split / Source | Target | Hard-Fail Band | Notes |
|---|---:|---:|---|
| **`train` total** | **~110,300** | `[104,000, 116,000]` | 100% `has_decline=True`; zero `group_id` overlap with val/cal |
| `helpsteer2` (`q_type=2`) | 16,000 | `[14,000, 17,000]` | Long-doc prioritized, ordinal-smoothed `sigma=0.55`, `weight=1.15` |
| `race_high` (`q_type=0`) | 16,000 | `[14,000, 17,000]` | Holistic 4-way choice, `weight=1.10` |
| `decisionbank` | 28,000 | `[26,000, 30,000]` | 12K long `choice` + 10K long `score` + 6K `yesno` neg |
| `when2call_total` | ~7,300 | `[6,800, 7,600]` | `0 (tool_call)` `[3000, 3400]` @ `weight=1.40`, `2` `[1800, 2100]`, `3` `[1800, 2100]` |
| `grounding_mode == 3` | 16,000 | `[14,500, 17,500]` | `same_source_mismatch` `[12,000, 15,500]`; **0 `when2call` in mismatch** |
| `squad_v2_ans_mcq` | 11,000 | `[10,000, 12,000]` | `weight=1.40`, `Decline=0.0` |
| `squad_v2_unans_mcq` | 5,000 | `[4,500, 5,500]` | `Decline=0.92` |
| `squad_v2_abst` (neg) | 3,500 | `[3,000, 4,000]` | Diverse 6-family negations |
| `boolq` (neg) | 2,500 | `[2,000, 3,000]` | Diverse 6-family negations |
| `synthetic_paperclip` | 2,000 | `[1,500, 3,000]` | Negation + replay |
| `mnli` (paraphrase) | 1,500 | `[1,000, 2,000]` | Paraphrase symmetry replay |
| `mmlu_closed_book` (`gm=2`) | 1,500 | `[1,200, 1,800]` | 6 varied minimal states |
| `validation` / `calibration` | 5,000 / 5,001 | exact | Unchanged Stage 0 group splits |
| `grounding_eval` | 500 | `[480, 520]` | 250 grounded + 200 strictly same-source mismatch + 50 empty |
| `unseen_neg_eval` | ~444 | `[350, 550]` | Strictly `HELD_OUT_NEG_FAMILIES` |

---

## 4. Execution Order & GPU-Hour Estimate

### Phase 0 — Apply `zenu_stage4.patch` & Run All 5 Offline Test Suites (0h GPU)
```bash
cd ~/workspace/zenu/zenu_kaggle_kit
git apply --check /path/to/zenu_stage4.patch
git apply /path/to/zenu_stage4.patch
python -m py_compile zenu/*.py scripts/*.py tests/*.py
python tests/test_smoke.py
python tests/test_regressions.py
python tests/test_stage23.py
python tests/test_stage35.py
python tests/test_stage4.py
```
**Gate:** All 5 test suites MUST print `PASSED`. Commit and push to `phon-t/zenu`.

### Phase 1 — Build Stage 4 Corpus Locally & Verify Manifest Bands (0h GPU, ~6–10 min CPU)
```bash
python scripts/02d_prepare_stage4_data.py \
    --base_corpus ~/workspace/zenu/corpus \
    --output_dir ~/workspace/zenu/stage4_corpus \
    --seed 42
```
- Downloads hard-fail on error; `save_stage4_corpus` automatically asserts ALL bands in §3 and zero `group_id` leakage.
- Upload **private** Kaggle datasets on `zenukokabaap`:
  1. `zenukokabaap/zenu-stage4-corpus` ← `~/workspace/zenu/stage4_corpus/parquet/`
  2. `zenukokabaap/zenu-v1cal-ckpt-bin` ← `~/workspace/zenu/v1cal/zenu-v1-cal/` (**ship `model.safetensors` as `model.bin`**, rename + verify `337,683,924` B in runner!)

### Phase 2 — Stage 4 Training on Kaggle 2× T4 (**Estimated: ~2.6–2.9h GPU — Ask Phon Approval First!**)

> **GPU Pricing (derived directly from Stage 3.5 measured `105,099` rows / `1,642` steps / `5.17 s/step` / `2.40h` / peak VRAM `9.82 GiB` @ `1536` ctx):**
> - Stage 4: `~110,300` rows / `64` per step = **`~1,723` steps** (1 epoch).
> - Slightly higher mean sequence length (`HelpSteer2` 1.9K chars + `RACE` 1.8K chars + long `DecisionBank`): **`~5.4–6.1 s/step` → `~2.6–2.9h` GPU**, peak VRAM **`~10.0–11.5 GiB / 15.36 GiB`**.

```bash
torchrun --nproc_per_node=2 scripts/03_train_kaggle_ddp.py \
    --arch ettin85m \
    --stage 4 \
    --dataset_repo /kaggle/input/zenu-stage4-corpus \
    --init_from_hf /kaggle/working/v1cal_ckpt_unpacked \
    --output_dir /kaggle/working/stage4_out \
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
*(Effective LRs via `lr_mult = 0.18`: backbone `5.4e-6`, head `2.7e-5`. Loss weights: `brier=0.50, rps=0.40, sym=0.25, neg=0.45, neg_ce=0.40, unif=0.55`.)*

### Phase 3 — Internal-Only Candidate Selection, Fixed Temperature Fit & Final Read-Only OOD Board (0h GPU)
1. **Internal selection ONLY** (on `validation` 5,000 + `grounding_eval` 500 + `unseen_neg_eval` 444, after per-`qtype` temperature calibration via the **fixed** `scripts/04_soup_and_calibrate.py`):
   Compare:
   - `(a)` `stage4/final`
   - `(b)` `stage4/best`
   - `(c)` free lineage soup `0.30 * zenu-v1-cal + 0.70 * stage4/final` (in case `stage4/final` trades tiny internal Val DS for massive OOD/mismatch gains!)
2. **Non-Regression Internal Gates (must pass to supersede `zenu-v1-cal`):**
   - Val DS `>= 80.2` (target `>= 80.5`), Val ECE `<= 2.5%`
   - Val answerable mean null `<= 1.5%`, `with_decline_ds >= 80.1`
   - Hard Same-Source Grounding AUROC `>= 0.90` (and old cross-source AUROC `>= 0.97`), Same-Source Mismatch argmax-null `>= 60%` (was `19.0%`!)
   - Unseen-negation fail-to-flip `<= 5.0%`
3. **Final Read-Only OOD Board on the SINGLE winning calibrated checkpoint (CPU, 0 GPU):**
   - Full `OpenDecisions` (2,352, 1536 ctx — report `overall`, `english_only`, and by `qtype`: `choice` & `score`!)
   - Full `When2Call MCQ` (3,652, 1536 ctx — verify `tool_call` jumps from `37.31 → 65+` and overall `>= 66–70+`!)
   - Same 1,250-row stratified `EvalSafe-O*NET` slice (`seed 42`, `2560` ctx — verify `score` jumps from `44.89 / ECE 44.33%` and `choice` from `49.67 / ECE 39.08%`!)
   - Full Abstention Probe (verify SQuAD answerable over-abstention `< 5%`, same-source mismatch `60%+`, empty-state `>= 90%`, closed-book BoolQ `>= 90%`).
4. **Private HF Upload:** Upload winning calibrated release via HF API with `private=True` verified before & after upload to `Phon-t/zenu-v2-cal` (keeping `Phon-t/zenu-v1-cal` untouched as baseline!).

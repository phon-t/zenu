# Zenu — 84.4M Text-Only Decision-Native Model

**Zenu (`Zenu-85M-v2`)** is an ultra-compact (**84,416,005 parameters**, 100% text-only) single-pass decision model that returns **calibrated probability distributions** over typed decision questions (`choice`, `yes/no`, and ordinal `score`) in a single forward pass — with **mathematically exact 0.00% option-order flip rate**, strong unseen-phrasing negation consistency, and an explicit abstention (`Decline`) head.

Entirely trained from start to finish on **Kaggle Free 2× NVIDIA Tesla T4 GPUs (16 GB VRAM each)**.

- **Model Weights (Research / Non-Commercial):** [`Phon-t/Zenu-85M-v2`](https://huggingface.co/Phon-t/Zenu-85M-v2) (`CC-BY-NC-SA-4.0`)
- **Code License:** `MIT` ([`LICENSE`](./LICENSE))

---

## Key Capabilities & Measured Results (`Zenu-85M-v2`)

All external benchmarks below were evaluated strictly read-only on held-out test splits (never used for training or checkpoint selection).

| Benchmark / Capability | Decision Score | Accuracy | ECE | Notes |
|---|---:|---:|---:|---|
| **OpenDecisions** (full, `n=2,352`, 1536 ctx) | **60.24** | 46.64% | 15.18% | Includes non-English items (English backbone) |
| ↳ **OpenDecisions (English-only, `n=1,842`)** | **61.79** | 48.70%* | **11.00%** | Strongest on Yes/No (`~71 DS`) & negation pairs |
| **When2Call MCQ** (full, `n=3,652`, 1536 ctx) | **66.04** | 55.67% | **6.89%** | `tool_call` **72.46**, `cannot_answer` **69.99**, `request_for_info` **53.41** |
| **EvalSafe-O\*NET** (`n=1,250` stratified slice, 2560 ctx) | **56.96** | 46.00% | 25.99% | Long occupational reports (~10K chars): `yesno` **64.20**, `choice` **51.66**, `score` **47.06** |
| **Internal Held-Out Validation** (`n=5,000`) | **80.24** | 75.64% | **1.89%** | Group-split (zero document/state overlap with train) |
| **Option-Order Permutation Symmetry** | **100.0** | — | — | **0 / 1,800 flips (0.00%)** across 3× random orderings (architectural guarantee) |
| **Unseen-Phrasing Negation** (`n=444`, 3 held-out templates) | — | **85.1% both-ok** | — | **4.50% fail-to-flip** (down from 95.5% after Stage 1) |
| **Abstention / Grounding Probes** (`n=2,108`) | — | — | — | Empty state **99.67%** decline · Closed-book BoolQ **100%** · MMLU closed **98.33%** · Same-source mismatch **60.83%** · SQuAD unans **84.67%** (AUROC **0.954**) · SQuAD ans over-abstention **5.00%** |

*\*English-only accuracy measured on the calibrated `v1-cal` lineage baseline (`61.93 DS / 11.49% ECE`); `v2-cal` improved full `OpenDecisions` DS (`60.13 → 60.24`), full ECE (`16.25% → 15.18%`), and EN-only ECE (`11.49% → 11.00%`).*

---

## Architecture (`zenu/modeling_zenu.py`)

Zenu replaces autoregressive token generation with a **Decision-Native Set Architecture** (`84.42M` total parameters):

1. **Shared 19-layer Pretrained Bidirectional Backbone (~68.1M):** Warm-started from [`jhu-clsp/ettin-encoder-68m`](https://huggingface.co/jhu-clsp/ettin-encoder-68m) (MIT, ModernBERT-based, pretrained on 2T tokens, native ~8K context). The same encoder encodes `[question + state]` and each candidate option independently (zero extra option-encoder parameters).
2. **Looped Latent Reasoning Core (~8.5M):** 2 shared transformer layers unrolled for `T=3` recurrent traversals with **Attention Residuals (`DepthRead`)**, **Recurrent Latent Dynamics (RLD)** step modulation, and **8 continuous `[THINK]` register tokens**.
3. **Permutation-Equivariant Set-Decision Decoder (~7.8M):** 2-layer cross-attention + option-to-option self-attention block with **no positional embeddings on options**, guaranteeing mathematically exact `0.00%` option-order permutation sensitivity (`max_drift < 5e-8`).
4. **Explicit Null / Abstention Slot & Per-Type Temperature Calibration:** Learned `null_option_vec` for calibrated `Decline` probability plus post-hoc LBFGS per-`qtype` temperatures (`choice=1.1471`, `yesno=1.1852`, `score=1.2953`).

The repository also includes `ZenuScratch` (`61.35M` / `95.78M` from-scratch factorized-embedding variants) for architecture experiments.

---

## Quickstart

### Install
```bash
git clone https://github.com/phon-t/zenu.git
cd zenu
pip install -r requirements_kaggle.txt
```

### Single-Pass Decision Inference (Python)
```python
import torch
from huggingface_hub import snapshot_download
from transformers import AutoTokenizer
from zenu import ZenuEttin
from zenu.data_utils import format_state_question

ckpt = snapshot_download("Phon-t/Zenu-85M-v2")
model = ZenuEttin.load_zenu(ckpt, map_location="cpu").eval()
tokenizer = AutoTokenizer.from_pretrained(ckpt)

state = "Invoice #4821 for $1,450 from Acme Cloud. PO missing; manager sign-off attached."
question = "Should finance approve this invoice under standard procurement policy?"
options = ["Approve payment", "Hold pending PO number", "Reject as duplicate"]

sq = tokenizer(format_state_question(state, question, q_type=0), return_tensors="pt", truncation=True, max_length=1536)
oe = tokenizer(options, padding=True, truncation=True, max_length=64, return_tensors="pt")

with torch.no_grad():
    out = model(
        sq["input_ids"],
        oe["input_ids"].unsqueeze(0),
        state_q_mask=sq["attention_mask"].bool(),
        option_tok_mask=oe["attention_mask"].bool().unsqueeze(0),
        include_null=True,   # appends explicit Decline probability at index K
        q_type=0,            # 0 = choice, 1 = yesno, 2 = score
    )

probs = out["probs"][0].tolist()
for label, p in zip(options + ["Decline"], probs):
    print(f"{label:28s}: {p:.4f}")
```

### FastAPI Serving
```bash
ZENU_MODEL="Phon-t/Zenu-85M-v2" uvicorn scripts.06_serve_inference:app --host 0.0.0.0 --port 8000
```

---

## Training Pipeline & Hardware

### Training Hardware
- **GPUs:** **Kaggle Free 2× NVIDIA Tesla T4 (16 GB VRAM each, `sm_75`)** using PyTorch `torchrun` DDP, FP16 mixed precision (`torch.amp.autocast("cuda", dtype=torch.float16)` + `GradScaler`), FP16-safe `-1e4` attention/loss masking, and FP32 loss accumulation.
- **Total Training Compute:** **~20.5 wall-clock hours** across all five staged curriculum runs (peak VRAM `6.3–11.5 GiB` per T4; all data prep, temperature calibration, weight souping, and OOD evaluation run on CPU).

### Staged Curriculum
| Stage | Focus | Objective / Losses | Kaggle 2× T4 Time |
|---|---|---|---:|
| **Stage 1** | Core decision distillation (`318K` rows, 2 ep) | DistiLLM Skew-KL (`α=0.10`) + CE | 9.65 h |
| **Stage 2** | Diverse 6-family negation + hard `K=6–9` choices (`129K`, 1 ep) | + Complementarity + Flipped-target Neg CE + Symmetry JSD + Brier | 2.66 h |
| **Stage 3** | Selective abstention & Brier calibration (`110K`, 1 ep) | + Contrastive SQuAD-v2 MCQ + Student-Aware Abstention | 2.44 h |
| **Stage 3.5** | Dual-mode state grounding + Conversation-first `When2Call` (`105K`, 1 ep, `1536` ctx) | + Answer-only uniform `1/K` loss on ungrounded states (`λ=0.65`) | 2.40 h |
| **Stage 4** | Long-doc ordinal `score` & `choice` + `tool_call` recovery + same-source mismatch (`~110K`, 1 ep, `1536` ctx) | + Ordinal Ranked Probability Score (`λ=0.40`) + ordinal Gaussian smoothing + `0.30/0.70` lineage soup + per-`qtype` LBFGS calibration | ~3.3 h |

---

## Repository Structure

```text
zenu/
├── modeling_zenu.py         # ZenuEttin (84.4M) & ZenuScratch (61M/96M) architectures
├── losses.py                # Skew-KL, Brier, ordinal RPS, Symmetry JSD, Negation & Uniform losses
├── metrics.py               # Decision Score, Brier, ECE, Symmetry Score, Selective Accuracy Curve
├── data_utils.py            # Option-isolated DecisionCollator & dynamic option shuffling
├── dataset_schema.py        # Group-wise split, deduplication & upstream schema parsers
└── ood_parsers.py           # OpenDecisions, EvalSafe-O*NET, When2Call parsers & disjoint negation families
scripts/
├── 01_build_dataset.py          # Stage 0 unified corpus builder (group-split, leakage-free)
├── 02b_prepare_stage23_data.py  # Stage 2 & Stage 3 targeted corpus builder
├── 02c_prepare_stage35_data.py  # Stage 3.5 grounding & Conversation-first When2Call builder
├── 02d_prepare_stage4_data.py   # Stage 4 long-doc ordinal score/choice & same-source mismatch builder
├── 03_train_kaggle_ddp.py       # Production 2x T4 FP16 DDP trainer (Stages 1, 2, 3, 35, 4)
├── 04_soup_and_calibrate.py     # Weight-space model souping + per-qtype LBFGS temperature calibration
├── 05_evaluate_suite.py         # OpenDecisions + latency benchmark + card helper
├── 06_serve_inference.py        # Single-pass FastAPI decision server
└── eval_ood_external.py         # Resumable CPU OOD benchmark suite + unseen-negation probe
kaggle/
├── kernel-metadata-template.json
└── train_runner_template.py
tests/
├── test_smoke.py            # Architecture, parameter budget, 0% permutation flip & checkpoint round-trip
├── test_regressions.py      # Schema, group-split, dedupe, FP16 safety & per-row soft mask guards
├── test_stage23.py          # OOD parsers, disjoint negation families & Stage 2/3 gradient tests
├── test_stage35.py          # Conversation-first When2Call, ungrounded uniform loss & AUROC tests
└── test_stage4.py           # Temperature-fit regression, ordinal RPS & same-source mismatch tests
```

Run the full offline test suite on CPU:
```bash
python tests/test_smoke.py && python tests/test_regressions.py && python tests/test_stage23.py && python tests/test_stage35.py && python tests/test_stage4.py
```

---

## Limitations

- **English-only & text-only:** Built on English-only `ettin-encoder-68m`; performance drops on non-English items (e.g., non-English slices of `OpenDecisions`) and the model has no vision encoder.
- **Subjective long-document score rubrics:** While Stage 4 reduced `EvalSafe-O*NET` ECE from `35.25% → 25.99%`, ordinal score questions on ~10K-char reports remain overconfident (`score` ECE `38.99%`).
- **Tool-calling trade-off:** `When2Call` `tool_call` (`72.46`) and `cannot_answer` (`69.99`) are strong, while `request_for_info` (`53.41`) remains the weakest routing class.
- **Answerable abstention rate:** Mean null probability on answerable validation is `3.56%` (`with_decline_ds = 79.78` vs `80.24` without decline).

---

## Licensing

- **Code in this repository:** Released under the **MIT License** ([`LICENSE`](./LICENSE)).
- **Released model weights ([`Phon-t/Zenu-85M-v2`](https://huggingface.co/Phon-t/Zenu-85M-v2)):** Released under **CC-BY-NC-SA-4.0 (Non-Commercial Research Use Only)** because the training mixture includes non-commercial and share-alike public datasets (`ehovy/race`, `jgeuter/DecisionBank`, `rajpurkar/squad_v2`, `google/boolq`), alongside permissive sources (`jhu-clsp/ettin-encoder-68m`, `nvidia/When2Call`, `nvidia/HelpSteer2`, `nyu-mll/multi_nli`, `cais/mmlu` `auxiliary_train`). Derived training corpora are not redistributed.

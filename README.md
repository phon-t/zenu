# Zenu — Ultra-Compact Text-Only Decision-Native Model Kit (50M–100M)

Production architecture and Kaggle **2× T4 GPU** training kit for building a state-of-the-art **50M–100M text-only Jev-style decision model** that returns calibrated probabilities for `Choice`, `Yes/No`, and `Score` questions in a single forward pass—with **mathematically exact 0.00% option-order flip rate**.

## Architectures Included (`zenu/modeling_zenu.py`)
1. **`ZenuEttin` (~84.8M total params) — RECOMMENDED FOR KAGGLE 2× T4:**
   - Warm-started from `jhu-clsp/ettin-encoder-68m` (68.6M ModernBERT encoder pretrained on **2 trillion tokens**, native **~8K context (7,999)**, MIT).
   - Shares the pretrained 19-layer encoder across independent option encodings (zero extra option-encoder weights).
   - Adds a 2-layer Looped Reasoning Core (`T=3` traversals + RLD dynamic depth modulation + 8 Latent `[THINK]` register tokens) and a 2-layer Permutation-Equivariant Set-Decision Decoder + explicit Null/Abstention slot.
2. **`ZenuScratch` (`61.35M` / `95.78M` total params):**
   - Pure from-scratch text-only model using 32K Factorized Embeddings (**93.3% non-embedding reasoning core**) + Looped AttnRes + Set-Decision Decoder.

## Quick Verification
```bash
python tests/test_smoke.py
```

See **`MUSE_INSTRUCTIONS.md`** for the complete step-by-step autonomous execution playbook (GitHub + HuggingFace + Kaggle 2× T4).

# 10: DeBERTa-v3-base Scorer

**What to build:** The main model. A DeBERTa-v3-base fine-tune on Paragraph text only, never neighbouring Paragraphs, that produces a Scorer giving P(AI) and P(Claude | AI). It trains locally on a 12 GB laptop GPU (RTX 4080) and is saved with the dataset hash and training settings, so any result traces back to its exact model and data (spec: Trainers).

**Blocked by:** 01

**Status:** resolved (trained and compared on pilot 5; full-run training waits for 14)

- [x] A smoke test fine-tunes on a tiny fixture dataset, and the resulting Scorer is accepted by both `assess` and `evaluate`
- [x] The model input is the single Paragraph's normalized text only
- [x] Training fits in 12 GB of GPU memory at the chosen batch and sequence settings (documented), and falls back to CPU for the smoke test when no GPU is available
- [x] The saved model records the dataset hash, settings and runtime versions, and reloads into an identical Scorer
- [x] Training is seeded for reproducibility

## Comments

**2026-12-03: Built, and compared with TF-IDF on pilot 5.**

**Build.** `paragraph_provenance/deberta.py` holds `train_deberta`, `DebertaScorer` and `DebertaSettings`. Install with `uv sync --extra deberta`, which gives torch 2.11 (CUDA 12.8 wheels) and transformers 5.25.
- **Training:** three-way Human, Claude and ChatGPT on single normalized Paragraphs. Max 512 tokens, batch 8 × 2 accumulation steps, learning rate 3e-5, 8 epochs, bf16 autocast over fp32 weights. The epoch with the best validation macro-F1 is kept.
- **Pilot 5 run:** peak GPU memory 8.2 GiB, 51 s of training on the RTX 4080, and epoch 6 selected (validation 0.867).
- **Saved record:** `training.json` holds the dataset hash, settings, runtime versions, peak memory and per-epoch history.
- **Smoke test** (`tests/test_deberta.py`): a 1-layer random-init model with the real tokenizer trains on CPU, and its Scorer works in both `assess` and `evaluate`. A reloaded copy gives the same scores, and so does a second run with the same seed.
- **Pitfalls found:**
  - Transformers 5 loads the checkpoint as fp16 by default, which gives a NaN loss in epoch 1. Weights are now loaded as fp32.
  - Transformers 5 also queries the Hub on every `model.train()` call and hit its rate limit. Run with `HF_HUB_OFFLINE=1` once the weights are cached.
  - GPU training is not bit-reproducible even with the seed: two runs gave validation 0.656 and 0.821 at epoch 2. CPU runs reproduce exactly.

**Comparison** (`scripts/compare_scorers.py`, output in `artifacts/pilot-5/scorer-comparison.json`):
- Both Scorers are temperature-scaled on validation.
- The AI threshold is tuned on half of a held-out Known-human pool and reported on the other half. The pool has 25,360 Paragraphs from 6,423 writers whose essay and writer are not in the dataset: 2,763 ICNALE, 1,500 ELLIPSE, 1,500 PERSUADE and 660 PELIC.
- Recall is measured on pilot 5's 134 test AI Paragraphs.
- Paragraphs under the minimum length are Inconclusive. They cannot accuse a writer, and they count as missed AI.

| | TF-IDF | DeBERTa |
|---|---|---|
| Test macro-F1 at the gate's 0.5 rule | 0.839 | **0.936** |
| Test Stage 1 ROC-AUC (all / 50–99 words / not ICNALE) | 0.960 / 0.900 / 0.917 | **1.000 / 1.000 / 1.000** |
| **Min 50 words, 95% upper bound ≤ 1%**: False accusations on report half | 28/3,096 writers (UB 1.24%) | **4/3,096 (UB 0.30%)** |
| — AI recall, all | 60% | **89%** |
| — AI recall, 50–99 words | 21% | **96%** |
| — AI recall, not ICNALE | 28% | **75%** |
| — L2 / native writer rate | 0.98% / 0.69% | 0.04% / 0.41% |
| **Min 25 words, 95% upper bound ≤ 1%**: False accusations | 22/3,163 (UB 0.99%) | 20/3,163 (UB 0.92%) |
| — AI recall, all / 25–49 words / 50–99 words | 60% / 14% / 14% | **86% / 43% / 96%** |
| — L2 / native writer rate | 0.88% / 0.13% | 0.29% / **1.75%** |
| No minimum length, 95% upper bound ≤ 1%: AI recall | **58%** | 21% |

**What this shows:**
- DeBERTa is much better where TF-IDF fails. At 50 words or more, the cap holds with room to spare, and it catches 96% of 50–99-word AI Paragraphs against 21% for TF-IDF. It catches 75% of non-ICNALE coursework against 28%.
- It needs the minimum length. Without one, a few short Human Paragraphs (under 50 words) score high. They set the threshold, and recall collapses to 21%; ChatGPT drops to 3%. All 31 writers accused at that point come from the 1–49-word band.
- Its bias runs the other way from TF-IDF's. At the 25-word minimum, native writers are accused more than L2 writers (1.75% against 0.29%), mostly in PERSUADE. That fits the register shortcut from ADR-0005, where more polished prose looks like AI. ICNALE is at 0 of 1,421 at every operating point.

**Caveats:**
- Pilot 5 failed gate rule i, so part of the 1.000 AUC may be register rather than Source. The held-out pool shows that real student writing is rarely flagged. It does not show that AI text written to look like a student's would be caught.
- The AI Paragraphs come from the same models and prompts as training. No unseen-model, paraphrase or AI-polish test has been run yet (12, 16).
- There are 134 test AI Paragraphs, only 14 under 50 words, from one seed and one GPU run.
- 540 training Paragraphs, and train loss reaches 0.002, so the model memorizes its training set.
- ELLIPSE and PERSUADE pool writers whose prompt appears in training are kept in. FA restricted to unseen prompts is in the JSON.

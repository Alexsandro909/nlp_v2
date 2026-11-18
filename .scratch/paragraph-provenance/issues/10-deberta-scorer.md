# 10: DeBERTa-v3-base Scorer

**What to build:** The main model. A DeBERTa-v3-base fine-tune on Paragraph text only, never neighbouring Paragraphs, that produces a Scorer giving P(AI) and P(Claude | AI). It trains locally on a 12 GB laptop GPU (RTX 4080) and is saved with the dataset hash and training settings, so any result traces back to its exact model and data (spec: Trainers).

**Blocked by:** 01

**Status:** ready-for-agent

- [ ] A smoke test fine-tunes on a tiny fixture dataset, and the resulting Scorer is accepted by both `assess` and `evaluate`
- [ ] The model input is the single Paragraph's normalized text only
- [ ] Training fits in 12 GB of GPU memory at the chosen batch and sequence settings (documented), and falls back to CPU for the smoke test when no GPU is available
- [ ] The saved model records the dataset hash, settings and runtime versions, and reloads into an identical Scorer
- [ ] Training is seeded for reproducibility

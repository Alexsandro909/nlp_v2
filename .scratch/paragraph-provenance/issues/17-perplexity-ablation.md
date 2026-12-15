# 17: Perplexity ablation

**What to build:** A Binoculars-style, perplexity-based detector as a comparison Scorer, never part of the shipped tool. It shows how a perplexity method treats L2 writers next to native writers, since low perplexity is what drives known detector bias against L2 English. `evaluate` reports its macro-F1, its margin over the confound baselines and its native-vs-L2 False-accusation gap next to the main model (spec: Trainers).

**Blocked by:** 07

**Status:** resolved (2026-12-15)

- [x] The perplexity detector implements the Scorer interface, and `evaluate` accepts it
- [x] It uses a locally runnable open language model that fits on the 12 GB GPU, with CPU fallback for the smoke test
- [x] A smoke test runs it on a tiny fixture dataset
- [x] `evaluate` reports its native-vs-L2 False-accusation gap side by side with the main model's
- [x] It is clearly excluded from `assess` and the reviewer app

## Comments

**2026-12-15:** Implemented Binoculars-style perplexity ablation (`paragraph_provenance/perplexity.py`, `scripts/perplexity_ablation.py`) using `Qwen/Qwen2.5-0.5B` (observer) + `Qwen/Qwen2.5-0.5B-Instruct` (performer) with balanced 1D logistic calibration (`class_weight="balanced"` to offset 2:1 AI:Human Matched triplets), `ablation_only = True` exclusion in `assess()`, offline tiny CPU smoke test (`tests/test_perplexity.py`), and side-by-side `AblationComparison` / `FalseAccusationGap` reporting in `evaluate()`.

**Full-run GPU ablation (`artifacts/full/perplexity-ablation.json`, peak VRAM ~4.6 GiB, `DecisionSettings()` 0.5 rule):**
- `test`: DeBERTa macro-F1 **0.960** (margin `+0.436`, non-ELL/control FA `3.72%`, L2 FA `4.47%`, ratio `1.20×`) vs Perplexity macro-F1 **0.364** (margin `-0.160`, control FA `60.64%`, L2 FA `30.08%`, ratio `0.50×`).
- `eval-only` (ICNALE): DeBERTa macro-F1 **0.992** (margin `+0.433`, ENS FA `1.36%`, L2 FA `0.00%`) vs Perplexity macro-F1 **0.363** (margin `-0.197`, ENS FA `58.50%`, L2 FA `21.16%`).

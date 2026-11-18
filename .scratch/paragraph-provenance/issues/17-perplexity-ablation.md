# 17: Perplexity ablation

**What to build:** A Binoculars-style, perplexity-based detector as a comparison Scorer, never part of the shipped tool. It shows how a perplexity method treats L2 writers next to native writers, since low perplexity is what drives known detector bias against L2 English. `evaluate` reports its macro-F1, its margin over the confound baselines and its native-vs-L2 False-accusation gap next to the main model (spec: Trainers).

**Blocked by:** 07

**Status:** ready-for-agent

- [ ] The perplexity detector implements the Scorer interface, and `evaluate` accepts it
- [ ] It uses a locally runnable open language model that fits on the 12 GB GPU, with CPU fallback for the smoke test
- [ ] A smoke test runs it on a tiny fixture dataset
- [ ] `evaluate` reports its native-vs-L2 False-accusation gap side by side with the main model's
- [ ] It is clearly excluded from `assess` and the reviewer app

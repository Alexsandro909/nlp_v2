# 05: Grouped splits and held-out slices

**What to build:** The frozen split keeps an essay, all its triplet counterparts, its writer and its prompt inside one split, so writers, topics and near-identical context never cross from training to test. `eval-only` corpora (ICNALE) never enter training or validation. The test set adds three held-out slices: an unseen discipline, an unseen corpus and an unseen generation model. The split is frozen in a manifest: rerunning with the same inputs reuses it, and changed inputs require a new output location (spec: Dataset builder).

**Blocked by:** 04

**Status:** ready-for-agent

- [ ] Through `build_dataset` on multi-corpus fixtures: no essay, writer or prompt appears in more than one split, and transitive links between them are respected
- [ ] No `eval-only` Paragraph is in the training or validation split
- [ ] The frozen dataset exposes unseen-discipline, unseen-corpus and unseen-model test slices
- [ ] Rerunning with identical inputs reproduces the identical split from the manifest
- [ ] Rerunning with changed inputs into the same output location is refused with a clear message
- [ ] Actual split proportions are recorded in the manifest

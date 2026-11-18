# 13: Neighbour-score smoothing

**What to build:** AI Paragraphs tend to cluster in a Document. Each Paragraph's calibrated Stage 1 score is adjusted using its neighbours' scores, never their text, so AI evidence can't leak into a Human Paragraph through its context. The smoother is fitted on Spliced documents, stored with the model and applied in `assess` before thresholds. `evaluate` reports results with and without smoothing (spec: Calibration and decision).

**Blocked by:** 12

**Status:** ready-for-agent

- [ ] Through `assess` with a stub Scorer: a borderline Paragraph surrounded by confident AI neighbours moves toward AI
- [ ] A lone confident Human Paragraph among AI neighbours keeps its Human Verdict
- [ ] The smoother's inputs are scores only; no Paragraph text from neighbours reaches it
- [ ] Smoothing parameters are fitted on Spliced documents from the training side, saved with the model and reloaded
- [ ] `evaluate` reports False-accusation and Spliced-document results with and without smoothing

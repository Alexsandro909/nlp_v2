# 13: Neighbour-score smoothing

**What to build:** AI Paragraphs tend to cluster in a Document. Each Paragraph's calibrated Stage 1 score is adjusted using its neighbours' scores, never their text, so AI evidence can't leak into a Human Paragraph through its context. The smoother is fitted on Spliced documents, stored with the model and applied in `assess` before thresholds. `evaluate` reports results with and without smoothing (spec: Calibration and decision).

**Blocked by:** 12

**Status:** resolved (2026-12-15)

- [x] Through `assess` with a stub Scorer: a borderline Paragraph surrounded by confident AI neighbours moves toward AI
- [x] A lone confident Human Paragraph among AI neighbours keeps its Human Verdict
- [x] The smoother's inputs are scores only; no Paragraph text from neighbours reaches it
- [x] Smoothing parameters are fitted on Spliced documents from the training side, saved with the model and reloaded
- [x] `evaluate` reports False-accusation and Spliced-document results with and without smoothing

## Comments

**2026-12-15:** Implemented score-only symmetric two-state HMM neighbour smoothing (`paragraph_provenance/smoothing.py`), training-side Spliced document fitting (`build_training_spliced_documents`, `fit_smoothing`), persistence in `DecisionSettings` (`decision.json`), and side-by-side without/with evaluation in `evaluate()` and `scripts/fit_smoothing.py`.

**Full-run result (`artifacts/full/smoothing-eval.json`, saved to `artifacts/full/deberta/decision.json`):**
- Fitted on 899 validation Spliced documents (109 essays): DeBERTa `stay_probability=0.7850` (`tfidf`: `0.7493`).
- `eval-only` (ICNALE, 336 writers): `0/336` accused (95% upper bound `0.89%`) unchanged.
- `test` split: macro-F1 `0.937` → `0.941`, Inconclusive `10.04%` → `9.02%`, overall writer FA `2/434` → `2/434`.
- Test Spliced documents (1,758 docs, 476 essays): `none` (`k=0`) `1/476` → `1/476`; `all` AI recall `93.84%` → `94.70%`; `some` (mixed docs) AI recall `86.71%` → `76.14%` under the strict length-band thresholds.

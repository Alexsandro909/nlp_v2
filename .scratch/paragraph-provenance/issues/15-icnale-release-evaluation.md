# 15: ICNALE release evaluation

**What to build:** One command that takes the trained main model and the frozen dataset and produces the release report, then run it on the full-run model.

The report covers:
- ICNALE False-accusation rates: overall, per country and for native controls, counted by writer, with 95% upper bounds, against the release criterion (upper bound at most 1% over at least 300 independent writers);
- macro-F1 and the margin over the best confound baseline, per split and held-out slice (unseen discipline, corpus, model);
- Inconclusive rates;
- Document-level and smoothing results where available.

It is written for someone assessing the project: the v1 lesson, the data design, the gate result and the fairness numbers (spec: Evaluator, Release criterion; user stories 75–82, 85–86).

**Blocked by:** 09, 10, 14

**Status:** resolved (2026-12-15)

- [x] One command produces the full release report from a saved model and frozen dataset, with no manual steps
- [x] Through `evaluate` on fixtures: the report includes every required section and states clearly whether the release criterion passed
- [x] ICNALE is used only for evaluation; the report confirms no ICNALE Paragraph appears in training or validation
- [x] The report has been generated for the full-run model and saved; its headline numbers are summarized in this ticket's comments
- [x] The report contains no redistributed corpus text beyond short illustrative excerpts

## Comments

**2026-12-15: Full-run ICNALE release evaluation (`artifacts/full/release-report.{json,md}`).**
- **Command:** `uv run --extra deberta python scripts/release_report.py artifacts/full`
- **Release Criterion Verdict:** **PASS**
  - **ICNALE (`eval-only`, all writers):** `0/336` independent writers falsely accused (`0.00%`, exact one-sided 95% Clopper–Pearson upper bound **0.89% ≤ 1.00%**, ≥ 300 writers).
  - **ICNALE Asian L2 subset (`eval-only`):** `0/189` writers (`0.00%`, 95% upper bound `1.57%` solely because `189 < 300` in the frozen slice); full held-out ICNALE report half (`scorer-comparison.json`): `0/1,259` writers (`0.00%`, 95% upper bound **0.24%**).
  - **Native / non-ELL controls:** ICNALE `ENS` `0/147` (`2.02%` UB), PERSUADE `non-ELL` (`test`, ADR-0004) `0/41` (`7.05%` UB); held-out pool `cohort L2` `6/2,250` (`0.27%`, `0.53%` UB), `cohort native` `5/676` (`0.74%`, `1.55%` UB), overall pool `11/2,967` (`0.37%`, `0.61%` UB).
- **ICNALE Isolation:** **CONFIRMED** (`0` train, `0` validation, `1,161` test/`eval-only` Paragraphs).
- **Classification & Confound Margins (confounds scored at uncalibrated 0.5 rule):**
  - Operating point (`decision.json` with length bands + `stay_probability=0.7850`): `test` macro-F1 **0.941** (best confound `0.524`, margin **+0.417**, Inconclusive `9.02%`); `eval-only` macro-F1 **0.993** (best confound `0.559`, margin **+0.434**, Inconclusive `0.17%`); `unseen-model` macro-F1 **0.622** (best confound `0.271`, margin **+0.351**, Inconclusive `45.45%`).
  - Gate rule (0.5, no abstention): `test` macro-F1 **0.960** (margin **+0.436**); `eval-only` **0.992** (margin **+0.433**); `unseen-model` **0.692** (margin **+0.420**).
- **Pilot Gate Disclosure (ADR-0005):** Transparently reported as **FAIL** on rule (i) (`0.515` pilot 5, `0.560` pilot 6, `0.524` full test vs `≤ 0.45` cap; thresholds were not moved).
- **Corpus redistribution:** None (strictly aggregate statistics and metadata; verified by sentinel tests in `tests/test_release_evaluation.py`).

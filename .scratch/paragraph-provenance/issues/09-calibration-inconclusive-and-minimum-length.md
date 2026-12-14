# 09: Calibration, Inconclusive and minimum length

**What to build:** Verdicts carry a Confidence the reviewer can trust, and the tool abstains instead of guessing.
- Stage 1 probability of AI is temperature-scaled, fitted on the validation split.
- The Inconclusive threshold is tuned on held-out Known-human writers so the False-accusation rate stays at or below 1%.
- Paragraphs below the minimum length are Inconclusive with reason `too-short`.
- Paragraphs with weak evidence are Inconclusive with reason `low-confidence`.
- All fitted values are stored with the model, and `assess` applies them.

This ticket builds the mechanism. Real fitted values come from the pilot and full runs (spec: Calibration and decision).

**Blocked by:** 07

**Status:** resolved (mechanism built; values fitted on pilot 5 in 10)

- [x] Through `assess` with a stub Scorer: Paragraphs under the minimum length come out Inconclusive with reason `too-short`
- [x] Through `assess`: scores on either side of the threshold give a Verdict or Inconclusive (`low-confidence`) as expected
- [x] Every Verdict carries a Confidence
- [x] Threshold tuning on a fixture of held-out Human Paragraphs picks the loosest threshold whose False-accusation rate is within the cap
- [x] On a fixture with a known miscalibrated Scorer, temperature scaling measurably improves calibration error
- [x] Temperature, threshold and minimum length are saved with the model and reloaded by `assess`

## Comments

**2026-12-03: Built.** `calibration.py` fits the values. `assessment.decide` applies them, and both `assess` and `evaluate` use it.
- **Temperature:** `fit_temperature` minimizes Stage 1 log loss on validation. Pilot 5: TF-IDF 0.59 (it is under-confident after its small C search), DeBERTa 2.93 (overconfident). Validation ECE drops from 0.115 to 0.083 for TF-IDF and from 0.091 to 0.057 for DeBERTa.
- **AI threshold:** `tune_ai_threshold` picks the loosest threshold whose writer-level False-accusation rate is within the cap. A writer is accused when any of their Paragraphs reaches it. `use_upper_bound=True` makes the 95% Clopper–Pearson bound meet the cap instead (the release criterion).
- **Low-confidence band:** `DecisionSettings.human_threshold` (fitted at 0.5). A calibrated P(AI) between it and the AI threshold gives Inconclusive (`low-confidence`). Without the band, a Paragraph at P(AI) 0.8 under a 0.92 threshold would be called Human.
- **Minimum length:** `choose_minimum_length` tries 0, 25, 50, 75, 100 and 150 words. For each, it tunes the threshold on Human writers' Paragraphs at least that long and takes the first length whose AI recall in that band reaches 0.5. On pilot 5 it gives 25 words for both Scorers.
- **Storage:** `DecisionSettings.save/load` writes `decision.json` next to the model. Pilot 5's DeBERTa settings are in `artifacts/pilot-5/deberta/decision.json`.
- **Inconclusive Confidence:** an Inconclusive Paragraph carries the calibrated probability of its most likely Source, so every Verdict has a Confidence.
- `EvaluationReport.inconclusive_rate` reports abstention per evaluation set. An Inconclusive Paragraph counts as a miss in macro-F1 and never as a False accusation.
- The defaults (`ai_threshold=0.5`, T=1, no minimum) reproduce the pilot gate exactly. Tests are in `tests/test_calibration.py`.

# 09: Calibration, Inconclusive and minimum length

**What to build:** Verdicts carry a Confidence the reviewer can trust, and the tool abstains instead of guessing.
- Stage 1 probability of AI is temperature-scaled, fitted on the validation split.
- The Inconclusive threshold is tuned on held-out Known-human writers so the False-accusation rate stays at or below 1%.
- Paragraphs below the minimum length are Inconclusive with reason `too-short`.
- Paragraphs with weak evidence are Inconclusive with reason `low-confidence`.
- All fitted values are stored with the model, and `assess` applies them.

This ticket builds the mechanism. Real fitted values come from the pilot and full runs (spec: Calibration and decision).

**Blocked by:** 07

**Status:** ready-for-agent

- [ ] Through `assess` with a stub Scorer: Paragraphs under the minimum length come out Inconclusive with reason `too-short`
- [ ] Through `assess`: scores on either side of the threshold give a Verdict or Inconclusive (`low-confidence`) as expected
- [ ] Every Verdict carries a Confidence
- [ ] Threshold tuning on a fixture of held-out Human Paragraphs picks the loosest threshold whose False-accusation rate is within the cap
- [ ] On a fixture with a known miscalibrated Scorer, temperature scaling measurably improves calibration error
- [ ] Temperature, threshold and minimum length are saved with the model and reloaded by `assess`

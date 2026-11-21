# 27: Calibrate the requested length per model

**What to build:** Correct the requested word range for each model's measured overshoot, so fewer generations fail the ±30% length rule.
- Pilot 2 (23) still rejected about 28% of Claude outputs for length, nearly all too long.

Do not loosen the ±30% rule.

**Blocked by:** 23

**Status:** ready-for-human (built; its measurement happens in the paid re-run, 30)

- [x] Overshoot measured per model on pilot 2
- [x] The requested range is corrected per model, and the correction is in the generation config snapshot
- [ ] Pilot 3 reports the length rejection rate per model

## Comments

**2026-11-21: Measured.** These are pilot-2 outputs, which used the ±15% word range from ticket 20:

| model | median overshoot | length rejections |
|---|---|---|
| claude-haiku-5-5 | +20 words | 49% (81% for targets under 40 words) |
| claude-sonnet-5-5 | +6 words | 7% |
| gpt-5.6-luna | +5 words | 8% |
| gpt-6-luna | +4 words | 8% |

- The "steady 1.4–1.75×" in ticket 23 was the median of the rejected outputs only. Across all outputs, the problem is Haiku plus short targets.
- The overshoot is about a fixed number of words, not a ratio: Haiku is +13 to +24 words in every length bin from under 25 words to 149. That is why short targets fail most.

**Built:**
- `Model.length_offset` holds each model's median overshoot: Haiku 20, Sonnet 6, gpt-5.6-luna 5, gpt-6-luna 4. The held-out models (Opus, gpt-6-sol) were not measured and stay at 0.
- The prompt aims at `target − length_offset`, but never below half the target, and states ±15% around that aim. Rejection still uses ±30% around the real target.
- If the overshoot stays a fixed number of words, pilot 2's Haiku length rejections would fall from 49% to about 20%, and the others stay near 7%. Pilot 3 measures the real effect, together with sentence-count matching (25), which may change it.

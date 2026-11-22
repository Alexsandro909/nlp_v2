# 14: Full-dataset run

**What to build:** Once the pilot gate has passed, build the full dataset (on the order of 3,000 Matched triplets) from all training corpora. It uses the same frozen normalization, rejection and split rules and the real Generator, within the remaining US$20 budget. Then train TF-IDF, the confound baselines and the DeBERTa Scorer on it, and fit calibration, the Inconclusive threshold and the minimum length. This ticket spends real money and needs human oversight.

**Blocked by:** 08, 23, 30, 32, 34 (gate must pass)

**Status:** ready-for-human

- [ ] The pilot gate verdict in ticket 08 is "pass" before any full-run spend
- [ ] Current OpenAI model IDs and prices are confirmed against live docs, and a cost estimate is recorded before submission
- [ ] The full dataset is built and frozen, with manifest, audit and split; total project spend stays within US$20
- [ ] TF-IDF, the confound baselines and DeBERTa are trained on it, and the saved models trace back to the dataset hash
- [ ] Calibration temperature, Inconclusive threshold and minimum length are fitted and saved with the main model
- [ ] Rejection-rule counts and the final class balance are summarized in this ticket's comments

## Comments

**2026-11-22: The gate failed (08, 34; ADR-0005).** This ticket does not run on the current decision. Running it would mean scaling against a failed gate, which needs its own explicit decision.

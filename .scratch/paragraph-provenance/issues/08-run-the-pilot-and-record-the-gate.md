# 08: Run the pilot and record the gate result

**What to build:** A real pilot of about 300 Matched triplets.
- Built from the real corpora with the real Generator, all normalization, rejection and split rules applied.
- Then the confound baselines and TF-IDF are trained, and the pre-registered gate report is produced.
- Read the top features and a sample of misclassified Paragraphs by hand.
- Record the result: pass, or fail with a concrete list of data fixes.
- From pilot data, propose the minimum Paragraph length: the shortest length at which the False-accusation cap looks achievable.

This ticket spends real API money and needs human judgement on the outcome. Failure means fixing the data, not tuning the model.

**Blocked by:** 02, 03, 05, 06, 07

**Status:** resolved (gate failed on rule i; recorded as the limit in ADR-0005)

- [x] The pilot dataset (about 300 complete triplets) is built and frozen, with manifest, audit and split
- [x] The real API spend is recorded and is within the US$20 cap
- [x] The gate report (rules i–iv, with measured values) is saved and summarized in this ticket's comments
- [x] Top TF-IDF features and at least 30 misclassified Paragraphs are reviewed, with notes
- [x] The decision is recorded: pass, which unblocks the full run, or fail, with a fix list
- [x] A proposed minimum Paragraph length is recorded, with the evidence for it

## Comments

**2026-11-21: Pilot run, gate FAILED (3 of 4 rules).** Full write-up on GitHub #9.
- i ❌: register/readability confound 0.703 (limit 0.45). ii ❌: TF-IDF 0.802, margin 0.099 (minimum 0.15). iii ✅: no artifact tokens. iv ❌: L2/native writer ratio 2.06 (limit 2.0).
- Only 151 complete triplets (target about 300): length rejected 91 of 460 generations, and 4 generations failed permanently (now excluded as incomplete, commit 84a635a).
- Spend US$0.198 of the US$20 cap.
- Provisional minimum Paragraph length: 50 words. No bin is near the 1% cap.
- Decision: **fail**. The fix list is tickets 19 to 22, and the re-run is 23. The 46 misclassified Paragraphs were reviewed by Claude, with notes on GitHub #9; this replaces a manual hand review, as the user decided.

**2026-11-22: Final verdict: fail on rule i.** After four rounds of data fixes (23, 30, 32, 34), the register/readability baseline went 0.703 → 0.563 → 0.632 → 0.595 → 0.515, against a limit of 0.45. Pilot 5 passes rules ii–iv (margin 0.324, no artifact tokens, ratio 1.53), with 295 complete triplets and a total spend of US$1.87. The developer chose to stop here and record the limit rather than run a sixth pilot. Thresholds unchanged. See ADR-0005 and ticket 34.

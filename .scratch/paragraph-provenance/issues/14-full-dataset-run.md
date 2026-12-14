# 14: Full-dataset run

**What to build:** Once the pilot gate has passed, build the full dataset (on the order of 3,000 Matched triplets) from all training corpora. It uses the same frozen normalization, rejection and split rules and the real Generator, within the remaining US$20 budget. Then train TF-IDF, the confound baselines and the DeBERTa Scorer on it, and fit calibration, the Inconclusive threshold and the minimum length. This ticket spends real money and needs human oversight.

**Blocked by:** 08, 23, 30, 32, 34 (gate must pass)

**Status:** resolved (built and trained 2026-12-03; gate rules i and iv fail on the full data)

- [ ] ~~The pilot gate verdict in ticket 08 is "pass" before any full-run spend~~ Waived by explicit decision (ADR-0005 addendum)
- [x] Current OpenAI model IDs and prices are confirmed against live docs, and a cost estimate is recorded before submission
- [x] The full dataset is built and frozen, with manifest, audit and split; total project spend stays within US$20
- [x] TF-IDF, the confound baselines and DeBERTa are trained on it, and the saved models trace back to the dataset hash
- [x] Calibration temperature, Inconclusive threshold and minimum length are fitted and saved with the main model
- [x] Rejection-rule counts and the final class balance are summarized in this ticket's comments

## Comments

**2026-11-22: The gate failed (08, 34; ADR-0005).** This ticket does not run on the current decision. Running it would mean scaling against a failed gate, which needs its own explicit decision.

**2026-12-03: Unblocked by an explicit decision (ADR-0005 addendum).** The developer accepted the failed gate (pilots 5 and 6 at 0.515 and 0.560 on rule i) and chose to scale with DeBERTa. The first checkbox is therefore waived, not met. Still required before spend: confirm current OpenAI model IDs and prices against live docs, record a cost estimate, and choose the generation prompt (pilot 5's or pilot 6's; see 36).

**2026-12-03: Pre-flight.**
- **Prices:** checked against the live OpenAI and Claude pricing pages. All Batch rates in `generation_config.py` match, except gpt-5.6-luna cached input, which went from US$0.01 to US$0.02 per million tokens. That is updated, and `CHECKED_DATE` is now 2026-12-03. GPT-5.6 Luna is still the ChatGPT Free/Go default. The model pages show gpt-6-luna as "Latest", and gpt-6-sol points to a newer GPT-6.1 Sol; gpt-6-sol stays as the held-out model.
- **Prompt:** ticket 37.
- **Size:** `--target-triplets 5100`. Pilots 5 and 6 kept 59–60% of candidates as complete triplets, so this should give about 3,000. Plus `--eval-set unseen-model`, which holds out 33 triplets (99 Paragraphs) for Opus 5.5 and gpt-6-sol.
- **Cost estimate:** about 7,700 requests at pilot 6's measured US$0.000384 each, plus the held-out slice and a possible 2× direct finish for a stalled OpenAI batch. That gives US$3.2–3.9, with the ledger at US$2.16 before the run. The generator reserves about 4× the real cost before submitting (about US$12–13), which stays under the US$20 cap.
- **Expected time:** generation from the same day to overnight, depending on OpenAI batch speed. DeBERTa training about 10 minutes per seed on the RTX 4080.

## Answer

**2026-12-03: Full run built and trained.** The private outputs are in `artifacts/full/`: `dataset.json`, `gate-report.json`, `models.pkl`, `deberta/` (main model and `decision.json`), `deberta-seed43/`, `deberta-seed44/`, `scorer-comparison.json` and `deberta-seeds.json`.

**Data:**
- **Candidates:** `--target-triplets 5100` gave 3,901 candidate counterparts per AI Source.
- **Kept:** 3,054 complete triplets, with 847 incomplete. The splits are balanced:

  | Split | Per Source | Paragraphs |
  |---|---|---|
  | Train | 1,942 | 5,826 |
  | Validation | 395 | 1,185 |
  | Test | 717 | 2,151 |

  ICNALE (eval-only) has 1,161 Paragraphs, and the unseen-model slice 33.
- **Rejections:**
  - length 1,061: Haiku 513, gpt-5.6-luna 208, Sonnet 184, gpt-6-luna 154, gpt-6-sol 2;
  - generation failures 21: 20 of them Opus 5.5;
  - overlap 8;
  - meta-text 0.
- **Spend:** US$3.02, including US$0.17 to finish one stalled 1,956-request ChatGPT batch directly. It sat at 0 done after 1.8 hours. The ledger total is US$5.18 of US$20.

**Problem: Opus 5.5 failed 20 of its 33 held-out requests** with "output reached token limit". Its adaptive thinking uses up the output bound (target length × 4 + 64 tokens), so the unseen-model slice holds only 22 usable AI Paragraphs. To fix it, give Opus a larger output bound, or turn its thinking down, before any held-out re-run.

**Gate, re-measured on the full test split** (TF-IDF at the 0.5 rule; verdict stays waived):

| Rule | Full run | Limit |
|---|---|---|
| i: register/readability baseline | ❌ 0.524 (validation 0.410) | ≤ 0.45 |
| ii: TF-IDF margin | ✅ 0.378 (TF-IDF 0.902) | ≥ 0.15 |
| iii: artifact tokens | ✅ none | |
| iv: L2/native False-accusation ratio | ❌ **3.17** (L2 54/246 writers, native 13/188) | ≤ 2.0 |

Rule iv passed in every pilot, but the pilots had only 48 test writers. With 434, TF-IDF's L2 bias at the 0.5 rule shows clearly. The run-on ", and" habit is back with pilot 5's wording (1.5–1.7 per 100 words, against 0.36), as expected from ticket 37. Commas are 4.6–5.9 per 100 words, against 3.5.

**DeBERTa, three seeds.** About 9.4 minutes each on the RTX 4080, peak 8.2 GiB.

| Seed | Selected epoch | Validation | Test | ICNALE (eval-only) | Unseen models |
|---|---|---|---|---|---|
| 42 (main) | 4 | 0.952 | 0.960 | 0.992 | 0.692 |
| 43 | 6 | 0.951 | 0.949 | 0.973 | 0.714 |
| 44 | 8 | 0.955 | 0.959 | 0.991 | 0.635 |

These are macro-F1 at the 0.5 rule. TF-IDF: test 0.902, ICNALE 0.947, unseen models 0.634.

**Calibration and operating point.** Seed 42, saved in `deberta/decision.json`:
- temperature 1.90, which takes validation ECE from 0.010 to 0.004;
- minimum length 25 words;
- AI threshold 0.986;
- Human threshold 0.5.

**At the operating point.** These results come from `scripts/compare_scorers.py`:
- **Pool:** 24,549 Paragraphs from 6,089 held-out Known-human writers, none of whose essays or writers are in the dataset.
- **Tuning:** the threshold is tuned on one half of the writers and reported on the other.
- **This table:** minimum 25 words, 95% upper bound ≤ 1% on the tuning half.

| | TF-IDF | DeBERTa |
|---|---|---|
| Writers falsely accused | 23/2,967 (0.78%, UB 1.10%) | 25/2,967 (0.84%, UB 1.17%) |
| AI recall, all test | 61% | **91%** |
| AI recall, 1–49 words (under 25 are Inconclusive, counted as missed) | 22% | 44% |
| AI recall, 50–99 words | 51% | **99%** |
| AI recall, 100+ words | 72% | **100%** |
| AI recall, not ICNALE | 45% | **80%** |
| AI recall, unseen models (22 Paragraphs) | 9% | 50% |
| ICNALE writers accused | 10/1,259 | **0/1,259** |
| L2 / native writer rate | 0.98% / 0.15% | 0.53% / **1.78%** |

**What this shows:**
- **DeBERTa is the main model the spec wanted.** At the same False-accusation level, it catches 91% of AI Paragraphs against 61% for TF-IDF, and nearly all of those with 50 words or more.
- **The release criterion is just missed.** Tuned to 1% on one half, the other half's 95% upper bound is 1.17%. A slightly stricter threshold, or tuning on the whole pool, would bring it under. It must then be reported on a fresh held-out set.
- **The bias has flipped, not gone.**
  - **DeBERTa** accuses native writers (mostly PERSUADE) 3.4× as often as L2 writers.
  - **TF-IDF** accuses L2 writers 6.5× as often as native writers.
  - **Release criterion:** native controls are reported separately, so DeBERTa's 1.78% native rate fails it, even though ICNALE is at 0. *Corrected by 38: the release criterion is the ICNALE upper bound, which passes at 0.24%; native controls are reported, not held to it. 1.78% does break the general 1% cap on the observed rate, which the length-band thresholds of 38 fix (0.74%).*
  - **Likely cause:** the rule (i) register shortcut. Polished prose looks like AI. *Corrected by 38: the accused Paragraphs are short and plain, not polished, and the L2/native gap is mostly ICNALE's long Paragraphs, which are never accused.*
- **Short Paragraphs (25–49 words)** are still only 44% caught. *Corrected by 38: that figure is the 1–49 band. Of the 103 test AI Paragraphs with 25–49 words, DeBERTa catches 102; the misses are the 128 under 25 words, which are Inconclusive by design.*
- **Unseen models:** 50% recall rests on 22 Paragraphs, so it is a pointer only.

**Next:**
1. Fix the Opus output bound and re-run a larger unseen-model slice (about 100 triplets, under US$1). *Done 2026-12-04 (16): 192 Paragraphs, DeBERTa recall 94% (98% at 25+ words), family right 91%; US$1.11.*
2. Look at the PERSUADE native writers DeBERTa accuses, to see what makes their prose look like AI. *Done 2026-12-04 (38): short, plain Paragraphs and formulaic conclusions, not polish.*
3. Stress tests (16) and Spliced documents (12).

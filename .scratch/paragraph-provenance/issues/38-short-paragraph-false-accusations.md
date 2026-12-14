# 38: Who DeBERTa falsely accuses, and why

**What to build:** Find out what the held-out Known-human writers DeBERTa falsely accuses have in common. Ticket 14 reported 1.78% of native writers accused against 0.53% of L2 writers, and guessed that polished prose looks like AI. Then propose a fix for the release criterion: at most 1% writer-level False accusations, 95% upper bound, native controls reported separately.

**Blocked by:** 14

**Status:** resolved (length-band thresholds built and fitted 2026-12-04)

- [x] `scripts/false_accusation_profile.py` rescores the `compare_scorers.py` pool at the saved operating point and writes `artifacts/full/false-accusations-deberta.json`, which includes every accused Paragraph
- [x] Accusation rates by corpus, cohort, prompt, proficiency and length band
- [x] Register medians of accused Paragraphs against unaccused ones and the test split
- [x] A fix is chosen (option 1, by the developer on 2026-12-04) and measured on writers that were not used to tune it

## Answer

**2026-12-04: Profile of the full run's DeBERTa (seed 42).**
- **Operating point:** temperature 1.90, AI threshold 0.989, minimum 25 words.
- **Pool:** 19,400 Paragraphs from 5,888 held-out writers, both halves of the pool.
- **Result:** 45 writers accused (0.76%).

**1. Length explains almost everything, and Paragraphs of 100 words or more are never accused.**

| Paragraph length | Writers | Accused | Rate |
|---|---|---|---|
| 25–49 words | 1,517 | 31 | 2.04% |
| 50–99 words | 2,636 | 14 | 0.53% |
| 100+ words | 4,782 | 0 | 0% |

A writer counts in every band where they have a Paragraph.

**2. The L2/native gap is mostly a corpus effect, not bias against native writers.**
- **ICNALE is never accused:** 0 of 2,411 L2 and 0 of 53 native writers. Its Paragraphs are long blocks, with a median of 219 words and none under 100.
- **ICNALE dominates the L2 cohort.** It holds over half the L2 writers, all with long Paragraphs that are never accused, so including it pulls the L2 rate down.
- **The other corpora have similar Paragraph lengths:** medians of 77–85 words, and 62–68% under 100. Here the rates are close:

  | Corpus and cohort | Writers | Accused | Rate |
  |---|---|---|---|
  | ELLIPSE L2 | 1,498 | 16 | 1.07% |
  | PELIC L2 | 427 | 7 | 1.64% |
  | PERSUADE L2 | 112 | 0 | 0% |
  | PERSUADE native | 1,301 | 21 | 1.61% |

  Non-ICNALE L2 is 23 of 2,037 (1.13%), against 1.61% for PERSUADE native, a ratio of 1.4 rather than 3.4.
- **The release criterion still fails for every short-Paragraph corpus,** native and L2 alike.

**3. The accused Paragraphs are plain, not polished.**

Medians:

| | Words | Mean sentence length | Sentence-length variance | Commas per 100 words | Characters per word | ARI |
|---|---|---|---|---|---|---|
| Accused native | 39 | 15.5 | 9 | 1.9 | 4.10 | 8.9 |
| Unaccused PERSUADE native | 85 | 19.8 | 37 | 2.8 | 4.37 | 9.5 |
| Test AI | 187 | 19.9 | 25 | 5.3 | 4.29 | 9.0 |

- **They are shorter, simpler and more even than other native writing.** They have short sentences of even length, few commas and shorter words.
- **"Polished prose looks like AI" is not supported.** The shared feature is even sentence lengths, the one feature where AI text is closer to them than students are.

**4. Formulaic closing Paragraphs are over-represented.**
- **Conclusions:** 11 of the 45 accused Paragraphs (24%) open with "In conclusion", "My conclusion", "So in the conclusion" or similar. Among the 9,465 non-ICNALE pool Paragraphs of 25–99 words, 6.3% do.
- **Typical example:** "In conclusion, graduating from high school early can help you get to your dreams quickly and gives you more time to be ready for the real world."

**5. Topic matters a little, and seeing the prompt in training does not.**
- **By prompt:** PERSUADE native writers on "Community service" are accused at 7.0% (6/86), and on "Cell phones at school" at 4.4% (4/91). Six prompts have none.
- **Prompt seen in training:** 1.46% when it was, 1.83% when it was not.

**Correction to ticket 14:** its "25–49 words: 44% caught" is the 1–49 band, where the 128 test AI Paragraphs under 25 words count as missed. Of the 103 with 25–49 words, DeBERTa catches 102. At 25 words and up, it catches 1,303 of 1,306 test AI Paragraphs.

**Options for the fix:**
1. **A threshold per length band** (25–49, 50–99, 100+), each tuned to the 1% bound. Short Paragraphs get a stricter threshold, and long ones can get a looser one. AI recall at 25–99 words is near 100% now, so there is room to give some up.
2. **Raise the minimum length to 50 words.** At the existing 50-word point, `scorer-comparison.json` gives an upper bound of 1.09% and native 1.08%, with recall 84%. That alone does not meet the criterion.
3. **Train on more short and concluding Human Paragraphs.** For example, weight Paragraphs under 50 words, or Paragraphs in the last position, so that formulaic closings are not learned as AI. This needs retraining and is the slowest option.

Option 1 is the cheapest and fits ticket 09's calibration. It must be tuned on the tuning half and reported on the other half.

**2026-12-04: Built option 1, a threshold per length band.**
- **Settings:** `DecisionSettings.length_thresholds` holds (shortest word count, AI threshold) pairs, and `decide` uses the band a Paragraph reaches. Old `decision.json` files without bands still load.
- **Tuning:** `calibration.tune_band_thresholds` starts with every threshold above all Human scores. It repeatedly lowers the band threshold that catches the most validation AI Paragraphs per newly accused writer. Every writer group must keep its 95% upper bound at or below 1% on the tuning half; here the groups are all writers and, on their own, native writers. Tests are in `tests/test_calibration.py`.
- **Comparison:** `scripts/compare_scorers.py` adds the operating point "length bands, …" and saves its settings as the main model's `deberta/decision.json`. The previous files are kept as `scorer-comparison.pre-38.json` and `deberta/decision.pre-38.json`.
- **Band labels:** the script's length bands now start at 1–24 and 25–49, so the mislabeled 1–49 row cannot recur.

**Fitted DeBERTa thresholds:**

| Band | AI threshold |
|---|---|
| 25–49 words | 0.9938 |
| 50–99 words | 0.9939 |
| 100+ words | 0.9616 |

- **Temperature:** 1.90.
- **Human threshold:** 0.5. Between it and the band threshold, a Paragraph is Inconclusive (low-confidence).
- **Binding constraint:** the native group. On the tuning half it has 2 of 678 accused (upper bound 0.93%), while all writers have 4 of 2,921 (upper bound 0.31%).

**Result on the report half** (writers never used for tuning):

| | One threshold (ticket 14) | Length bands |
|---|---|---|
| Writers accused | 25/2,967 (0.84%, UB 1.17%) | **11/2,967 (0.37%, UB 0.61%)** |
| Native writers | 12/676 (1.78%, UB 2.86%) | **5/676 (0.74%, UB 1.55%)** |
| L2 writers | 12/2,250 | 6/2,250 |
| ICNALE writers | 0/1,259 (UB 0.24%) | 0/1,259 (UB 0.24%) |
| ELLIPSE / PERSUADE / PELIC | 7 / 13 / 5 | 5 / 5 / 1 |
| AI recall, test | 90.9% | 89.6% |
| AI recall, 25–49 words | 99.0% | 92.2% |
| AI recall, 50–99 words | 99.1% | 94.2% |
| AI recall, 100+ words | 100% | 100% |
| AI recall, not ICNALE | 80.2% | 77.4% |
| Unseen models, 192 Paragraphs (ticket 16 set) | 94.3%, 3 called Human | 93.2%, none called Human |

**What this shows:**
- **False accusations fall by more than half for 1.3 points of recall.** Short Paragraphs give up the most recall, but still catch 92–94%.
- **The spec's release criterion** (spec: Release criterion) is the ICNALE upper bound at or below 1%, reported per country and for native controls. It passes at 0.24%, as it did before. Ticket 14 read the native control figure as part of the criterion; the spec only requires it to be reported.
- **The general cap** (spec: Calibration and decision) asks for an observed rate at or below 1% on held-out Known-human writers. It now holds overall (0.37%) and for native writers on their own (0.74%), which it did not before (1.78%).
- **Native writers' upper bound is still above 1% (1.55%).** With 676 writers in the report half, an upper bound under 1% allows at most 2 accused, so the true native rate would need to be near 0.15%. Native writers are short-paragraph writers by corpus, so this gap remains the weakest point.
- **The tuning is close to its limit.** The native group allowed only 2 accusations on the tuning half and 5 appeared on the report half, which is within sampling noise for a rate near 0.5%.

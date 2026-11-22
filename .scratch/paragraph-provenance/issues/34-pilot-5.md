# 34: Run pilot 5 with copied run-on sentences

**What to build:** Re-run the pilot gate (08) with run-on copying (33) and one candidate per counterpart, and record the result.
- Use `artifacts/pilot-5`, the same seed and the same shared ledger, and leave `--candidates-per-request` at 1. Spend so far is US$1.59 of the US$20 cap. The prompt changed, so all generations are new, at about US$0.27.
- Load `.env` so its `OPENAI_API_KEY` overrides the different Windows-wide key.
- If an OpenAI batch stalls, `python -m paragraph_provenance.batch_generation --complete-directly <job id>` finishes it through the regular API at 2× the price.

**Blocked by:** 33

**Status:** resolved (gate failed; next steps below)

- [x] Gate report saved, with rules i–iv and their measured values, compared against pilots 1–4
- [x] Register/readability features and sentence-length spread per Source compared against the pilot-4 table in 32
- [x] For counterparts asked for run-ons: how often the output has a sentence over 30 words
- [x] Rule ii and the top TF-IDF features checked for a new run-on giveaway
- [x] Length rejection rate per model and the complete-triplet count, compared against pilots 3 and 4
- [x] `scripts/topic_leakage.py artifacts/pilot-5` re-run (29)
- [x] ICNALE False accusations reported (26)
- [x] Decision recorded: pass, which unblocks 09 onward and 14, or fail with a fix list

## Answer

**2026-11-22: Gate fails on rule i again, but closer.** The register/readability baseline fell from 0.595 to 0.515. The run-ons fixed most of the sentence-shape shortcut. What is left is mostly word choice. The private outputs are in `artifacts/pilot-5/`. The second OpenAI batch took about 9 hours but finished on its own, so nothing was finished at the 2× price.

| Rule | Pilot 1 | Pilot 2 | Pilot 3 | Pilot 4 | Pilot 5 | Limit |
|---|---|---|---|---|---|---|
| i: register/readability baseline | ❌ 0.703 | ❌ 0.563 | ❌ 0.632 | ❌ 0.595 | ❌ **0.515** | ≤ 0.45 |
| ii: TF-IDF margin | ❌ 0.099 | ✅ 0.181 | ✅ 0.244 | ✅ 0.252 | ✅ 0.324 (TF-IDF 0.839) | ≥ 0.15 |
| iii: artifact tokens | ✅ | ✅ | ✅ | ✅ | ✅ | |
| iv: L2/native False-accusation ratio | ❌ 2.06 | ✅ 1.34 | ✅ 1.54 | ✅ 1.42 | ✅ 1.53 (10/25 vs 6/23 writers) | ≤ 2.0 |

Validation agrees: 0.559 (pilot 4: 0.553). The other baselines stay low: length 0.264, topic 0.167.

**The run-ons were written.** Among kept counterparts whose Human Paragraph has a sentence over 30 words (132 of 295):
- Claude wrote at least one in 86% (113), and at least as many as the student in 71% (94).
- ChatGPT wrote at least one in 81% (107), and at least as many in 63% (83).
- Without the request they almost never appear: 2 of 163 for Claude and 0 of 163 for ChatGPT.

Register features, as medians over the complete triplets (pilot 4: 326; pilot 5: 295). "Spread" is the longest sentence minus the shortest, in words:

| | sentence length | variance | characters/word | type-token ratio | function words | spread |
|---|---|---|---|---|---|---|
| Human, pilot 5 | 19.2 | 35.8 | 4.33 | 0.66 | 0.570 | 16 |
| Claude, pilot 5 | 18.0 | 14.8 | 4.13 | 0.74 | 0.574 | 11 |
| Claude, pilot 4 | 16.3 | 13.5 | 4.19 | 0.75 | 0.566 | 10 |
| ChatGPT, pilot 5 | 17.7 | 8.0 | 4.63 | 0.76 | 0.514 | 8 |
| ChatGPT, pilot 4 | 16.0 | 6.9 | 4.59 | 0.76 | 0.515 | 8 |

The median variance moved only a little, because only 45% of Paragraphs asked for a run-on. The baseline's weights show the change better. Sentence-length variance carried Human at +0.89 in pilot 4 and carries it at +0.11 now. Type-token ratio (Human −0.59) and characters per word (Claude −0.87, ChatGPT +0.48) now do the work.

**What still separates the Sources.** This check refits the baseline on train with features left out, and scores test with the gate's decision rule. It is a diagnosis only, not a change to the scorer:
- All six features score 0.515, which reproduces the gate.
- No single feature dominates any more. Alone, the sentence-length features score 0.29–0.33. The word-choice features score 0.40–0.41 each: type-token ratio, characters per word and function-word ratio.
- Leaving out type-token ratio and characters per word together gives 0.445, just under the limit.

So the remaining gap is vocabulary. AI repeats words less than students do (type-token ratio 0.74–0.76 against 0.66). ChatGPT also uses longer words and fewer function words. Claude uses slightly shorter words than the students.

**A new, smaller giveaway: how the run-ons are joined.** The models join clauses with ", and" 1.4 times per 100 words, against 0.39 for students. They use commas overall 4.8–6.1 times per 100 words, against 3.5. "and" is now the strongest Human TF-IDF feature (−3.89; pilot 3 −2.58, pilot 4 −2.41). It passes rule iii, because "and" is ordinary prose, not a generation artifact. Rule ii still passes with a wider margin. But it is a surface habit, and the next fix should not make it stronger. Students' long sentences have fewer commas than the models' run-ons.

**Other results:**
- **Size:** 295 complete triplets, with 84 incomplete. Pilot 3, also with one candidate, had 289. Pilot 4 had 326, because best-of-3 rescued counterparts.
- **Length rejections:** 107 of 758 (14%). Haiku 28% (pilot 3: 31%, pilot 4: 30%), gpt-5.6-luna 13% (14%, 14%), Sonnet 7% (10%, 9%), gpt-6-luna 8% (7%, 9%). Asking for run-ons did not push lengths out of range.
- **False accusations:** 16 of 48 test writers (pilot 4: 13 of 49). L2 writers 10 of 25, native-control writers 6 of 23. ICNALE accounts for 12 of its 37 writers (pilot 4: 9 of 38). This is worse, even though rule iv passes.
- **Topic masking (29):** test macro-F1 0.839 → 0.875, False accusations 16 → 11 writers. It still helps, and it is still a model change.
- **Spend:** US$0.28 this run. The ledger total is US$1.87 of the US$20 cap.

**What this shows:** copying run-ons closed most of the sentence-shape shortcut that pilots 2–4 could not. The baseline is now 0.065 above the limit, and the gap left is word repetition and word length.

**Options for the next fix (needs a decision):**
1. **Copy the student's word repetition, and join run-ons the student's way.** Ask the model to reuse the student's key words instead of varying them with synonyms, and to keep to short common words. When writing a run-on, ask it to use fewer commas, the way the student's long sentences do. This targets type-token ratio, characters per word and the ", and" habit together. It is prompt-only, at about US$0.28 per pilot.
2. **Option 1 plus best-of-3 selection.** In pilot 4, candidates were too alike for selection to help (0.007). Now that the gap is only 0.065, the same selection might cover it. It costs about 3×, about US$0.85, and selection matches on the baseline's own features, so the caveat from 31 applies.
3. **Stop here and record the limit.** Report rule i as failed at 0.515, with this evidence. The spec forbids moving the threshold, so this means accepting a failed gate, not passing it.

## Comments

**2026-11-22: Decision.** Option 3: stop and record rule i as failed at 0.515. No sixth pilot. The thresholds are unchanged. The full run (14) stays blocked unless scaling against a failed gate is decided separately. Recorded in ADR-0005.

# 36: Run pilot 6 with repeated words and plainer run-ons

**What to build:** Re-run the pilot gate (08) with the prompt from 35, and record the result next to pilots 1–5.
- Use `artifacts/pilot-6`, seed 42, the shared ledger and one candidate per counterpart. The prompt changed, so every generation is new. Pilot 5 cost US$0.28, and the ledger stood at US$1.87 before this run.
- Load `.env` with override, because the Windows-wide `OPENAI_API_KEY` is different.

**Blocked by:** 35

**Status:** resolved (gate failed on rule i)

- [x] Gate report saved, with rules i–iv compared against pilots 1–5
- [x] Register features per Source (type-token ratio, characters per word, function words, commas and ", and" per 100 words) compared against pilot 5
- [x] Top TF-IDF features checked for a new giveaway
- [x] Length rejections and the complete-triplet count compared against pilot 5
- [x] Decision recorded: pass, which unblocks 14, or fail

## Answer

**2026-12-03: The gate fails on rule i again: 0.560 on test, against 0.515 in pilot 5.** Validation moved the other way, to 0.391, which would pass, but the gate is pre-registered on test. The private outputs are in `artifacts/pilot-6/`.

| Rule | Pilot 1 | Pilot 2 | Pilot 3 | Pilot 4 | Pilot 5 | Pilot 6 | Limit |
|---|---|---|---|---|---|---|---|
| i: register/readability baseline (test) | ❌ 0.703 | ❌ 0.563 | ❌ 0.632 | ❌ 0.595 | ❌ 0.515 | ❌ **0.560** | ≤ 0.45 |
| i: same baseline on validation (not the gate) | | | | | 0.559 | 0.391 | |
| ii: TF-IDF margin | ❌ 0.099 | ✅ 0.181 | ✅ 0.244 | ✅ 0.252 | ✅ 0.324 | ✅ 0.291 (TF-IDF 0.852) | ≥ 0.15 |
| iii: artifact tokens | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | |
| iv: L2/native False-accusation ratio | ❌ 2.06 | ✅ 1.34 | ✅ 1.54 | ✅ 1.42 | ✅ 1.53 | ✅ 1.52 (9/26 vs 5/22 writers) | ≤ 2.0 |

The length baseline scores 0.254 and the topic baseline 0.167.

**Register features**, as medians over the complete triplets (pilot 5: 295; pilot 6: 298). The last three columns are per 100 words:

| | sentence length | variance | characters/word | type-token ratio | function words | ", and" | bare "and" | commas |
|---|---|---|---|---|---|---|---|---|
| Human, pilot 6 | 19.0 | 35.5 | 4.35 | 0.66 | 0.571 | 0.31 | 2.37 | 3.48 |
| Claude, pilot 6 | 16.8 | 14.9 | 4.06 | **0.71** | 0.588 | 0.19 | 4.07 | **0.86** |
| Claude, pilot 5 | 18.0 | 14.8 | 4.13 | 0.74 | 0.574 | 1.60 | 2.61 | 4.86 |
| ChatGPT, pilot 6 | 17.0 | 6.8 | 4.49 | **0.70** | 0.538 | 0.15 | 4.33 | **1.07** |
| ChatGPT, pilot 5 | 17.7 | 8.0 | 4.63 | 0.76 | 0.514 | 1.49 | 2.49 | 6.44 |

**What worked:**
- **Word repetition.** The type-token ratio gap roughly halved, from 0.08–0.10 to 0.04–0.05. Alone it now scores 0.307 on test (pilot 5: 0.404). Its Human weight in the baseline fell from −0.59 to −0.24.
- **", and".** It is gone: 0.15–0.19 per 100 words against 0.31 for students.

**What overshot:**
- **Commas.** "Use few commas" plus "no comma before them" took the models from 4.9–6.4 commas per 100 words to 0.9–1.1, against 3.5 for students. The confound features and the TF-IDF tokenizer ignore punctuation, so the gate cannot see this. DeBERTa can.
- **Bare "and".** It is now 4.1–4.3 per 100 words against 2.4. "and" is a stronger Human TF-IDF feature than before (−4.11; pilot 5 −3.89).

**What still separates the Sources:**
- **Characters per word, in opposite directions.** Claude writes shorter words than students (4.06) and ChatGPT longer ones (4.49). One shared prompt cannot fix both. Alone this feature scores 0.405 on test, the strongest single feature.
- **Function-word ratio** scores 0.393 alone.

**The test split is small.** It has 210 Paragraphs. Test and validation disagree by 0.17 here, against 0.04 in pilot 5, so one pilot's rule-i score has wide error bars. The gate was pre-registered on test, and test fails. Moving to validation now would be moving the goalposts.

**Other results:**
- **Size:** 298 complete triplets, with 81 incomplete (pilot 5: 295 and 84).
- **Length rejections:** Haiku 59, gpt-5.6-luna 21, gpt-6-luna 15, Sonnet 11 (pilot 5: 54, 25, 15, 13).
- **False accusations at 0.5:** 14 of 48 test writers (pilot 5: 16), including 10 of 37 ICNALE writers.
- **Spend:** US$0.29. That includes US$0.018 to finish the second ChatGPT batch directly. It sat at 0 of 190 after 4.4 hours and was cancelled. The ledger total is US$2.16 of US$20.

**Decision needed.** Rule i still fails. The options:
1. **Accept the failed gate and decide on the full run separately** (ADR-0005). Pilot 5 and pilot 6 both sit at 0.52–0.56.
2. **Pilot 7** (about US$0.29):
   - drop "Use few commas" and the "no comma before them" wording, keeping the word-repetition line;
   - give the word-length guidance per model family: "plain short words" only for ChatGPT, and no extra push for Claude, whose words are already shorter than students'.
   
   Expect it to close characters per word only partly, as each earlier fix did.

**2026-12-03: In progress.** Submitted in three batches: Claude 379 requests, and ChatGPT 189 and 190. The Claude batch and the first ChatGPT batch finished. The second ChatGPT batch (`batch_6b1114b49da48190a8442f4a854b9d15`) was still running when the local run hit its 2-hour limit, and reading its status kept timing out. Rerunning the same command resumes from the ledger and never pays twice. If the batch stalls, `python -m paragraph_provenance.batch_generation --complete-directly <job id>` finishes it through the regular API at 2× the price.

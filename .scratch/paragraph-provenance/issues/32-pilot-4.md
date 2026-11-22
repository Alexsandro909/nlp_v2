# 32: Run pilot 4 with best-of-3 selection

**What to build:** Re-run the pilot gate (08) with best-of-3 selection (31) and record the result.
- Use `artifacts/pilot-4`, `--candidates-per-request 3`, the same seed and the same shared ledger. Spend so far is US$0.78 of the US$20 cap. All requests are new because the request now carries a candidate index, so expect about US$0.80.
- Load `.env` so its `OPENAI_API_KEY` overrides the different Windows-wide key.
- If an OpenAI batch stalls, `python -m paragraph_provenance.batch_generation --complete-directly <job id>` finishes it through the regular API at 2× the price.

**Blocked by:** 31

**Status:** resolved (gate failed; next steps below)

- [x] Gate report saved, with rules i–iv and their measured values, compared against pilots 1–3
- [x] Register/readability features per Source compared against the pilot-3 table in 30
- [x] How far selection moved each feature: kept candidates against candidate 0 alone (31)
- [x] Length rejection rate per model, and the complete-triplet count, compared against pilot 3
- [x] `scripts/topic_leakage.py artifacts/pilot-4` re-run (29)
- [x] ICNALE False accusations reported from the `eval-only` breakdown (26)
- [x] Decision recorded: pass, which unblocks 09 onward and 14, or fail with a fix list

## Answer

**2026-11-22: Gate fails on rule i again. Best-of-3 selection barely helped.** The private outputs are in `artifacts/pilot-4/`.

| Rule | Pilot 1 | Pilot 2 | Pilot 3 | Pilot 4 | Limit |
|---|---|---|---|---|---|
| i: register/readability baseline | ❌ 0.703 | ❌ 0.563 | ❌ 0.632 | ❌ **0.595** | ≤ 0.45 |
| ii: TF-IDF margin | ❌ 0.099 | ✅ 0.181 | ✅ 0.244 | ✅ 0.252 (TF-IDF 0.847) | ≥ 0.15 |
| iii: artifact tokens | ✅ | ✅ | ✅ | ✅ | |
| iv: L2/native False-accusation ratio | ❌ 2.06 | ✅ 1.34 | ✅ 1.54 | ✅ 1.42 (8/26 vs 5/23 writers) | ≤ 2.0 |

**What selection did.** The fair comparison is the same 326 triplets, keeping the first passing candidate instead of the closest. That scores 0.602 on test with the gate's own decision rule. Selection scores 0.595, so it gained 0.007. The drop from pilot 3's 0.632 comes mostly from a different and larger set of triplets, not from selection.

Register features, as medians over the 326 complete triplets. "Spread" is the longest sentence minus the shortest, in words:

| | sentence length | variance | characters/word | type-token ratio | spread |
|---|---|---|---|---|---|
| Human | 19.0 | 33.1 | 4.34 | 0.67 | 16 |
| Claude, kept | 16.3 | 13.5 | 4.19 | 0.75 | 10 |
| Claude, candidate 0 | 15.8 | 13.8 | 4.11 | 0.75 | 10 |
| ChatGPT, kept | 16.0 | 6.9 | 4.59 | 0.76 | 8 |
| ChatGPT, candidate 0 | 15.9 | 6.5 | 4.67 | 0.78 | 7 |

**Why it barely helped:** the three candidates are too alike. For ChatGPT, sentence-length variance differs by a median of 6.4 between its candidates, against a median gap of 27.8 to the Human Paragraph. In only 90 of 326 ChatGPT counterparts did any candidate reach the Human variance (Claude: 135 of 326). Picking among near-copies of one model's style cannot close a gap that is systematic. A larger n would mostly buy more near-copies.
- The baseline still leans on sentence-length variance (Human +0.89) and type-token ratio (Human −0.44). Characters per word now separates Claude (−0.66) from ChatGPT (+0.53) more than either from Human.
- Validation shows the same picture (0.553 selected, 0.546 first passing), so this is not only ICNALE.

**Other results:**
- **Size:** 326 complete triplets, up from 289. 89 counterparts were kept only because a second or third candidate passed (31 had one passing candidate, 58 had two).
- **Length rejections:** these are per candidate. Haiku 30% (pilot 3: 31%), gpt-5.6-luna 14% (14%), Sonnet 9% (10%), gpt-6-luna 9% (7%).
- **Kept index:** candidates 0, 1 and 2 were kept 218, 216 and 218 times.
- **Sign-offs (28):** 3 trimmed, none rejected.
- **False accusations:** 13 of 49 test writers, against 17 of 46 in pilot 3. ICNALE accounts for 9 of the 21 accused Paragraphs, 9 of its 38 writers.
- **Topic masking (29):** test macro-F1 0.847 → 0.871, False accusations 13 → 9 writers. It still helps, and it is still a model change.
- **Spend:** US$0.81 this run, US$1.59 in total.

**What this shows:** neither prompting (30) nor selecting among a model's own outputs (this pilot) gives AI text the uneven sentences of student writing. The unevenness has to be asked for directly.

**Options for the next fix (needs a decision):**
1. **Allow the student's punctuation habits** (option 2 from 30). Let the prompt copy run-ons and comma splices when the student's own preceding Paragraphs have them. This relaxes the "no deliberate mistakes" decision from 19. It is the only lever left that targets the cause.
2. **Stop here and record the limit.** Report rule i as failed, with this evidence, and decide whether to scale with a documented register shortcut. The spec forbids moving the threshold, so this means accepting a failed gate, not passing it.

Best-of-n costs 3× and gave 0.007. Unless it is kept for the extra complete triplets, set `--candidates-per-request` back to 1.

## Comments

**2026-11-22: Decision.** Option 1, copying the student's run-ons, built in 33. Back to one candidate per counterpart. Measured in pilot 5 (34).

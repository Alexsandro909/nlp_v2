# 30: Run pilot 3 after the register and length fixes

**What to build:** Re-run the pilot gate (08) with tickets 25, 27 and 28 in place, and record the result.
- Use `artifacts/pilot-3` and the same shared ledger. Spend so far is US$0.507 of the US$20 cap. Every prompt changed, so all generations are new, at about US$0.30 like pilot 2.
- Load `.env` so its `OPENAI_API_KEY` overrides the different Windows-wide key.
- If an OpenAI batch stalls, `python -m paragraph_provenance.batch_generation --complete-directly <job id>` finishes it through the regular API at 2× the price.

**Blocked by:** 25, 27, 28

**Status:** resolved (gate failed; next steps below)

- [x] Gate report saved, with rules i–iv and their measured values, compared against pilots 1 and 2
- [x] Register/readability features per Source compared against the pilot-2 table in 25
- [x] Length rejection rate per model compared against the table in 27
- [x] Count of trimmed sign-offs and placeholder rejections (28)
- [x] `scripts/topic_leakage.py artifacts/pilot-3` re-run (29)
- [x] ICNALE False accusations reported from the `eval-only` breakdown (26)
- [x] Decision recorded: pass, which unblocks 09 onward and 14, or fail with a fix list

## Answer

**2026-11-22: Gate fails on rule i again, and rule i got worse.** The private outputs are in `artifacts/pilot-3/`. The run was interrupted twice by PC restarts and resumed from the ledger with no new submissions.

| Rule | Pilot 1 | Pilot 2 | Pilot 3 | Limit |
|---|---|---|---|---|
| i: register/readability baseline | ❌ 0.703 | ❌ 0.563 | ❌ **0.632** | ≤ 0.45 |
| ii: TF-IDF margin | ❌ 0.099 | ✅ 0.181 | ✅ 0.244 (TF-IDF 0.876) | ≥ 0.15 |
| iii: artifact tokens | ✅ | ✅ | ✅ | |
| iv: L2/native False-accusation ratio | ❌ 2.06 | ✅ 1.34 | ✅ 1.54 (11/25 vs 6/21 writers) | ≤ 2.0 |

**Register features (medians over 289 triplets):**

| | sentence length | sentence-length variance | characters/word | type-token ratio |
|---|---|---|---|---|
| Human | 18.9 | 31.2 | 4.33 | 0.66 |
| Claude | 16.0 | 11.3 | 4.14 | 0.76 |
| ChatGPT | 15.8 | 6.7 | 4.70 | 0.77 |

- **Sentence-count matching half-worked.** AI Paragraphs had the Human sentence count 60% of the time (Claude 166 of 289, ChatGPT 175), and 35% had more sentences. The mean-sentence-length weight fell to about 0.1.
- **But AI sentences got more even, not less.** The spread between the shortest and longest sentence is 8 (ChatGPT) or 11 (Claude) words against 19 for Human, despite the prompt naming both. Sentence-length variance is still the top weight (Human +1.62).
- **Word length moved past the target for Claude** (4.14, now shorter than Human) but not for ChatGPT (4.70).
- **A new gap:** type-token ratio. Human writers repeat words (0.66), AI barely does (0.76–0.77). Weight: Human −0.44, Claude +0.36.
- **Length:** 118 of 758 rejected (16%). Haiku 31%, down from 49%. gpt-5.6-luna 14%, up from 8%. Sonnet 10%, gpt-6-luna 7%.
- **Size:** 289 complete triplets, close to the target of about 300.
- **Sign-offs (28):** none trimmed or rejected in this run.
- **False accusations:** 17 of 46 test writers. ICNALE accounts for 13 of the 17 accused Paragraphs (13 of 36 ICNALE writers).
- **Topic masking (29):** test macro-F1 0.876 → 0.887, False accusations 17 → 12 writers. It still helps, but it is still a model change.
- **Spend:** US$0.27 this run, US$0.78 in total.

**What this shows:** prompts can match sentence count but not sentence unevenness. Human unevenness comes largely from run-on sentences and missing full stops, which the prompt forbids as deliberate mistakes. More prompt wording is unlikely to close it.

**Options for the next fix (needs a decision):**
1. **Best-of-n selection:** generate 3 candidates per request and keep the one whose register features are closest to its Human Paragraph. This is data matching like length matching. It costs about 3× (about US$0.80 per pilot).
2. **Allow the student's punctuation habits:** let the prompt copy run-ons and comma splices when the student's own preceding Paragraphs have them. This relaxes the "no deliberate mistakes" decision from 19.
3. Both.

## Comments

**2026-11-22: Decision.** Option 1, best-of-n selection. It is built in 31 and measured in pilot 4 (32). Option 2 was not chosen, so the "no deliberate mistakes" decision from 19 stands.

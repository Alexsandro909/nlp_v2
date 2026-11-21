# 25: Close the remaining register gap

**What to build:** Make AI counterparts match the Human Paragraph's sentence shape and word choice, so the register/readability baseline drops below 0.45 (gate rule i).
- Pilot 2 (23) failed rule i only: the register/readability baseline scored 0.563. It found 61 of 68 ChatGPT test Paragraphs.
- Stop mapping ICNALE native (`XX`) writers to "advanced". That mapping produced academic prose for casual timed essays.

Failure means fixing the data, not tuning the model, so do not change the confound scorer or the gate thresholds.

**Blocked by:** 23

**Status:** ready-for-human (built; its measurement happens in the paid re-run, 30)

- [x] The baseline's main features are measured on pilot 2, per Source and level
- [x] The prompt targets those features, and the choice is recorded
- [ ] Pilot 3 shows the register/readability baseline at or below 0.45 on test

## Comments

**2026-11-21: What pilot 2 shows.** These are the baseline's six features as medians over all 262 triplets:

| | sentence length | sentence-length variance | characters/word | type-token ratio |
|---|---|---|---|---|
| Human | 19.5 | 38.2 | 4.32 | 0.63 |
| Claude | 16.9 | 18.6 | 4.43 | 0.71 |
| ChatGPT | 16.1 | 14.7 | 4.85 | 0.72 |

- The largest weights are on sentence-length variance (ChatGPT −1.91, Human +2.24) and mean sentence length (ChatGPT −0.73, Human +0.80). Characters per word comes next (ChatGPT +0.92, Human −0.65).
- Human writers at every level write longer, more uneven sentences, mostly run-ons. Basic Human Paragraphs average 21.8 words per sentence, but the "basic" prompt asked for "short, simple sentences". AI basic text came out at 12–14.
- Human vocabulary barely changes with level: 4.28–4.42 characters per word from basic to advanced. The "advanced" prompt asked for "a good range of vocabulary", so ChatGPT advanced text reached 5.61.
- ICNALE native writers in the full corpus average 23–26 words per sentence with variance above 90. They are not like "advanced" learners.

**Built:**
- **Sentence shape is matched like length.** Each request carries the Human Paragraph's words per sentence (`target_sentence_lengths`), counted with the same splitter as the baseline (`text.sentence_lengths`). The prompt asks for the same number of sentences and its shortest and longest sentence, scaled to the requested word range (27). A one-sentence Paragraph is asked for as a single sentence. The glossary's Matched triplet now says "at its length and sentence count".
- **Level wording no longer sets sentence length or rewards vocabulary.** All three levels describe everyday vocabulary, and every prompt adds "Use short, common words, as a student writing quickly would."
- **ICNALE `XX` writers get no level** (`proficiency` None). They show as `unknown` in the proficiency breakdown.
- Still no deliberate mistakes.
- Not measured with spend yet. Pilot 3 (30) checks rule i.

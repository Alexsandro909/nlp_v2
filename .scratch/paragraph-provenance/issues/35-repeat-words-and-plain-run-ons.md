# 35: Reuse the student's words and join run-ons without commas

**What to build:** Option 1 from ticket 34. Close the word-choice gap that pilot 5 left in rule i (0.515 against ≤ 0.45), and remove the ", and" run-on habit, with prompt changes only.
- Pilot 5 left the remaining gap in word choice. AI type-token ratio is 0.74–0.76 against 0.66 for students. ChatGPT uses longer words (4.63 characters per word against 4.33) and fewer function words.
- The models joined run-on clauses with ", and" 1.5–1.6 times per 100 words, against 0.32 for students. They also used 4.9–6.4 commas per 100 words, against 3.5. Students join run-on clauses with a bare "and" (2.4 per 100 words).

This reopens the 2026-11-22 decision in ADR-0005 not to run a sixth pilot. The developer chose on 2026-12-03 to try it before deciding on the full run (14). The gate thresholds and the confound scorer stay unchanged.

**Blocked by:** 34

**Status:** resolved (built; pilot 6 (36) fixed word repetition but overshot on commas, and rule i still fails)

- [x] Every prompt asks the model to keep reusing the same key words instead of switching to synonyms, and to use few commas
- [x] The run-on request asks for clauses joined with "and", "so" or "because", usually with no comma before them. It no longer says "commas" or "comma splice"
- [x] Every other deliberate mistake is still forbidden
- [x] Pilot 6 (36) measured it: type-token ratio gap halved, commas overshot, rule i 0.560 on test

## Comments

**2026-12-03: Built.** Two changes in `generation_config.py`:
- `REPEAT_WORDS` follows `PLAIN_WORDS` in every prompt: "Keep reusing the same key words instead of switching to synonyms, the way students repeat themselves. Use few commas."
- `_run_ons` now says: "keep adding clauses with "and", "so" or "because" where a full stop would normally go, usually with no comma before them."

The comma counts per 100 words in pilot 5, measured over the Paragraphs of complete triplets:

| | ", and" | bare "and" | all commas | "so" | "also" |
|---|---|---|---|---|---|
| Human | 0.32 | 2.39 | 3.51 | 0.42 | 0.41 |
| Claude | 1.60 | 2.61 | 4.86 | 0.70 | 0.60 |
| ChatGPT | 1.49 | 2.49 | 6.44 | 0.44 | 1.03 |

Tests updated: `test_prompt_matches_the_writer_level_and_states_a_hard_word_range` and `test_prompt_copies_run_on_sentences_only_when_the_human_paragraph_has_them`.

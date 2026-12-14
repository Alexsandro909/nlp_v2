# 37: Generation prompt for the full run

**What to build:** The prompt for the full run (14), picked from what pilots 5 and 6 measured. Chosen by the developer on 2026-12-03.
- Keep pilot 6's word-repetition line, without "Use few commas". It halved the type-token ratio gap (0.74–0.76 down to 0.70–0.71, against 0.66 for students).
- Go back to pilot 5's run-on wording ("join several clauses with commas or "and" … comma splice").

The reason: DeBERTa reads punctuation. Pilot 6's comma instructions left AI text with 0.9–1.1 commas per 100 words against 3.5 for students, which is about a 4× gap. Pilot 5's wording gave 4.9–6.4, about 1.5×, though with the ", and" habit.

This exact combination has not been piloted. The full run's own gate report and register table measure it.

**Blocked by:** 36

**Status:** resolved (built; measured by 14)

- [x] `REPEAT_WORDS` is "Keep reusing the same key words instead of switching to synonyms, the way students repeat themselves." and no longer says anything about commas
- [x] `_run_ons` uses pilot 5's wording again
- [x] Tests updated: no prompt mentions commas outside the run-on request

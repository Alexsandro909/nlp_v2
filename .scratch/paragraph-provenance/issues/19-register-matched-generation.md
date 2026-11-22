# 19: Register-matched generation

**What to build:** Make each AI counterpart match the register and proficiency of the Human writer it is paired with, so that a register/readability baseline can no longer separate the Sources.
- The pilot (08) failed rules i and ii. The register/readability confound scored 0.70 macro-F1 on test (limit 0.45), which left TF-IDF only 0.10 ahead (minimum 0.15). The AI text is measurably more polished than the learner text it is matched with.
- Give the Generator the writer's level and register. Paragraph metadata today carries only `l1` and `ell_status`, so the readers (04) must also carry proficiency where the corpus has it (for example PELIC level, ELLIPSE scores, ICNALE's CEFR band). Also give the writer's own preceding paragraphs as a style sample.
- Revisit the five Prompt styles. "L2 persona" names only a first language, and the other four push towards polished prose.
- Measure the register gap offline on the existing pilot outputs before spending: run the confound scorer on a small regenerated sample.

Failure means fixing the data, not tuning the model, so do not change the confound scorer or the gate thresholds.

**Blocked by:** 08

**Status:** ready-for-human (built; its measurement happens in the paid re-run, 23)

- [x] The prompt carries writer level/register, and the choice of fields is recorded in the generation config snapshot
- [ ] A small regenerated sample shows the register/readability confound dropping clearly towards 0.45
- [ ] Spend for the sample is recorded in the ledger

## Comments

**2026-11-21: Built. Decisions agreed with the user:**
- **Signal:** a level plus an own-text sample. Readers now set `proficiency` (basic, intermediate or advanced) from each corpus's own measure:
  - PELIC `level_id`: 2 → basic, 3–4 → intermediate, 5 → advanced
  - ELLIPSE `Overall`: ≤2.0 → basic, ≥4.0 → advanced
  - PERSUADE holistic score: 1–2 → basic, 5–6 → advanced
  - ICNALE CEFR band: A2 → basic, B1 → intermediate, B2 and ENS → advanced
  - Every document in all four corpora gets a level. The prompt describes the level and, when the Paragraph has preceding paragraphs, asks the model to match their vocabulary, sentence length and tone.
- **No deliberate mistakes:** the prompt says so explicitly.
- **All 5 Prompt styles kept:** each one gets the level and style lines.
- The false-accusation report now also breaks down by `proficiency`.
- Not yet measured with spend. Ticket 23's re-run checks the register/readability confound against 0.45.

**2026-11-22: Relaxed.** The "no deliberate mistakes" rule now has one exception. Run-on sentences are copied when the matched Human Paragraph has them (33). Pilots 3 and 4 showed the register gap cannot close without it (30, 32).

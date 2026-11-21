# 19: Register-matched generation

**What to build:** Make each AI counterpart match the register and proficiency of the Human writer it is paired with, so that a register/readability baseline can no longer separate the Sources.
- The pilot (08) failed rules i and ii. The register/readability confound scored 0.70 macro-F1 on test (limit 0.45), which left TF-IDF only 0.10 ahead (minimum 0.15). The AI text is measurably more polished than the learner text it is matched with.
- Give the Generator the writer's level and register. Paragraph metadata today carries only `l1` and `ell_status`, so the readers (04) must also carry proficiency where the corpus has it (for example PELIC level, ELLIPSE scores, ICNALE's CEFR band). Also give the writer's own preceding paragraphs as a style sample.
- Revisit the five Prompt styles. "L2 persona" names only a first language, and the other four push towards polished prose.
- Measure the register gap offline on the existing pilot outputs before spending: run the confound scorer on a small regenerated sample.

Failure means fixing the data, not tuning the model, so do not change the confound scorer or the gate thresholds.

**Blocked by:** 08

**Status:** needs-triage

- [ ] The prompt carries writer level/register, and the choice of fields is recorded in the generation config snapshot
- [ ] A small regenerated sample shows the register/readability confound dropping clearly towards 0.45
- [ ] Spend for the sample is recorded in the ledger

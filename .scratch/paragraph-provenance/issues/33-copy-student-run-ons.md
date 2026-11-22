# 33: Copy the student's run-on sentences

**What to build:** Let the prompt ask for run-on sentences when the student wrote them, so AI sentence lengths become as uneven as Human ones and the register/readability baseline drops below 0.45 (gate rule i).
- Pilot 4 (32) failed rule i at 0.595. Best-of-3 selection gained only 0.007, because a model's candidates are too alike. For ChatGPT, sentence-length variance differs by a median of 6.4 between its candidates, against a gap of 27.8 to the Human Paragraph.
- Human unevenness comes mostly from long run-on sentences, which the prompt forbade as deliberate mistakes (19).

This is option 1 from ticket 32, chosen 2026-11-22. It relaxes the "no deliberate mistakes" decision from 19, for run-ons only. Best-of-n (31) goes back to one candidate per counterpart.

Failure means fixing the data, not tuning the model, so the confound scorer and the gate thresholds are unchanged.

**Blocked by:** 32

**Status:** resolved (built and measured in 34; rule i improved to 0.515 but did not pass)

- [x] The prompt asks for run-ons only when the matched Human Paragraph has them
- [x] Every other kind of deliberate mistake is still forbidden
- [x] Pilot 5 (34) measured it: 0.515, down from 0.595, not at or below 0.45. Run-ons were written in 81–86% of the counterparts that asked for them

## Comments

**2026-11-22: Built.**
- **Where the habit comes from:** the matched Human Paragraph, the same way its length and sentence count are already copied (25). The decision in 32 said "the student's preceding Paragraphs", but pilot 4 showed that would miss the essays that matter most:
  - 100 of 326 Paragraphs have no preceding Paragraph. That includes all 38 ICNALE Paragraphs, which are half of the gate's Human test Paragraphs.
  - Where a preceding Paragraph exists, whether it has a run-on predicts the matched Paragraph only 67% of the time (152 of 226).
  
  Either way, the habit is the student's own writing.
- **What counts as a run-on:** a sentence over 30 words, as split by `text.sentence_lengths`, the baseline's own splitter (`RUN_ON_WORDS`). The median Human sentence in pilot 4 is 19 words, and 132 of 326 Human Paragraphs have at least one sentence over 30.
- **The prompt:** when the Human Paragraph has n such sentences, it says "This student runs sentences together. Write your [n] longest sentence(s) the same way: join several clauses with commas or "and" where a full stop would normally go, as in a run-on sentence or comma splice. Apart from that, do not add deliberate mistakes." Otherwise it keeps "Do not add deliberate mistakes." The count is given instead of a word length, so it doesn't clash with the scaled sentence lengths (27).
- **Caveat:** this makes some AI training text less polished than what students typically get from AI. It is matched to each student's own habits, though. TF-IDF still has to beat the baselines by 0.15 (rule ii), so the run-ons must not become a new giveaway that only AI text has.
- **Cost:** one candidate per counterpart again, about US$0.27 like pilot 3. Spend so far is US$1.59 of the US$20 cap.
- Test: `test_prompt_copies_run_on_sentences_only_when_the_human_paragraph_has_them`. All 71 tests pass.

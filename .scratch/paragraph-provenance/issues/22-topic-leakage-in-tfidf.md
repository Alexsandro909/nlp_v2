# 22: Topic leakage in TF-IDF features

**What to build:** Keep assignment-topic words from carrying the Source signal.
- The top pilot features (08) include topic nouns such as *students*, *adventure*, *evidence* and *protecting*. AI counterparts may drift towards the prompt's surface topic more than learners do.
- Check that the AI counterparts stay on the same prompt as their Human Paragraph, and measure how far topic words carry Source signal.
- Consider masking prompt-specific nouns, meaning words from the assignment prompt, before feature extraction. Record the effect on the topic confound and on TF-IDF.

**Blocked by:** 08

**Status:** resolved

- [x] Topic-word contribution is measured on the pilot data
- [x] A decision (mask or not) is recorded with the measured effect

## Answer

**2026-11-21: Do not mask, and re-measure in 23.** `scripts/topic_leakage.py` retrains TF-IDF with each Paragraph's assignment-prompt words masked:

| | validation F1 | test F1 | eval-only F1 | test False accusations |
|---|---|---|---|---|
| baseline | 0.633 | 0.802 | 0.821 | 12/27 writers |
| prompt words masked | 0.624 | 0.813 | 0.867 | 9/27 writers |

- Prompt words are only 7.5% of train tokens, and the differences are within noise (3 writers).
- Masking would also need the assignment prompt when scoring, which a real user may not supply.
- Topic words are not what drives the signal. Re-run the script on ticket 23's output.

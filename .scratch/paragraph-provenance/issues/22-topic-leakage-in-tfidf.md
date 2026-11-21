# 22: Topic leakage in TF-IDF features

**What to build:** Keep assignment-topic words from carrying the Source signal.
- The top pilot features (08) include topic nouns such as *students*, *adventure*, *evidence* and *protecting*. AI counterparts may drift towards the prompt's surface topic more than learners do.
- Check that the AI counterparts stay on the same prompt as their Human Paragraph, and measure how far topic words carry Source signal.
- Consider masking prompt-specific nouns, meaning words from the assignment prompt, before feature extraction. Record the effect on the topic confound and on TF-IDF.

**Blocked by:** 08

**Status:** needs-triage

- [ ] Topic-word contribution is measured on the pilot data
- [ ] A decision (mask or not) is recorded with the measured effect

# 23: Re-run the pilot after the data fixes

**What to build:** Re-run the pilot gate (08) on the fixed data and record the result.
- Use a new output directory and the same shared ledger. Spend so far is US$0.198 of the US$20 cap.
- Use the new 500-candidate default, and re-run `scripts/topic_leakage.py` on the output (22).
- Re-measure rule iv. The pilot's 2.06 L2/native ratio (limit 2.0) rests on only 16 and 11 writers.
- Re-derive the minimum Paragraph length. The pilot's provisional floor is 50 words, because no length bin came near the 1% cap.

**Blocked by:** 19, 20, 21, 22, 24

**Status:** resolved (gate failed; fixes proposed below)

- [x] Gate report saved, rules i–iv summarised with measured values
- [x] At least 30 misclassified Paragraphs reviewed, with notes
- [x] Decision recorded: pass, which unblocks 09 onward, or fail with a fix list
- [x] Minimum Paragraph length proposed with its evidence

## Answer

Full results are in GitHub #9 (issuecomment-7064825044). The private outputs are in `artifacts/pilot-2/`.

- **Gate fails on rule i only.** The register/readability baseline scores 0.563 against a limit of 0.45. Rule ii passes (margin 0.181), as do rules iii and iv (ratio 1.34). Rule iv passes because native writers are now falsely accused more often (0.27 to 0.42), not because L2 writers are accused less (0.56).
- **24 of 49 Human test writers are falsely accused.** 20 of the 33 accused Paragraphs are ICNALE, which has no training data, unseen prompts, and essays about 2.4× longer than training Paragraphs.
- **Dataset:** 262 complete triplets. Claude outputs are still rejected for length about 28% of the time, nearly all too long (median 1.4–1.75× target across models).
- **The remaining register gap is ChatGPT.** It uses longer words and very even sentence lengths.
- **Topic masking now helps** (test macro-F1 0.745 to 0.779), so decision 22 should be revisited.
- **Spend:** US$0.309 this run, US$0.507 in total.

**Proposed fixes:**
1. Take ICNALE out of the gate's test set.
2. Close the ChatGPT register gap, and map native `XX` writers below "advanced".
3. Calibrate the requested length for each model.
4. Reject placeholders such as `[Your Name]`.
5. Mask prompt words in TF-IDF.

**Minimum Paragraph length:** stays provisionally 50 words.

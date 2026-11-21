# 23: Re-run the pilot after the data fixes

**What to build:** Re-run the pilot gate (08) on the fixed data and record the result.
- Use a new output directory and the same shared ledger. Spend so far is US$0.198 of the US$20 cap.
- Use the new 500-candidate default, and re-run `scripts/topic_leakage.py` on the output (22).
- Re-measure rule iv. The pilot's 2.06 L2/native ratio (limit 2.0) rests on only 16 and 11 writers.
- Re-derive the minimum Paragraph length. The pilot's provisional floor is 50 words, because no length bin came near the 1% cap.

**Blocked by:** 19, 20, 21, 22, 24

**Status:** ready-for-human (spends API money, about US$0.30–1.10)

- [ ] Gate report saved, rules i–iv summarised with measured values
- [ ] At least 30 misclassified Paragraphs reviewed, with notes
- [ ] Decision recorded: pass, which unblocks 09 onward, or fail with a fix list
- [ ] Minimum Paragraph length proposed with its evidence

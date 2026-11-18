# 08: Run the pilot and record the gate result

**What to build:** A real pilot of about 300 Matched triplets.
- Built from the real corpora with the real Generator, all normalization, rejection and split rules applied.
- Then the confound baselines and TF-IDF are trained, and the pre-registered gate report is produced.
- Read the top features and a sample of misclassified Paragraphs by hand.
- Record the result: pass, or fail with a concrete list of data fixes.
- From pilot data, propose the minimum Paragraph length: the shortest length at which the False-accusation cap looks achievable.

This ticket spends real API money and needs human judgement on the outcome. Failure means fixing the data, not tuning the model.

**Blocked by:** 02, 03, 05, 06, 07

**Status:** ready-for-human

- [ ] The pilot dataset (about 300 complete triplets) is built and frozen, with manifest, audit and split
- [ ] The real API spend is recorded and is within the US$20 cap
- [ ] The gate report (rules i–iv, with measured values) is saved and summarized in this ticket's comments
- [ ] Top TF-IDF features and at least 30 misclassified Paragraphs are reviewed, with notes
- [ ] The decision is recorded: pass, which unblocks the full run, or fail, with a fix list
- [ ] A proposed minimum Paragraph length is recorded, with the evidence for it

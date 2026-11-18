# 15: ICNALE release evaluation

**What to build:** One command that takes the trained main model and the frozen dataset and produces the release report, then run it on the full-run model.

The report covers:
- ICNALE False-accusation rates: overall, per country and for native controls, counted by writer, with 95% upper bounds, against the release criterion (upper bound at most 1% over at least 300 independent writers);
- macro-F1 and the margin over the best confound baseline, per split and held-out slice (unseen discipline, corpus, model);
- Inconclusive rates;
- Document-level and smoothing results where available.

It is written for someone assessing the project: the v1 lesson, the data design, the gate result and the fairness numbers (spec: Evaluator, Release criterion; user stories 75–82, 85–86).

**Blocked by:** 09, 10, 14

**Status:** ready-for-agent

- [ ] One command produces the full release report from a saved model and frozen dataset, with no manual steps
- [ ] Through `evaluate` on fixtures: the report includes every required section and states clearly whether the release criterion passed
- [ ] ICNALE is used only for evaluation; the report confirms no ICNALE Paragraph appears in training or validation
- [ ] The report has been generated for the full-run model and saved; its headline numbers are summarized in this ticket's comments
- [ ] The report contains no redistributed corpus text beyond short illustrative excerpts

# 07: Confound baselines, False-accusation statistics and the gate report

**What to build:** The evaluation that tells real authorship signal apart from shortcuts.

Confound baselines, each producing a Scorer:
- length only;
- register and readability features (for example sentence-length statistics, type-token ratio, function-word ratios, readability indices);
- topic only.

`evaluate` reports:
- False-accusation rates per group (corpus, ICNALE country, native control, length bin), counted by writer, with 95% Clopper–Pearson upper bounds;
- the margin of any Scorer over the best confound baseline;
- the four pre-registered pilot gate rules as pass/fail with measured values:
  - (i) every confound baseline at most 0.45 macro-F1;
  - (ii) TF-IDF beats the best confound by at least 0.15;
  - (iii) no anonymization, markup or formatting token among the top TF-IDF features;
  - (iv) no more than a 2× False-accusation gap between native and L2 held-out humans.

One command builds a dataset, trains the baselines and TF-IDF, and prints the gate report (spec: Evaluator, The pilot gate).

**Blocked by:** 01, 04

**Status:** ready-for-agent

- [ ] Through `evaluate` with a stub Scorer of known outputs: False-accusation rates and Clopper–Pearson upper bounds match hand-computed reference values (for example, 0 errors in 299 writers gives an upper bound just under 1%)
- [ ] Independence is counted by writer: several Paragraphs from one writer don't count as several independent trials
- [ ] Each gate rule flips between pass and fail exactly at its threshold in fixture tests
- [ ] Rule (iii) flags a fixture model whose top features include an anonymization or markup token
- [ ] All three confound baselines train on the fixture dataset and produce Scorers that `evaluate` accepts
- [ ] The one-command gate report runs end to end on fixtures

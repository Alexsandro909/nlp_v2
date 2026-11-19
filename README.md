# Paragraph Provenance

## Development gates

Run from the repository root.

```sh
uv sync
uv run python -m unittest discover -s tests -v
```

The tests use synthetic fixtures and injected doubles. Running them needs no
network access or corpus downloads once the environment is synced.

## Walking skeleton interfaces

- `pelic.read_pelic(compiled_csv, question_csv=None)` yields Known-human
  Documents. Pass one Document iterable per corpus to
  `dataset.build_dataset(corpora, generator, config)`.
- `generation.Generator.generate(requests)` returns a mapping from request IDs
  to dated `GeneratedText` or `GenerationFailure` outcomes.
- `scoring.Scorer.score(paragraphs)` takes normalized Paragraph texts and returns
  one ordered `ParagraphScore` per text, with P(AI) and P(Claude | AI).
- `assessment.assess(document, scorer, settings)` returns a DocumentAssessment.
  `evaluation.evaluate(scorer, frozen_dataset, eval_sets, settings)` returns
  macro-F1 by requested split. `tfidf.train_tfidf(dataset)` returns a Scorer.

Keep frozen datasets under the ignored `artifacts/` directory. A dataset's
output directory contains one UTF-8 `dataset.json`, loaded by
`dataset.FrozenDataset.load(output_dir)`. It contains the Paragraph table
(including each row's triplet ID), the generation manifest, the rejection
audit, and the split manifest keyed by Paragraph ID. A build with matching
inputs reloads this file. Changed corpus content or build settings require a
new output directory.

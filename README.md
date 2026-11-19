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
- Corpus readers accept a local `root` keyword. When a CSV row supplies an
  ISO writing date (`collection_date`, `written_date`, `created_date`, or
  `date`), the reader records it and rejects any date on or after
  2022-11-01. Rows without a date use the PELIC semester or the documented
  collection period of the ELLIPSE, PERSUADE or ICNALE release. ICNALE
  essay files have no per-essay date field.
- PERSUADE validates the dates on every discourse row and uses the latest
  explicit date across an essay's rows. ICNALE requires a working
  `ICNALE_ZIP_PASSWORD` to load its evaluation cohort.
- `DocumentMetadata.content_hash` is the SHA-256 hex digest of the essay
  text encoded as UTF-8 after Unicode NFC normalization and whitespace
  collapsing. It preserves case and punctuation. Readers retain each
  corpus record so grouped splits can use this hash across corpora.
- `generation.Generator.estimate_cost(requests)` returns the estimated batch
  cost in USD before generation. `generate(requests)` returns one dated
  `GeneratedText` or `GenerationFailure` per request ID. Both outcome types
  expose the actual cost as `cost_usd` when known, or `None` when unavailable.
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

The Writing-context ID and Matched triplet ID are both
`<corpus>:<essay_id>:<position>`, where `position` is the zero-based block
position in the Document. A generation request appends the AI Source, as in
`PELIC:1:0:Claude` for the Claude counterpart of triplet `PELIC:1:0`.
Paragraph IDs append the Source in the same way, including `:Human` for the
original Paragraph.

A `GenerationFailure` means the Generator could not produce text. The build
raises an error listing the failed request IDs and leaves the output directory
available for retry. A rejection refers to text that was generated and then
refused during dataset building.

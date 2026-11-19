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

## Batch generation

Pass `BatchGenerator(GenerationConfig(seed=42))` to `build_dataset` to use the
Anthropic and OpenAI Batch APIs. Set `ANTHROPIC_API_KEY` and `OPENAI_API_KEY` in
the process environment. For standalone generation, call `generator.assign(request)`
before `estimate_cost` or `generate`. Use `assign(request, held_out=True)` for
evaluation-only model assignments.

Model, Prompt style, L2 persona and temperature assignments are reproducible
per request ID and seed. The L2 persona samples a representative first
language from one of the ten [ICNALE writing settings](https://language.sakura.ne.jp/icnale/).
The generation manifest records each model and Prompt style. The per-model
capability in `generation_config.py` controls whether the SDK sends the sampled
temperature. Claude 5.5 uses `"provider-default"` in the manifest. The Claude
models use low effort with thinking disabled on Haiku, between tools on Sonnet,
and adaptive on Opus. The GPT models use reasoning effort `none`.

Batch support and pricing were checked on 2026-11-19. Prices below are USD per
million uncached, short-context input and output tokens. The pools can be
changed in `GenerationConfig` before the pilot.

| Role | API model | Input | Output | Selection |
| --- | --- | ---: | ---: | --- |
| Claude training | [claude-haiku-5-5](https://platform.claude.com/docs/en/models/haiku-5-5/overview) | 0.05 | 0.25 | Required Claude pool |
| Claude training | [claude-sonnet-5-5](https://platform.claude.com/docs/en/models/sonnet-5-5/overview) | 1.00 | 5.00 | Required Claude pool |
| ChatGPT training | [gpt-5.6-luna](https://developers.openai.com/api/docs/models/gpt-5.6-luna) | 0.10 | 0.60 | Free and Go default |
| ChatGPT training | [gpt-6-luna](https://developers.openai.com/api/docs/models/gpt-6-luna) | 0.05 | 0.25 | Lowest-cost adjacent GPT model with Batch support |
| Claude held-out | [claude-opus-5-5](https://platform.claude.com/docs/en/models/opus-5-5/overview) | 2.00 | 10.00 | Required held-out Claude |
| ChatGPT held-out | [gpt-6-sol](https://developers.openai.com/api/docs/models/gpt-6-sol) | 1.00 | 5.00 | Paid ChatGPT Instant model |

OpenAI documents unlimited everyday text chats on Free and Go, with no named
fallback model for those chats. The adjacent-model choice therefore follows
the [OpenAI pricing table](https://developers.openai.com/api/docs/pricing) and
the [ChatGPT model and limits guide](https://help.openai.com/en/articles/20001354-gpt-6-and-other-models-in-chatgpt).

Set `GENERATION_LEDGER_PATH` to the same absolute SQLite path in every
independent clone that shares the US$20 cap. The default is
`artifacts/generation.sqlite3` at the checkout root. Linked Git worktrees
default to the main checkout's ledger. Set the pilot to the main checkout's
ledger to carry over verification spend. The ledger's `generation_manifest`
view exposes each attempt with its effective provider payload, date from the
provider batch, raw output when available, and charge or reservation. It
contains Writing contexts and belongs in private artifacts.

Before submitting, the Generator prints and reserves a conservative estimate
for all new requests against the combined cap. It replaces each reservation
with the usage charge when available. It reuses completed outcomes and resumes
polling submitted jobs. If creation had an ambiguous result, the reservation
stays in place and the run requires reconciliation with the provider before
resubmission. After confirming the matching remote job, call
`generator.resume_submission(local_job_id, provider_batch_id)` and rerun
with the same requests. A provider failure known to have cost zero can be
retried. A charged failure is recorded and reused. Keep the request settings
stable when resuming a request ID.

With the API keys and shared ledger configured, run the synthetic live check
with `uv run python -m scripts.verify_batch_generation`. It runs provider
jobs sequentially and includes a one-request Claude temperature rejection
probe.

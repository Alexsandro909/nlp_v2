# Paragraph Provenance

## Development gates

Run from the repository root.

```sh
uv sync
uv run python -m unittest discover -s tests -v
```

The tests use synthetic fixtures and injected doubles. Running them needs no
network access or corpus downloads once the environment is synced.

The normalizer removes corpus placeholders including `Generic_*`, `ANON_*`,
`STUDENT_*`, uppercase `*_NAME` (such as `PROPER_NAME`, `LOCATION_NAME`, and
`TEACHER_NAME`), `@PERSON`/`@CAPS1`-style markers, the exact angle-bracket markers
`<quote>`, `</quote>`, `<R>`, `<?>`, `<*>`, and `<blank>`, plus bracketed
anonymization markers. These patterns include markers observed in a read-only
scan of the local raw corpora.
Increment `PREPROCESSING_VERSION` when changing segmentation or normalization;
it is included in the frozen dataset fingerprint.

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
- `DocumentMetadata.content_hash` is the SHA-256 hex digest of the assessed
  prose after shared normalization, joined with spaces and encoded as UTF-8.
  Essays without normalized prose have an empty hash. The splitter
  recomputes the hash from the essay text and preserves raw copy links
  when line breaks classify their blocks differently. Prompt groups use the
  same normalizer on prompt stems before case-folding.
- `generation.Generator.estimate_cost(requests)` returns the estimated batch
  cost in USD before generation. `generate(requests)` returns one dated
  `GeneratedText` or `GenerationFailure` per request ID. Both outcome types
  expose the actual cost as `cost_usd` when known, or `None` when unavailable.
- `scoring.Scorer.score(paragraphs)` takes normalized Paragraph texts and returns
  one ordered `ParagraphScore` per text, with P(AI) and P(Claude | AI).
- `assessment.assess(document, scorer, settings)` returns a DocumentAssessment.
  `evaluation.evaluate(scorer, frozen_dataset, eval_sets, settings)` returns
  macro-F1 by requested split or named test slice. `tfidf.train_tfidf(dataset)`
  returns a Scorer.

Keep frozen datasets under the ignored `artifacts/` directory. A dataset's
output directory contains one UTF-8 `dataset.json`, loaded by
`dataset.FrozenDataset.load(output_dir)`. It contains the Paragraph table
(including each row's triplet ID), the generation manifest, the rejection
audit, and the split manifest keyed by Paragraph ID. A build with matching
inputs reloads this file. Changed corpus content or build settings require a
new output directory.

The builder assigns whole prompts per corpus with a seeded 70/15/15 target
by essay count. For PELIC, it collapses prompt aliases and fills the targets
in order of each group's predominant semester, using the seed to order
groups within a semester. It selects the highest version for each revised
writer and canonical prompt pair before pruning bridges, breaking ties by
essay ID. It excludes essays that would otherwise link splits through
writers, shared prompt text, or content hashes. It keeps one copy of a cross-corpus
content hash, preferring evaluation-only or explicitly held-out records first
and then ELLIPSE for its dedicated L2 cohort. PERSUADE records with unknown ELL
status are excluded during the build. ICNALE remains evaluation-only.

The freeze records excluded essay IDs and reasons in `split_exclusions`,
counts by corpus and reason in `split_exclusion_counts`, and retained essay
counts and proportions per corpus in `split_counts` and `split_proportions`.
These counts and proportions are measured before segmentation and generation
rejection.

Select `eval-only`, `unseen-corpus`, `unseen-discipline`, or `unseen-model` in
`eval_sets`. These slices contain assessed Paragraphs from `test`.
Evaluation-only input produces the `eval-only` slice. Set
`DatasetConfig.held_out_corpus` or `held_out_discipline` to reserve a whole
corpus or labelled discipline. An essay can belong to both slices. The
built-in readers supply no discipline labels, so `unseen-discipline`
requires labelled input, such as BAWE.

Set `held_out_model_triplets` to a positive number to sample up to that many
ordinary test triplets before generation rejection. The slice includes the
Human reference Paragraph and both held-out model counterparts for each
complete triplet. The builder omits unrequested holdouts and fails if a
requested holdout has no assessed Paragraphs.

The Writing-context ID and Matched triplet ID are both
`<corpus>:<essay_id>:<position>`, where `position` is the zero-based block
position in the Document. Paragraph IDs append the Source, as in
`PELIC:1:0:Claude` or `PELIC:1:0:Human`. Generation request IDs append a
16-character hash to the AI Paragraph ID. The hash covers the model, Prompt
style, temperature, normalized Writing context, target length, and effective
Batch provider payload. A matching request can resume or reuse its stored
outcome across output directories. Changed requests incur new spend under
the same cap. The Batch ledger also matches older unhashed entries when
their settings and provider payload agree.

A `GenerationFailure` means the Generator could not produce text. If it is
retryable (the default), the build raises an error listing the failed request
IDs and leaves the output directory available for retry. A failure with
`retryable=False` is final, for example a charged response that hit the token
limit or came back empty: its triplet is excluded as incomplete and the
manifest records it with reason `generation_failed`. A rejection refers to
text that was generated and then refused during dataset building.

Incomplete triplets are excluded as a whole, preserving strictly matched classes.
The frozen dataset records rejection patterns, length tolerance, n-gram settings,
per-rule rejection counts and the number of incomplete triplets.

By default, generated length must be within +/-30% of the target, and trigram
overlap above 0.8 is rejected.

With `candidates_per_request` above 1 (pilot flag `--candidates-per-request`),
each counterpart is requested that many times with the same model, Prompt style,
temperature and prompt. Of the candidates that pass the rejection rules, the one
closest to the Human Paragraph in the register/readability features is kept.
Each feature is scaled by its spread across the build's Human Paragraphs. The
manifest records every candidate with `candidate` and, if it passed,
`register_distance`. Passing candidates that were not kept have reason
`not_selected` and are not counted as rejections. A triplet is incomplete only
if no candidate passes.

## Batch generation

Pass `BatchGenerator(GenerationConfig(seed=42), ledger_path=shared_path)` to
`build_dataset` to use the Anthropic and OpenAI Batch APIs. The constructor
also accepts an explicit `GENERATION_LEDGER_PATH` environment setting. Set
`ANTHROPIC_API_KEY` and `OPENAI_API_KEY` in the process environment.

A Generator may implement `assign(request, held_out=...)` to choose effective
generation settings before the builder hashes the request.
`prepare_requests(requests)` receives the finalized requests, which it can
register or reorder for generation. It returns the same requests with their
IDs and settings intact. A Generator may implement `fingerprint()` to return a
JSON-serializable settings snapshot. The builder stores this snapshot in
`dataset.json` as `generation_config` and includes it in the freeze hash.
The generation manifest records the actual `cost_usd` for each entry.
Standalone callers can call `generator.assign(request)` before `estimate_cost`
or `generate`. Use `assign(request, held_out=True)` for evaluation-only models.

Model, Prompt style, L2 persona and temperature assignments are reproducible
per Writing context, AI Source and seed. The L2 persona samples a representative first
language from one of the ten [ICNALE writing settings](https://language.sakura.ne.jp/icnale/).
The generation manifest records each model and Prompt style. The per-model
capability in `generation_config.py` controls whether the SDK sends the sampled
temperature. Claude 5.5 uses `"provider-default"` in the manifest. The Claude
models use low effort with thinking disabled on Haiku, between tools on Sonnet,
and adaptive on Opus. The GPT models use reasoning effort `none`.

Every prompt also matches the writer's level. Readers map each corpus's own
measure onto one `proficiency` scale (basic, intermediate, advanced): PELIC
`level_id` (2 basic, 3-4 intermediate, 5 advanced), the ELLIPSE `Overall`
rubric score (2.0 or below basic, 4.0 or above advanced), the PERSUADE
holistic score (1-2 basic, 5-6 advanced) and the ICNALE CEFR band (A2 basic,
B1 intermediate, B2 advanced). ICNALE's native ENS writers have no band and get
no level. The prompt describes that level in plain-vocabulary terms, asks for
short common words, asks the model to match the vocabulary and sentence length
of the writer's preceding paragraphs, and forbids deliberate mistakes with one
exception: when the Human Paragraph has sentences over 30 words, the prompt asks
for that many of the longest sentences to be run-ons or comma splices, as the
student wrote them.

The prompt also copies the Human Paragraph's shape: its sentence count and its
shortest and longest sentence, as well as its length. The word range is ±15%
around an aim inside the ±30% rejection rule. The aim is the target minus the
model's `length_offset`, the median overshoot measured in pilot 2, and never
less than half the target. The sentence lengths scale with the aim.

A generated Paragraph that ends with a template sign-off such as
`Sincerely, [Your Name]` has the sign-off trimmed before normalization, because
Human letters keep their sign-off on a separate line. The manifest marks this
with `trimmed_sign_off`. A placeholder anywhere else, such as `Dear [Recipient],`,
is rejected as meta-text.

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

**The human pilot must use
`D:/Coding/Development-Phase/nlp_v2/artifacts/generation.sqlite3`.**
Use the same path from every checkout to carry over verification spend and
enforce one US$20 cap. Normal runs require an existing, initialized ledger.
For a genuinely new ledger, initialize once with
`uv run python -m paragraph_provenance.batch_generation --ledger PATH --init-ledger`.
The same command registers a recognized pre-sentinel ledger and preserves
its history. Use the established pilot ledger if a path is wrong or a file
is missing. The ledger's `generation_manifest` view exposes each attempt with
its payload, date, raw output when available, and charge or reservation. It
contains Writing contexts and belongs in private artifacts.

Before submitting, the Generator prints and reserves a conservative estimate
for all new requests against the combined cap. It replaces each reservation
with the usage charge when available. It reuses completed outcomes and resumes
polling submitted jobs. If creation had an ambiguous result, the reservation
stays in place during recovery. With the same provider workspace and ledger,
use one of the following commands and then rerun the same requests.

```sh
uv run python -m paragraph_provenance.batch_generation --ledger PATH --resume-submission LOCAL_JOB_ID PROVIDER_BATCH_ID
uv run python -m paragraph_provenance.batch_generation --ledger PATH --abandon-submission LOCAL_JOB_ID
```

Resume validates the provider's request count and IDs and can correct an
unread attachment. Claude exposes request IDs once the remote batch ends.
Abandon releases the reservation after the provider lookup rules out a
matching batch. If a possible Claude match is still processing, wait for it
to end. Missing rows from a terminal batch are retryable. The ledger keeps
the old reservation while its charge is unknown and rechecks it on retry.
Known zero-cost failures can be retried. A charged failure with a recorded
outcome is reused. Keep request settings stable when resuming a request ID.

With the API keys and shared ledger configured, run the synthetic live check
with `uv run python -m scripts.verify_batch_generation`. It runs provider
jobs sequentially and includes a one-request Claude temperature rejection
probe.

## Pilot gate

From the repository root, with the corpus credentials and Batch API keys
configured, run:

    uv run python -m paragraph_provenance.pilot_gate --ledger D:/Coding/Development-Phase/nlp_v2/artifacts/generation.sqlite3 --output-dir artifacts/pilot

The command defaults to PELIC, ELLIPSE, PERSUADE and ICNALE under
corpora/raw/. Use --corpora-root PATH for another corpus directory or
repeat --corpus NAME to select readers. It samples whole Documents across
corpora and cohorts with a fixed seed, targeting up to 500 candidate
triplets before rejection, so that about 300 survive split exclusions and
rejection. --target-triplets and --seed control the
sample. Reuse the output directory and ledger when retrying the same inputs.
The sampler counts only blocks with at least one alphanumeric character after
normalization. The builder and assessor mark blocks that fail that minimum as
Not assessed with kind empty-after-normalization.

The command freezes the dataset, trains TF-IDF and the length,
register/readability, and topic baselines, and prints the same JSON it
saves to gate-report.json. Batch progress goes to stderr. models.pkl contains the local trained scorers,
dataset hash and settings. Load pickle files only from trusted sources.
Macro-F1 and the margin over the strongest confound are reported by split
and by available named slice. Repeat --eval-set NAME to require a specific slice. The
gate uses the held-out test set. A completed report exits successfully
regardless of the measured result. Read the JSON passed field for the decision.

The recorded pilot result is a fail on rule (i): after five pilots the
register/readability baseline stopped at 0.515. See
docs/adr/0005-pilot-gate-recorded-as-failed-on-rule-i.md.

With grouped splits, use --eval-set unseen-corpus --held-out-corpus NAME to
reserve a selected corpus, or --eval-set unseen-model to reserve up to 33 test
triplets for the held-out model pair. Use --held-out-model-triplets N to change
that count. Unseen-discipline requires labelled input, which the built-in
readers lack. Required evaluation sets must have candidate Paragraphs before
generation. Rejection can still remove all triplets from a slice.

The macro-F1 ceiling of 0.45, TF-IDF margin floor of 0.15, and writer-rate
ratio ceiling of 2 are inclusive. The feature audit inspects the 20
largest absolute TF-IDF coefficients per Source. Any recognized
anonymization, markup or formatting token in that list fails rule (iii).
The topic baseline uses assignment prompt, discipline and genre metadata
and falls back to its intercept on bare text.

Each writer contributes one trial per reported group. Any Claude or
ChatGPT Verdict on that writer's Human Paragraphs in the group counts as
one False accusation. Writer IDs are corpus-scoped. As described in
ADR-0004, PERSUADE uses one essay per assumed writer. Other records without
a writer ID also fall back to the essay ID. The report gives counts of
assumed writer trials, one-sided 95% Clopper-Pearson writer bounds, and
Paragraph-level counts and rates, with
length bins of 1-49, 50-99 and 100+ words, each length bin within each corpus
(`corpus_length_bin`), and each proficiency level. The native-control cohort includes
PERSUADE non-ELL and ICNALE ENS writers.

Rule (iv) uses the larger writer rate divided by the smaller. Two zero
rates pass as equal, one zero and one positive rate fail, and a missing
cohort fails for lack of evidence. For a both-zero pilot result, interpret
the two writer upper bounds alongside the observed rates.

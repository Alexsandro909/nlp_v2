# Spec: Paragraph Provenance

Status: ready-for-agent

Vocabulary follows `GLOSSARY.md`. Decisions respect ADR-0001 (context-matched generation on pre-2022 student prose), ADR-0002 (two-stage Verdict, AI family per Document) and ADR-0003 (free corpora only, minimal API spend). Background research: `docs/research/data-sources.md`. Visual overview: `docs/plan-overview.html`.

## Problem Statement

Academic integrity reviewers get student submissions and need to know which parts, if any, were written by Claude or ChatGPT rather than by the student. They need that judgement paragraph by paragraph, because real submissions mix the student's own writing with AI-written passages. Any judgement must come with a confidence they can trust. Wrongly calling a student's own writing AI (a False accusation) is the most damaging error, and existing detectors are known to make it far more often for L2 writers, who are the main population here (Asian students writing in English).

A previous attempt (v1) trained on forum Q&A as Human text and assistant answers as AI text. It scored about 96% on validation, but it had learned register (casual forum vs polished assistant), not authorship. Every real person who wrote fresh text for it was flagged as AI. The reviewer has no tool whose confidence means anything on real student prose.

## Solution

A local tool that takes a student Document (pasted text, `.txt` or `.docx`), splits it into blocks, and gives every prose Paragraph a Verdict (Human, Claude, ChatGPT, or Inconclusive) with a calibrated Confidence. Non-prose blocks such as headings, reference entries, bullet items and block quotes are marked Not assessed. The tool decides in two stages: per Paragraph it decides Human vs AI, then pools all AI-flagged Paragraphs in the Document to decide whether the AI family is Claude or ChatGPT. Its operating threshold is tuned so the False-accusation rate on held-out Known-human writers stays at or below 1%, including for Asian L2 writers. Every result carries the disclaimer that it is evidence for review, not proof of authorship.

What makes the confidence trustworthy is the data. Every training example is a Matched triplet: a Human Paragraph from a pre-November-2022 student corpus, plus Claude and ChatGPT Paragraphs generated from the same Writing context at the same length. Every Source goes through the same normalizer. The classifier only counts as working if it clearly beats confound baselines that see only length, register or topic. The data is built as a pilot first, and only scaled up if it passes a gate written before any results are seen.

## User Stories

### Reviewer: submitting and reading results

1. As a reviewer, I want to paste a student's text into the tool, so that I can check it without saving a file.
2. As a reviewer, I want to upload a `.txt` file, so that I can check plain-text submissions directly.
3. As a reviewer, I want to upload a `.docx` file, so that I can check the most common coursework format without copying text out.
4. As a reviewer, I want each block of the Document shown in its original order, so that I can read the results in context.
5. As a reviewer, I want each Paragraph highlighted by its Verdict (Human, Claude, ChatGPT or Inconclusive), so that I can see at a glance which parts need attention.
6. As a reviewer, I want each Verdict to show its Confidence, so that I can weigh strong evidence differently from weak evidence.
7. As a reviewer, I want a Confidence of 0.9 to mean the Verdict is right about 90% of the time, so that I can reason about the numbers honestly.
8. As a reviewer, I want headings, reference-list entries, bullet items and block quotes marked Not assessed, so that I am not shown Verdicts on text the student didn't compose as prose.
9. As a reviewer, I want Not assessed to look different from Inconclusive, so that I don't mistake "not student prose" for "couldn't decide".
10. As a reviewer, I want Paragraphs that are too short to judge marked Inconclusive with the reason "too short", so that I understand why there is no Verdict.
11. As a reviewer, I want Paragraphs whose evidence is weak marked Inconclusive instead of forced into a label, so that the tool never pretends to know more than it does.
12. As a reviewer, I want a Document-level line naming the AI family (Claude or ChatGPT) with its Confidence whenever any Paragraph is flagged as AI, so that I get the more reliable family judgement pooled across Paragraphs.
13. As a reviewer, I want AI-flagged Paragraphs to carry the Document's AI family, so that one Document isn't confusingly labelled with both families from weak per-Paragraph evidence.
14. As a reviewer, I want a Paragraph whose own evidence strongly contradicts the Document's AI family to keep its own family, so that a genuinely mixed Document isn't hidden.
15. As a reviewer, I want a Document with no AI-flagged Paragraphs to show no AI-family line, so that a clean result reads as clean.
16. As a reviewer, I want a fixed disclaimer that results are evidence for review, not proof of authorship, so that I don't use the tool as the sole basis for a decision.
17. As a reviewer, I want the disclaimer to say the tool can't recognize other AI models or AI-edited text, so that I know its blind spots.
18. As a reviewer, I want the tool to run locally, so that student work never leaves my machine.
19. As a reviewer, I want a clear error message when a file can't be read or contains no prose, so that I know what to fix.
20. As a reviewer, I want PDF uploads refused with an explanation, so that I don't get Verdicts built on broken paragraph boundaries.

### Reviewer: fairness and trust

21. As a reviewer, I want the False-accusation rate measured on Asian L2 writers the tool never trained on, so that I can trust it with my actual students.
22. As a reviewer, I want False-accusation rates reported per country group and for native controls, so that I can see whether any group is disadvantaged.
23. As a reviewer, I want the tool's limits documented: what kind of writing it was tested on, which models, and the known Stress-test results, so that I know when not to rely on it.
24. As a reviewer, I want to know what Verdict AI-polished student writing ("fix my grammar") typically gets, so that my institution can decide its own policy on it.

### Developer: collecting Known-human text

25. As the developer, I want readers for PELIC, ELLIPSE, PERSUADE, ICNALE and, when obtained, LOCNESS and BAWE, in their native formats, so that I can load each corpus without hand-converting it.
26. As the developer, I want every Human Paragraph tagged with its corpus, writer, prompt, essay, position in the essay, and L1 or country where known, so that splits and per-group evaluation are possible.
27. As the developer, I want each corpus tagged with its role (training, native control, evaluation only), so that ICNALE can never leak into training.
28. As the developer, I want only text collected before November 2022 accepted as Known-human text, so that the Human label can be trusted.
29. As the developer, I want corpus files kept untouched and all derived data written separately, so that the raw sources stay exactly as obtained.

### Developer: segmenting and normalizing

30. As the developer, I want one segmenter that splits Documents into blocks on line breaks, so that corpus essays and reviewer Documents are cut up the same way.
31. As the developer, I want headings, reference entries, bullet items and block quotes detected and marked Not assessed, so that the classifier never trains on or judges non-prose.
32. As the developer, I want anonymization tokens (such as `Generic_Name`, `ANON_NAME_n`, `@PERSON` and ICLE-style markers) removed or neutralized, so that they can't leak the Human label.
33. As the developer, I want markdown, headings and list syntax removed from generated text, so that formatting can't leak the AI label.
34. As the developer, I want quotes, dashes and whitespace normalized identically for every Source, so that typography can't separate corpus text from API text.
35. As the developer, I want the same normalizer applied at assessment time, so that reviewer Documents look like the training data to the model.

### Developer: generating Matched triplets

36. As the developer, I want each Human Paragraph's Writing context (assignment prompt plus preceding Paragraphs) and target length assembled automatically, so that generation needs no manual steps.
37. As the developer, I want generation to run as a script that submits batch jobs to the Anthropic and OpenAI APIs, so that I never enter prompts one by one.
38. As the developer, I want each generated Paragraph randomly assigned a model, a Prompt style and a temperature, so that the classifier learns each AI Source, not one prompt's style.
39. As the developer, I want five Prompt styles (plain, undergrad persona, humanize, expand-notes, L2 persona), so that the data covers how students actually prompt.
40. As the developer, I want the L2-persona style to sample its first language from the ICNALE country list, so that AI text imitating my target population is in training and "imperfect English" can't become a Human shortcut.
41. As the developer, I want the Claude Source to mix Claude Haiku 5.5 and Claude Sonnet 5.5, and the ChatGPT Source to mix the consumer-default GPT model and its mini variant, so that training resembles what students really get.
42. As the developer, I want a small held-out set (about 100 Paragraphs) from Claude Opus 5.5 and one other GPT version that never trains, so that I can test whether the model learned the family or just specific models.
43. As the developer, I want a hard spend cap of US$20 across all generation, enforced by the script before submitting, so that the project can't overspend.
44. As the developer, I want a cost estimate shown before any batch is submitted, so that I can stop a run that would be too expensive.
45. As the developer, I want every generated Paragraph logged in a generation manifest (model, Prompt style, temperature, date, Writing-context ID, accept/reject reason), so that the dataset is reproducible and auditable.
46. As the developer, I want generation to resume without paying twice for items already generated, so that a crash or interruption doesn't waste budget.

### Developer: auditing and rejecting

47. As the developer, I want outputs containing meta-text (such as "Here's the next paragraph:") rejected, so that assistant chatter can't become a shortcut.
48. As the developer, I want outputs more than ±30% off the target length rejected, so that length stays matched within each triplet.
49. As the developer, I want outputs with high n-gram overlap with the real next paragraph rejected, so that memorized corpus text isn't labelled as AI.
50. As the developer, I want an audit listing every rejection with its reason and counts per rule, so that I can see whether a rule is too strict or too loose.
51. As the developer, I want an incomplete triplet (a missing or rejected counterpart) handled consistently, either dropped as a set or recorded as partial, so that class balance and matching stay known.

### Developer: splitting

52. As the developer, I want every Paragraph of an essay, and all its triplet counterparts, kept in the same split, so that near-identical context never crosses from training to test.
53. As the developer, I want splits grouped by writer and by prompt, so that the classifier can't succeed by memorizing writers or topics.
54. As the developer, I want held-out test slices for an unseen discipline, an unseen corpus and an unseen generation model, so that I can measure how far the classifier generalizes.
55. As the developer, I want the split frozen in a manifest and reused on reruns, so that results stay comparable and test data is never accidentally reshuffled into training.

### Developer: the pilot and its gate

56. As the developer, I want to build a pilot of about 300 Matched triplets before the full dataset, so that I find data problems while they're cheap.
57. As the developer, I want the pilot gate written down before results are seen, so that I can't move the goalposts.
58. As the developer, I want the gate to fail if any confound baseline (length, register/readability, topic) exceeds 0.45 macro-F1 on 3 classes, so that I know the data still has shortcuts.
59. As the developer, I want the gate to fail if TF-IDF doesn't beat the best confound baseline by at least 0.15 macro-F1, so that I know there's real authorship signal.
60. As the developer, I want the gate to fail if any anonymization, markup or formatting token is among the top TF-IDF features, so that artifacts are caught before scaling.
61. As the developer, I want the gate to fail if the False-accusation rate differs by more than 2× between native and L2 held-out humans, so that bias is caught before scaling.
62. As the developer, I want the gate's result reported as pass/fail per rule with the measured numbers, so that I know exactly what to fix.
63. As the developer, I want to scale to the full dataset (on the order of 3,000 triplets) with the same frozen rules only after the gate passes, so that budget isn't spent on flawed data.

### Developer: training

64. As the developer, I want confound baselines trained on the same splits as the real models, so that the margin comparison is fair.
65. As the developer, I want a TF-IDF + logistic regression model with readable top features, so that I can compare with v1 and inspect what it learned.
66. As the developer, I want a fine-tuned DeBERTa-v3-base main model that fits on a 12 GB laptop GPU, so that I can train it locally.
67. As the developer, I want the main model to see only a Paragraph's own text, so that AI evidence from neighbouring Paragraphs can't contaminate a Human Paragraph's score.
68. As the developer, I want a perplexity-based detector run only as an ablation, so that I can show how it treats L2 writers without depending on it.
69. As the developer, I want trained models saved with their training-data hash and settings, so that any result can be traced to the exact model and data.

### Developer: calibration and decision

70. As the developer, I want Stage 1 (Human vs AI) probabilities calibrated by temperature scaling on the validation split, so that Confidence values mean what they say.
71. As the developer, I want the Inconclusive threshold tuned on held-out Known-human writers to meet the 1% False-accusation cap, so that the cap is built into how the tool operates.
72. As the developer, I want the minimum Paragraph length chosen from pilot data, as the shortest length at which the cap is achievable, so that the abstention rule rests on evidence.
73. As the developer, I want Stage 1 scores smoothed across each Document using neighbours' scores (never their text), trained on Spliced documents, so that the tool uses the fact that AI Paragraphs cluster.
74. As the developer, I want Stage 2 to average Claude-vs-ChatGPT log-odds over the AI-flagged Paragraphs, so that the family decision uses all available evidence.

### Developer: evaluation

75. As the developer, I want an ICNALE False-accusation report covering at least 300 independent writers, with 95% upper bounds, so that the 1% claim is statistically supported.
76. As the developer, I want independence counted by writer, not by Paragraph, so that correlated Paragraphs don't inflate my confidence.
77. As the developer, I want macro-F1 reported next to the margin over the best confound baseline on every split and held-out slice, so that I report real signal, not raw accuracy.
78. As the developer, I want Spliced documents built from held-out essays, with k Paragraphs replaced by one AI Source's counterparts (k from 0 to all), so that Document-level behaviour is measured on realistic mixes.
79. As the developer, I want a Stress-test set of AI-polished human Paragraphs generated within the budget, so that I can report how polished L2 writing is classified.
80. As the developer, I want results on the held-out models reported separately, so that generalization to unseen models is visible.
81. As the developer, I want per-group False-accusation rates (country, native control, corpus, Paragraph length bin), so that weak spots are visible.
82. As the developer, I want evaluation to run from a trained model and a frozen dataset with one command, so that results are reproducible.

### Volunteers and smoke test

83. As a volunteer, I want to contribute documents I already have instead of writing new text, so that helping costs me little effort.
84. As the developer, I want the five volunteers' documents run through the tool and reviewed by hand as a smoke test, never used for training or tuning, so that a v1-style total failure is caught.

### Assignment reader

85. As someone assessing this project, I want a report that shows the v1 lesson, the data design, the gate result and the fairness numbers, so that I can judge whether the claims are supported.
86. As someone assessing this project, I want all generation, training and evaluation reproducible from scripts and manifests (without redistributing licensed text), so that the work can be checked.

## Implementation Decisions

### Language and tooling

- Python, managed with `uv`. PyTorch and Hugging Face for DeBERTa-v3-base. scikit-learn for baselines, TF-IDF and calibration. The official Anthropic and OpenAI Python SDKs for generation, using their Batch APIs. Gradio for the reviewer app.
- Generated data, models and reports live in an ignored artifacts area. Raw corpora are never modified. Neither the generated dataset nor the corpora are redistributed (ADR-0003). Only scripts and manifests are shareable.

### Modules

**Corpus readers**
- One reader per corpus: PELIC, ELLIPSE, PERSUADE 2.0, ICNALE. PERSUADE's non-ELL essays are the main native control (ADR-0004). LOCNESS and BAWE (L1 portion) get readers only if access is obtained.
- Each yields Known-human Documents with metadata: corpus, writer ID, prompt (when available), essay ID, discipline or genre (when available), L1 or country (when available), date or collection period, and corpus role (`train`, `native-control`, `eval-only`).
- A reader fails loudly on text that can't be dated before November 2022.

**Segmenter**
- Splits any Document (corpus essay or reviewer input) into ordered blocks.
- Classifies each block as a prose Paragraph or Not assessed (heading, reference entry, bullet item, block quote). Used identically in dataset building and assessment.

**Normalizer**
- One function applied to every Paragraph from every Source, both at dataset build and at assessment.
- Removes or neutralizes anonymization tokens, strips markdown and list syntax, and normalizes quotes, dashes, Unicode forms and whitespace.

**Writing-context builder**
- For each Human Paragraph, assembles the Writing context (assignment prompt plus preceding Paragraphs in that essay) and the target length (word count of the Human Paragraph).

**Generator (injected interface)**
- Contract: take a batch of generation requests (Writing context, target length, AI Source, model, Prompt style, temperature, request ID); return one raw output text, or a failure, per request ID.
- The real implementation submits Anthropic and OpenAI batch jobs. It estimates cost before submitting and refuses any batch that would push cumulative spend past the US$20 hard cap. Completed request IDs are recorded so a rerun never pays twice.
- Prompt styles: plain, undergrad persona, humanize, expand-notes, L2 persona (L1 sampled from the ICNALE country list).
- Model pools:
  - Claude: Claude Haiku 5.5 and Claude Sonnet 5.5.
  - ChatGPT: the current consumer-default GPT model and its mini variant, with exact model IDs and prices confirmed against OpenAI's live documentation before the full run.
  - Held-out: Claude Opus 5.5 plus one other GPT version, about 100 Paragraphs, evaluation only.
- Thinking or reasoning effort is set to the minimum each API allows for this short-output task, to control cost.

**Rejection rules**
- An output is rejected if it contains meta-text, falls outside ±30% of the target length, or has n-gram overlap with the true next Human Paragraph above a threshold.
- A Matched triplet is complete only if both counterparts are accepted. Incomplete triplets are recorded in the audit, and the Human Paragraph is either excluded or kept with an explicit flag; the rule is fixed before the pilot.

**Dataset builder (seam 1)**
- `build_dataset(corpora, generator, config) → frozen dataset`.
- The frozen dataset contains:
  - the Paragraph table (text, Source, Not-assessed flag, all metadata);
  - Matched triplet IDs;
  - the generation manifest (model, Prompt style, temperature, date, Writing-context ID, accept/reject reason per output);
  - the rejection audit;
  - the split manifest.
- Splits are grouped so that an essay, its triplet counterparts, its writer and its prompt never cross splits. The test set also includes held-out discipline, corpus and model slices. Eval-only corpora (ICNALE) are never placed in training.
- Rerunning with the same inputs reuses the frozen split. Changed inputs require a new output location.
- Supports a pilot size (about 300 triplets) and a full size (on the order of 3,000).

**Trainers**
- Confound baselines:
  - length only;
  - register/readability features (for example sentence-length statistics, type-token ratio, function-word ratios, readability indices);
  - topic only (prompt or discipline signal).
- TF-IDF + logistic regression, with C chosen on the validation split.
- DeBERTa-v3-base fine-tuned on Paragraph text only.
- A perplexity-based detector as an ablation.
- Every trainer produces a Scorer. Models are saved with the dataset hash and settings.

**Scorer (injected interface)**
- Contract: given normalized Paragraph texts, return for each one the probability of AI, P(AI), and the probability of Claude given AI, P(Claude | AI).
- Both the trained models and test stubs implement it.

**Calibration and decision**
- Stage 1: temperature scaling of P(AI), fitted on the validation split.
- Inconclusive threshold: tuned on held-out Known-human writers so the False-accusation rate stays at or below 1%.
- Minimum Paragraph length: chosen from pilot data.
- Smoothing: adjusts each Paragraph's calibrated score using neighbouring Paragraphs' scores only, never their text. Fitted on Spliced documents.
- Stage 2: averages Claude-vs-ChatGPT log-odds over the AI-flagged Paragraphs to pick the Document's AI family. A Paragraph keeps its own family only when its own evidence passes a strong-disagreement threshold.
- All fitted values (temperature, thresholds, minimum length, smoothing parameters) are stored with the model.

**Assessor (seam 2)**
- `assess(document, scorer, decision settings) → DocumentAssessment`.
- Input: raw text or `.docx`. PDF is refused with a clear message.
- Output, an ordered list of blocks, each with one of:
  - Not assessed (with block kind);
  - Inconclusive (with reason: `too-short` or `low-confidence`);
  - a Verdict (Human, Claude, ChatGPT) with its Confidence.
- Plus a Document-level AI family and Confidence, present only when at least one Paragraph is AI-flagged.
- Plus the fixed disclaimer text.

**Evaluator (seam 3)**
- `evaluate(scorer, frozen dataset, eval sets, decision settings) → report`.
- Gate report: pass/fail per pilot rule (i)–(iv), with the measured values.
- False-accusation rates with 95% Clopper–Pearson upper bounds, counted by writer, broken down by ICNALE country, native control, corpus and length bin.
- Macro-F1 and the margin over the best confound baseline, per split and held-out slice.
- Spliced-document results by k.
- Stress-test results for AI-polished Human Paragraphs and held-out models.
- Abstention (Inconclusive) rates.

**Spliced-document builder**
- From held-out essays with complete triplets, builds Documents in which k Paragraphs (k from 0 to all) are replaced by their counterparts from one AI Source, with ground truth per block.

**Reviewer app**
- A thin Gradio interface over `assess`:
  - accepts pasted text, `.txt` or `.docx`;
  - shows blocks in order, highlighted by Verdict, with Confidence;
  - shows the Document AI-family line and the disclaimer.
- Runs locally only.

### The pilot gate (pre-registered)

The pilot passes only if all four hold on the pilot's held-out data:

- (i) every confound baseline scores ≤ 0.45 macro-F1 on 3 classes;
- (ii) TF-IDF beats the best confound baseline by ≥ 0.15 macro-F1;
- (iii) no anonymization, markup or formatting token is among the top TF-IDF features;
- (iv) native and L2 held-out humans show no more than a 2× gap in False-accusation rate.

Failure means fixing the data, not tuning the model.

### Release criterion

On ICNALE (evaluation only, at least 300 independent writers), the 95% upper bound on the False-accusation rate is at or below 1% at the chosen operating threshold. It is reported per country and for the native controls.

## Testing Decisions

- **What a good test is:** it calls a seam's public entry point with small fixtures and checks only what comes out (frozen dataset contents, a DocumentAssessment, report values). It never asserts on internal helpers, intermediate files or private functions, so internals can be refactored freely. Tests are deterministic and make no network calls.
- **Seam 1, dataset build:** tested through `build_dataset` with:
  - small fixture files in each corpus's native format, including anonymization tokens, headings, reference lists, bullet items and block quotes;
  - a scripted fake Generator that returns good outputs alongside deliberately bad ones (meta-text, wrong length, a copy of the true next paragraph, markdown, curly quotes and em-dashes).

  The tests check that:
  - Not-assessed blocks are excluded from the trainable Paragraphs;
  - anonymization tokens and formatting are normalized identically across Sources;
  - each rejection rule fires with the right reason in the audit;
  - triplets are complete or flagged as decided;
  - an essay, its counterparts, its writer and its prompt never cross splits;
  - ICNALE never appears in training;
  - held-out slices exist;
  - the manifest records every generated item;
  - reruns reuse the frozen split;
  - the spend-cap guard refuses a batch that would exceed the cap (using the fake's cost reporting).
- **Seam 2, assessment:** tested through `assess` with a stub Scorer that returns fixed P(AI) and P(Claude | AI) per Paragraph. The tests check that:
  - `.txt` and `.docx` inputs give the same blocks;
  - PDF is refused;
  - headings and other non-prose come out as Not assessed;
  - short Paragraphs come out Inconclusive with `too-short`, and low-confidence ones with `low-confidence`;
  - thresholds are applied correctly;
  - smoothing moves a borderline Paragraph surrounded by confident AI neighbours, and a lone confident Paragraph keeps its Verdict;
  - Stage 2 assigns one family across AI-flagged Paragraphs and respects the strong-disagreement exception;
  - a Document with no AI Paragraphs has no AI-family line;
  - the disclaimer is always present.
- **Seam 3, evaluation:** tested through `evaluate` with a stub Scorer whose outputs are known for a fixture dataset. The tests check that:
  - macro-F1, the confound margin and False-accusation rates match hand-computed values;
  - Clopper–Pearson upper bounds match known reference values (for example, 0 errors in 299 writers gives an upper bound just under 1%);
  - independence is counted by writer;
  - each gate rule flips between pass and fail at its threshold;
  - per-group breakdowns and Spliced-document results by k are reported.
- **Training:** one smoke test per trainer. On a tiny fixture dataset it finishes and produces a Scorer that `assess` and `evaluate` accept. Model quality is measured by the evaluator on real data, never asserted in unit tests.
- **Reviewer app:** not tested separately; it is a thin shell over `assess`.
- **Prior art:** v1's test suite (in the sibling `nlp` project) uses `unittest` with temp-directory fixtures. It calls public pipeline functions (dataset preparation, split freezing) and asserts on their outputs and frozen manifests, including that rerunning reuses the frozen split. Follow the same style.

## Out of Scope

- Training on, or giving dedicated labels to, AI-edited human text, human-edited AI text, or Documents mixing Claude and ChatGPT. These appear only as Stress tests or are treated as rare.
- Recognizing AI models other than Claude and ChatGPT (Gemini, Llama, etc.). The output states this limitation.
- Paid corpora (ICLE, TOEFL11 via LDC, MICUSP restrictions beyond free access) and any paid data collection.
- Using ICNALE or the volunteers' documents for training or tuning.
- PDF input.
- Languages other than English.
- Hosting the tool online, user accounts, or storing reviewer submissions.
- Redistributing corpora or the generated dataset.
- A statistically powered Fresh-writer set; five volunteers give a smoke test only.
- Claims of certifying authorship. The tool provides evidence for review only.
- Typography-based signals such as em-dashes, deliberately given up by symmetric normalization. They may be reported as a side analysis, not used.

## Further Notes

- **Why the data design matters more than the model:** v1 reached about 96% by learning register. After length matching, its word-count baseline fell to 49.9% (chance) while accuracy stayed at 95.9%. The confound baselines and the pilot gate exist to stop that from happening again.
- **Short Paragraphs are the main accuracy risk.** Median paragraphs are 48 words (PELIC) and 69 words (ELLIPSE), and published detectors become unreliable at 100 tokens or fewer. Expect a meaningful Inconclusive rate. That is the honest result, not a defect.
- **Corpus caveats** from `docs/research/data-sources.md`:
  - ELLIPSE and ICNALE are timed test essays, a different register from coursework.
  - ICNALE has only 2 prompts, one reason it is evaluation-only.
  - ICNALE's terms forbid redistribution, and whether it permits ML use is unverified. Confirm the terms before relying on it.
  - PELIC's CC BY-NC-ND licence forbids redistributing derived data.
- **Budget:** at assignment scale, Claude generation costs well under the cap (rough estimate: under $1 with Haiku 5.5, a few dollars with Sonnet 5.5, through the Batch API). OpenAI prices are to be confirmed before the full run. The $20 hard cap is enforced in code regardless.
- **Delivery tiers** (no fixed deadline; the developer decides when to stop):
  - must: pilot, gate, Stage 1, ICNALE evaluation, reviewer app;
  - should: full dataset, Stage 2, smoothing, Spliced-document evaluation;
  - could: polish Stress test, held-out-model slice, UI polish.

# 12: Spliced documents and Stage 2 AI family

**What to build:** Document-level behaviour.

Spliced documents:
- A builder takes held-out essays with complete triplets and makes Spliced documents, with k Paragraphs (k from 0 to all) replaced by their counterparts from one AI Source, and ground truth per block.

Stage 2 in `assess`:
- Averages Claude-vs-ChatGPT log-odds over all AI-flagged Paragraphs.
- Gives the Document an AI family with a Confidence.
- AI-flagged Paragraphs carry that family, unless a Paragraph's own evidence passes the strong-disagreement threshold.
- A Document with no AI-flagged Paragraphs has no AI-family line.

`evaluate` reports Document-level results by k (spec: Spliced-document builder, Calibration and decision; ADR-0002).

**Blocked by:** 03, 09

**Status:** resolved (built and measured on the full run 2026-12-04)

- [x] The Spliced-document builder produces Documents for each k with correct per-block ground truth, using only one AI Source per Document and only held-out essays
- [x] Through `assess` with a stub Scorer: several AI-flagged Paragraphs leaning Claude give the Document family Claude, and all of them carry Claude
- [x] A Paragraph whose own Claude-vs-ChatGPT evidence passes the strong-disagreement threshold keeps its own family
- [x] A Document with zero AI-flagged Paragraphs has no AI-family output
- [x] `evaluate` reports Paragraph- and Document-level results for each k, including k = 0, which measures Document-level False accusation

## Answer

**2026-12-04: Built.**
- **Stage 2:** `assessment.decide_document` runs Stage 1 per Paragraph, then averages the Claude-vs-ChatGPT log-odds of the AI-flagged Paragraphs.
  - **Family:** the Document's family is the side the average falls on, with Confidence sigmoid(|average|).
  - **Paragraphs:** AI-flagged Paragraphs carry that family, with Confidence P(AI) × the family Confidence.
  - **Override:** a Paragraph whose own P(other family | AI) reaches `DecisionSettings.strong_disagreement` (default 0.99) keeps its own family.
  - **No AI flags:** a Document with none has no family.
  - **Scope:** `assess` uses it. Inconclusive Paragraphs do not vote.
- **Builder:** `paragraph_provenance/spliced.py` builds from held-out splits only; train and validation are refused.
  - **Documents:** per eligible essay, one k = 0 Document. Then, per AI Source and per k from 1 to n, one Document with a seeded run of k adjacent Paragraphs replaced.
  - **Block truth:** each block keeps its ground truth. Not-assessed blocks stay as they were, with no truth.
  - **Exclusions:** essays in the unseen-model slice are left out.
  - **`allow_gaps=True`:** also keeps essays with Incomplete triplets, minus those Paragraphs.
- **Evaluation:** `evaluation.evaluate_spliced` reports per k and per mix ("none", "some", "all"):
  - Paragraph macro-F1, AI recall, Paragraph False accusations and the Inconclusive rate;
  - Documents flagged, with a 95% upper bound (the Document-level False-accusation rate at k = 0);
  - Document family accuracy, and Paragraph family accuracy after Stage 2 against each Paragraph's own family.
- **Tests:** `tests/test_spliced.py` and `tests/test_assessment.py`.
- **Script:** `scripts/spliced_eval.py` writes `artifacts/full/spliced-eval.json`.

**Results:** the full run's DeBERTa (seed 42) at its length-band settings (38). TF-IDF is in the JSON.

**Few test essays have several Paragraphs.**
- **Strict build:** of the 426 eligible test essays, 407 are a single Paragraph. That is mostly ICNALE, whose essays are one long block. Most multi-Paragraph essays lose eligibility to an Incomplete triplet.
- **With gaps allowed:** 476 essays and 1,758 Documents.

| Gaps allowed | k = 0 | k = 1 | k = 2 | k = 3 | k = 4 | k = 5 |
|---|---|---|---|---|---|---|
| Documents | 476 | 952 | 124 | 96 | 68 | 32 |
| Documents flagged | **1 (UB 1.0%)** | 96% | 94% | 97% | 99% | 94% |
| AI Paragraph recall | | 96% | 87% | 88% | 91% | 89% |
| Inconclusive rate | 6% | 6% | 12% | 12% | 10% | 11% |
| Human Paragraphs falsely flagged | 1/641 | 0/330 | 0/206 | 0/110 | 0/42 | 0/10 |
| Document family right | | 98.9% | 99.1% | 100% | 100% | 100% |

- **Document-level False accusation:** 1 of 476 all-Human Documents is flagged (strict build: 1 of 426).
- **Recall is lower inside multi-Paragraph essays** (87–91% against 96%). Their Paragraphs are shorter, so more fall under 25 words or into the stricter short-Paragraph bands. AI-flagged Documents are still caught at 94–99%.
- **The family is already near 99–100% for the training models,** so pooling has little to fix there: "some" mixes go from 98.4% (own family) to 99.0%.
- **Macro-F1 at k = 0 (0.32) is not meaningful:** only the Human class is present.

**Pooling on unseen models.** Few real essays hold several sampled unseen-model Paragraphs; the 64 "some" Documents mostly have k = 1. So same-model groups of m AI-flagged unseen-model Paragraphs (ticket 16 set) were pooled, with 2,000 draws per model:

| AI-flagged Paragraphs pooled | 1 | 2 | 3 | 5 |
|---|---|---|---|---|
| Family right, DeBERTa | 92.4% | 96.1% | 98.9% | 99.9% |
| Family right, TF-IDF | 92.0% | 96.5% | 98.7% | 99.8% |

**Stage 2 fixes the unseen-model family weakness from ticket 16** once a Document has three or more AI-flagged Paragraphs. A single unseen-model Paragraph stays at about 92%.

**Strong-disagreement threshold:** 0.95, 0.99 and 1.0 give the same results to within one Paragraph. On single-Source Documents every override is a family error, and with DeBERTa's confident family scores, overrides are rare. 0.99 is kept.

**Not done:**
- The Document family Confidence, sigmoid(|average log-odds|), is not calibrated. It does not grow with the number of Paragraphs, although the accuracy above does. Calibrating it could use these pooled draws.
- Neighbour smoothing (13) can now be fitted on these Documents, but the strict build has few multi-Paragraph essays. It would need gaps allowed, or a split with more complete essays.

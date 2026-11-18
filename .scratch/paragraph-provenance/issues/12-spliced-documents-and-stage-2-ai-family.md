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

**Status:** ready-for-agent

- [ ] The Spliced-document builder produces Documents for each k with correct per-block ground truth, using only one AI Source per Document and only held-out essays
- [ ] Through `assess` with a stub Scorer: several AI-flagged Paragraphs leaning Claude give the Document family Claude, and all of them carry Claude
- [ ] A Paragraph whose own Claude-vs-ChatGPT evidence passes the strong-disagreement threshold keeps its own family
- [ ] A Document with zero AI-flagged Paragraphs has no AI-family output
- [ ] `evaluate` reports Paragraph- and Document-level results for each k, including k = 0, which measures Document-level False accusation

# Two-stage Verdict: Human vs AI per Paragraph, AI family per Document

Reviewers report that a Document mixes Human text with at most one AI Source, and rarely both Claude and ChatGPT. So the tool decides in two stages. Stage 1 classifies each Paragraph as Human, AI, or Inconclusive. Stage 2 pools every AI-flagged Paragraph in the Document to choose between Claude and ChatGPT, and gives that family to those Paragraphs unless a Paragraph's own evidence strongly disagrees. Telling Claude from ChatGPT on one short Paragraph is much less reliable than on several pooled together, and the Human-vs-AI decision is the one that carries False-accusation risk, so it gets its own calibrated threshold.

## Considered Options

- Flat 3-way classifier per Paragraph. Rejected: it throws away the one-family-per-Document prior and ties the False-accusation threshold to the Claude/ChatGPT confusion.

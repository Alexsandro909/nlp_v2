# 01: Walking skeleton: one corpus to one Verdict

**What to build:** The thinnest end-to-end path through the whole tool, so every later ticket only adds behaviour to existing pieces.
- A PELIC-format fixture corpus is read into Known-human Documents.
- A basic segmenter splits them into Paragraphs, and a pass-through normalizer stands in for the real one.
- A scripted fake Generator produces Claude and ChatGPT counterparts for each Human Paragraph, forming Matched triplets.
- `build_dataset` freezes a dataset with a simple split by essay.
- A TF-IDF + logistic regression trainer produces a Scorer.
- `assess` takes pasted text and returns a Verdict (Human, Claude or ChatGPT) per Paragraph.
- `evaluate` reports macro-F1.

Everything is deliberately thin. Later tickets replace each part.

Includes project prefactoring: initialize the git repository, the `uv` project, the `unittest` setup, and ignore rules for artifacts, raw data and secrets.

See the spec: `.scratch/paragraph-provenance/spec.md` (Implementation Decisions → Modules; Testing Decisions).

**Blocked by:** None (can start immediately)

**Status:** ready-for-agent

- [ ] The repository is a git repo with a `uv` project; artifacts, raw corpora and secret files are git-ignored
- [ ] The Generator and Scorer exist as injected interfaces matching the spec's contracts, with a scripted fake Generator for tests
- [ ] A test calls `build_dataset` on a PELIC-format fixture plus the fake Generator, and gets a frozen dataset with Paragraphs, triplet IDs, a generation manifest and a split in which no essay crosses splits
- [ ] A test calls `assess` with a stub Scorer on pasted text and gets one Verdict per Paragraph, in order
- [ ] A test calls `evaluate` with a stub Scorer of known outputs and gets the hand-computed macro-F1
- [ ] A smoke test trains the TF-IDF Scorer on the fixture dataset, and `assess` and `evaluate` both accept it
- [ ] No test uses the network or real corpora

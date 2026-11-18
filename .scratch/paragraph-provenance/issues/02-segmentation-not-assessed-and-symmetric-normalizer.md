# 02: Segmentation, Not assessed and the symmetric normalizer

**What to build:** Documents are split into blocks the same way at dataset build and at assessment. Headings, reference-list entries, bullet items and block quotes are marked Not assessed: they get no Verdict and never become training Paragraphs. Every Paragraph from every Source then goes through one normalizer that:
- removes or neutralizes anonymization tokens (such as `Generic_Name`, `ANON_NAME_n`, `@PERSON` and ICLE-style markers);
- strips markdown and list syntax;
- normalizes quotes, dashes, Unicode forms and whitespace.

Typography and corpus artifacts can then no longer separate Human from AI text (spec: Segmenter, Normalizer).

**Blocked by:** 01

**Status:** ready-for-agent

- [ ] Through `build_dataset`: fixture essays containing headings, reference lists, bullet items and block quotes yield Not-assessed blocks, and none of them appear among trainable Paragraphs
- [ ] Through `build_dataset`: anonymization tokens in Human text and markdown, curly quotes and em-dashes in fake-Generator text come out normalized identically, so no Source keeps a distinguishing artifact
- [ ] Through `assess`: the same Document yields the same block segmentation as at dataset build, with Not-assessed blocks reported with their block kind and no Verdict
- [ ] Normalization at `assess` time matches dataset-build normalization

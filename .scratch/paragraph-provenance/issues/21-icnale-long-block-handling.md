# 21: ICNALE long-block handling

**What to build:** Stop ICNALE's one-block essays from dominating the test-set False accusations.
- ICNALE Written Essays are a single 180–290-word block, so each becomes one long Paragraph at position 0. That is far longer than most training Paragraphs.
- In the pilot (08), 8 of the 12 Human test Paragraphs wrongly called AI were ICNALE essays, and all 8 were called Claude.
- Options: split long blocks into paragraph-sized units with the same segmentation rules (02), or report ICNALE only within a length bin that training covers. Decide and record the choice.

**Blocked by:** 08

**Status:** resolved

- [x] The choice is recorded with its reason
- [ ] ICNALE Paragraph lengths in the eval-only slice match the training length distribution, or are reported in a separate bin

## Answer

**2026-11-21: Keep ICNALE essays whole (agreed with the user).**
- ICNALE essays have no paragraph breaks at all: each is one line of 179–330 words. Splitting at sentence boundaries would invent Paragraphs that do not exist.
- Their median of 208 words falls inside the training range, where the 90th percentile is 233 words.
- The misclassification review points to writing style and first-person opinion writing as the cause, not segmentation, so ticket 19 is the likelier fix.
- Built: the false-accusation report adds a `corpus_length_bin` breakdown (for example `ICNALE 100+`), so ticket 23 can compare ICNALE against training Paragraphs of the same length.

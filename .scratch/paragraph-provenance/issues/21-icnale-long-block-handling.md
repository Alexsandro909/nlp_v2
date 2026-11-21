# 21: ICNALE long-block handling

**What to build:** Stop ICNALE's one-block essays from dominating the test-set False accusations.
- ICNALE Written Essays are a single 180–290-word block, so each becomes one long Paragraph at position 0. That is far longer than most training Paragraphs.
- In the pilot (08), 8 of the 12 Human test Paragraphs wrongly called AI were ICNALE essays, and all 8 were called Claude.
- Options: split long blocks into paragraph-sized units with the same segmentation rules (02), or report ICNALE only within a length bin that training covers. Decide and record the choice.

**Blocked by:** 08

**Status:** needs-triage

- [ ] The choice is recorded with its reason
- [ ] ICNALE Paragraph lengths in the eval-only slice match the training length distribution, or are reported in a separate bin

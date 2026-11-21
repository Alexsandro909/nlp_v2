# 20: Length control and pilot size

**What to build:** Cut length rejections and get the pilot to about 300 complete triplets.
- In the pilot (08), 91 of 460 generations (20%) failed the ±30% length rule, and every one but two was **too long**. Claude caused 71 of the 91 (31% of Claude requests), with a median of 1.63× the target. ChatGPT caused 20 (9%), with a median of 1.68×. Only 151 complete triplets survived, about half the target.
- Strengthen the length instruction, for example by stating a hard word range rather than "about N words".
- Derive the output token bound from the target, so overshoot is cut short less often. The current bound is `max(256, 4×target + 64)` tokens. Two Claude outputs still hit it, which fixes nothing and wastes the spend.
- Oversample candidate triplets (`--target-triplets`) so that about 300 remain complete after rejection.

Do not loosen the ±30% rule: it keeps length matched within each triplet.

**Blocked by:** 08

**Status:** needs-triage

- [ ] The length rejection rate on a sample is reported per Source and is well under 20%
- [ ] The pilot candidate count is set so that about 300 complete triplets are expected

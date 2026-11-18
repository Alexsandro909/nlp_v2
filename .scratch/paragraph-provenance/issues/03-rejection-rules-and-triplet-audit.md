# 03: Rejection rules and triplet audit

**What to build:** Generated Paragraphs are rejected when they contain meta-text (such as "Here's the next paragraph:"), when they fall outside ±30% of the target length, or when their n-gram overlap with the real next Human Paragraph is above the threshold (a sign the model memorized the corpus essay). The audit records every rejection with its reason, plus counts per rule. A Matched triplet is complete only when both counterparts are accepted. Incomplete triplets are handled by one fixed rule, recorded in the audit (spec: Rejection rules).

**Blocked by:** 01

**Status:** ready-for-agent

- [ ] Through `build_dataset` with a scripted fake Generator: a meta-text output, a too-short output, a too-long output and a near-copy of the true next paragraph are each rejected with the correct reason
- [ ] The audit reports counts per rejection rule
- [ ] Rejected outputs are recorded in the generation manifest with their reason, and never appear as trainable Paragraphs
- [ ] Triplets with a rejected or missing counterpart are handled per the documented rule (excluded, or kept and flagged), and the audit counts them
- [ ] The overlap threshold and length tolerance are configuration, recorded in the frozen dataset

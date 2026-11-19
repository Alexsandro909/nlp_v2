# 04: Remaining corpus readers and roles

**What to build:** Readers for ELLIPSE, PERSUADE 2.0 and ICNALE Written Essays, alongside the PELIC reader from 01, so all four required corpora can feed `build_dataset`. LOCNESS and BAWE (L1 portion) are optional (ADR-0004): add their readers only if their files have arrived in `corpora/raw/`.

Each Known-human Document carries:
- corpus, writer ID, essay ID;
- prompt, discipline or genre, and L1 or country, when available;
- collection period;
- a corpus role: `train`, `native-control` or `eval-only`.

ICNALE is `eval-only`, with its country and native-control groups preserved. PERSUADE essays with `ell_status` = No are `native-control`. Decide and record the role of PERSUADE's ELL = Yes and blank-status essays. PERSUADE has no writer-ID column, so use the essay ID as the writer ID and mark it as an assumption. Readers refuse text that can't be dated before November 2022. Readers match the real file formats obtained in ticket 00. Tests use small fixtures in those formats (spec: Corpus readers; ADR-0003).

**Blocked by:** 00, 01

**Status:** ready-for-agent

- [ ] Each of the three new readers loads a fixture in its real native format, and `build_dataset` accepts the result
- [ ] Every Document carries the metadata fields above, with explicit markers where a corpus lacks a field
- [ ] ICNALE Documents are tagged `eval-only` with country and native-control group; PERSUADE non-ELL (and LOCNESS and BAWE-L1, if present) are tagged `native-control`
- [ ] A Document without a pre-November-2022 collection date is refused with a clear error
- [ ] ICNALE's post-2022 "WE Plus" module is excluded
- [ ] Each reader has been run once against the real downloaded corpus, and its Document and Paragraph counts are recorded in the ticket's comments

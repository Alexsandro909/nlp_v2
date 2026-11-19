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

## Reader metadata

- IDs are scoped to their corpus. `None` marks unavailable metadata. ELLIPSE has no writer ID and provides prompt titles. PELIC retains the question ID even when the prompt stem is missing, and exposes the integer `draft_version`.
- PERSUADE uses `essay_id_comp` as the essay ID and as a writer proxy (`writer_id_is_assumed=True`). The raw `essay_id` column has collisions across distinct competition records. ELL=Yes is `train` to include more learner writing. The reader reports blank or whitespace-only status as `eval-only`; the dataset builder excludes these records as `unknown-ell-status`. ELL=No is `native-control`, labelled `non-ELL` in `native_control_group`.
- ICNALE uses the same country/group and participant number as the writer ID across both prompts. The native-control cohort has English as L1 and keeps its `XX_1`, `XX_2`, or `XX_3` subgroup. Its country is unavailable in the essay archive. The entire reader is `eval-only`.
- ELLIPSE and PERSUADE use the documented collection periods for the specific releases. ICNALE v2.6 contains the original 2007–2013 collection with later corrections. PELIC validates each row's semester. [Feedback Prize collection notes](https://the-learning-agency-lab.com/the-feedback-prize-overview/) · [PERSUADE 2.0 release](https://github.com/scrosseye/persuade_corpus_2.0) · [ICNALE release history](https://language.sakura.ne.jp/icnale/modules.html)

## Comments

| Reader | Documents | Paragraphs |
| --- | ---: | ---: |
| PELIC | 46,204 | 113,592 |
| ELLIPSE | 6,482 | 35,737 |
| PERSUADE 2.0 | 25,996 | 140,959 |
| ICNALE | pending: correct ICNALE_ZIP_PASSWORD needed | pending: correct ICNALE_ZIP_PASSWORD needed |

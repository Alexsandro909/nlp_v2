# PERSUADE 2.0 (non-ELL) is the main native control; LOCNESS and BAWE are optional

Pilot gate rule (iv) compares False-accusation rates of native and L2 held-out humans, so the pilot needs native-speaker student writing it can hold out. The plan named LOCNESS and BAWE for this. On 2026-11-19 neither could be obtained: the LOCNESS request form is broken (only a `[ninja_form id=43]` placeholder renders), and the Oxford archive that hosts BAWE resets every connection from the developer's machine. PERSUADE 2.0 was already in the research notes, is CC BY 4.0, and downloads directly. Its 13,467 non-ELL essays (US grades 6–12, 14 prompts, median 5 paragraphs and 389 words, pre-2022) become the main `native-control` source. LOCNESS and BAWE stay optional extras, added if access arrives. The comparison is also cleaner this way: non-ELL PERSUADE and ELLIPSE are both US secondary-school persuasive essays, so the native-vs-L2 gap isn't mixed up with a UK-university vs US-school difference.

## Consequences

- Reports say "non-ELL", not "native speaker": non-ELL includes bilingual students who have left ELL support.
- PERSUADE has no writer-ID column. Each essay is treated as one writer. This is an unverified assumption and is recorded as such; if repeat writers turn up, the writer-grouped splits and per-writer counts must be revisited.
- About 13% of non-ELL essays contain anonymization tokens (`Generic_Name`, `STUDENT_NAME`, …). The reader and gate rule (iii) must handle them.
- None of the 3,911 ELLIPSE train essays appear in PERSUADE (first-300-character match, measured 2026-11-19), so the two corpora don't overlap.
- PERSUADE is school writing, not university coursework. That register gap is accepted for the native control; it's the same register as ELLIPSE.

## Considered Options

- Wait for LOCNESS and BAWE. Rejected: both depend on third parties with no date, and they would block the pilot.
- The 50 LOCNESS essays in the public W&I+LOCNESS (BEA 2019) release. Rejected as the native control: 50 writers is far too few for a per-writer 2× comparison, and its file format differs from the real LOCNESS release.

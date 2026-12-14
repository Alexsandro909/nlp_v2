# The pilot gate is recorded as failed on rule (i); data fixes stop at pilot 5

The pre-registered pilot gate needs every confound baseline at or below 0.45 macro-F1. Five pilots fixed the data between runs, and the register/readability baseline never got there: 0.703, 0.563, 0.632, 0.595 and 0.515. Pilot 5 passes the other three rules: TF-IDF margin 0.324, no artifact tokens, and an L2/native False-accusation ratio of 1.53. Each fix closed part of the gap. The fixes were register-matched prompts, sentence shape, per-model length, best-of-3 selection, and copying the student's run-ons. In pilot 5 the remaining shortcut is word choice. AI text repeats words less than students do (type-token ratio 0.74–0.76 against 0.66), and ChatGPT uses longer words. On 2026-11-22 the developer chose to stop fixing the data and record rule (i) as failed at 0.515, instead of running a sixth pilot (ticket 34).

## Consequences

- The gate verdict is **fail**. The thresholds are not moved. Pilot 5 (`artifacts/pilot-5`, dataset hash `2615beae…`) is the reference pilot.
- The full-dataset run (14) stays blocked, because the spec scales only after the gate passes. Scaling anyway would mean accepting a failed gate. That would be a separate, explicit decision, and it has not been taken.
- Any accuracy reported from this data must state the shortcut. A classifier using only six surface register features scores 0.515 on test, against 0.839 for TF-IDF, so part of TF-IDF's score may be register rather than Source. This is the v1 failure (ADR-0001) in a much smaller form, and it is measured rather than hidden.
- False accusations in pilot 5 are 16 of 48 test writers. That is far above the 1% cap the Inconclusive threshold is meant to reach, so pilot-5 models must not be presented as safe to use on real students.
- The known next fixes are written down in ticket 34 for anyone who reopens this: copying the student's word repetition, and joining run-ons with fewer commas. A ", and" habit in the models' run-ons is now the strongest TF-IDF feature.

## Considered Options

- **Pilot 6 with word-repetition prompting** (about US$0.28). Rejected for now. The gap was 0.065, and each earlier fix closed less than predicted.
- **Pilot 6 plus best-of-3 selection** (about US$0.85). Rejected. Selection matches on the baseline's own features, so a pass would show only that those features were matched (ticket 31).
- **Move the 0.45 threshold.** Not allowed. The gate was written before results so that it could not be moved.

## Addendum (2026-12-03): pilot 6 was run after all

The developer reopened the "no sixth pilot" decision to test the prompt-only fix from ticket 34 (tickets 35 and 36). Pilot 6 also fails rule (i), at 0.560 on test (validation 0.391). Word repetition improved, and the ", and" habit is gone. Comma use overshot, and characters per word still splits Claude from ChatGPT in opposite directions. The gate verdict stays **fail**. The thresholds are unchanged, and the full run (14) stays blocked pending a separate decision.

The same day, DeBERTa was compared with TF-IDF on pilot 5 (ticket 10). With a 50-word minimum and the 95% upper bound at or below 1% on held-out writers, it catches 89% of test AI Paragraphs against 60% for TF-IDF, and 96% of 50–99-word ones against 21%. Every caveat above still applies to those numbers.

## Addendum (2026-12-03): scaling despite the failed gate

The developer accepted the failed gate and chose to run the full dataset (14) with DeBERTa as the main model. This is the explicit decision the Consequences section asked for. The gate verdict stays **fail**. Every result from the full run must report:
- the rule (i) shortcut, measured again on the full test split;
- the held-out-pool False-accusation results.

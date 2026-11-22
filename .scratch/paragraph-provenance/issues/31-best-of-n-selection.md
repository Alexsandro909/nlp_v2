# 31: Keep the best of several candidates per counterpart

**What to build:** Generate several candidates for each AI counterpart and keep the one closest to its Human Paragraph in register, so the register/readability baseline drops below 0.45 (gate rule i).
- Pilot 3 (30) failed rule i at 0.632. The prompt matched the Human sentence count 60% of the time, but AI sentence lengths stayed far more even (shortest-to-longest spread of 8–11 words against 19 for Human), and AI repeats words less (type-token ratio 0.76–0.77 against 0.66).
- Ticket 30 concluded that more prompt wording is unlikely to close this. Human unevenness comes mostly from run-ons, which the prompt forbids as deliberate mistakes (19).

This is option 1 from ticket 30, chosen 2026-11-22. Option 2 (copying the student's punctuation habits) was not chosen, so the "no deliberate mistakes" decision from 19 stands.

Failure means fixing the data, not tuning the model, so the confound scorer, the gate thresholds and the prompt are unchanged.

**Blocked by:** 30

**Status:** resolved (built and measured in 32; did not close the gap)

- [x] Each counterpart can be requested n times, with one model, Prompt style and temperature shared by all n
- [x] The kept candidate is the passing one closest to the Human Paragraph in register; the others are recorded, not rejected
- [x] Single-candidate builds behave and hash as before
- [x] Pilot 4 (32) measured it: 0.595, not at or below 0.45. Selection gained 0.007 over the first passing candidate

## Comments

**2026-11-22: Built.**
- `DatasetConfig.candidates_per_request` (pilot flag `--candidates-per-request`, default 1). Each candidate is the same `GenerationRequest` apart from a `candidate` index. The model, Prompt style and temperature are drawn before the index is added, so all candidates share them. Selection therefore cannot shift the model or style mix toward whichever setting happens to look most human. The prompt is unchanged.
- **Selection:** the sign-off trim (28), normalization and every rejection rule run on each candidate first. Among those that pass, the kept one has the smallest distance to its Human Paragraph over the six register/readability features. Each feature is divided by its standard deviation across the build's Human Paragraphs, and the features are weighted equally. Ties go to the lower index. The features now live in `text.register_features`, shared with the confound baseline, so the two cannot drift apart.
- **What is kept is real output.** Every kept Paragraph is one unedited model response to the same prompt as before. This is data matching in the same spirit as the ±30% length rule. Length is matched by refusing outputs, and register is now matched by choosing among them.
- **Manifest:** every candidate gets an entry with `candidate`. A passing candidate also gets `register_distance`. One that passed but was not kept has reason `not_selected`. It is left out of the rejection audit and the rejection counts. A triplet is incomplete only if no candidate passes, so best-of-3 should also raise the complete-triplet rate. Pilot 3 lost 16% of requests to the length rule.
- **Compatibility:** with 1 candidate, the dataset settings hash leaves the new field out, and the manifest has no new keys. Request IDs do change, because the request now carries `candidate`. That only matters for new builds.
- **An honest caveat for the gate:** selection matches on the same features that the rule-i baseline uses. A low rule-i score after selection shows those particular shortcuts are gone from the data. It does not show that no other surface shortcut remains. Two checks guard against this. Rule ii still needs TF-IDF to beat the baselines by 0.15. Pilot 4 should also report how far each feature moved compared with candidate 0 alone, so it is visible what selection did.
- **Cost:** about 3× per pilot. Pilot 3 cost US$0.27, so pilot 4 should cost about US$0.80. The worst-case reservation is about US$3.30, against US$0.78 spent of the US$20 cap.
- Tests: `test_best_of_n_keeps_the_passing_candidate_closest_in_register`, `test_single_candidate_builds_record_no_selection`, and best-of-3 assignment and custom IDs in `test_build_dataset_freezes_batch_settings_and_actual_costs`. All 70 tests pass.

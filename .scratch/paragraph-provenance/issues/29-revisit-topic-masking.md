# 29: Revisit topic masking in TF-IDF

**What to build:** Decide again whether TF-IDF should mask assignment-prompt words, now that pilot 2 (23) shows masking helping. Test macro-F1 went from 0.745 to 0.779, where pilot 1 showed no difference (22).

**Blocked by:** 23

**Status:** wontfix

- [x] Decision recorded with its reason

## Answer

**2026-11-21: Keep TF-IDF unmasked, and keep measuring masking on every pilot.**
- The spec says gate failure "means fixing the data, not tuning the model". Masking changes the model that rules ii–iv measure, after seeing results.
- Masking can't help the failing rule. Rule i is about the confound baselines, which never see TF-IDF features. Rule ii already passes without masking (margin 0.181).
- Masking needs the assignment prompt at scoring time. `assess` takes only the Document, and a reviewer may not have the prompt (22).
- `scripts/topic_leakage.py` still runs on each pilot output (30). If masking keeps helping on the full dataset, treat it as a model-design question for the scorer (10), not a gate fix.

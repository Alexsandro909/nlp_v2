# 18: Volunteer smoke test

**What to build:** Run the five volunteers' own documents through the reviewer app and review every result by hand. This is a smoke test to catch a v1-style total failure, such as real human writing all coming back as AI. It is never used for training or tuning. Volunteers give documents they already have, ideally written before November 2022, and their authorship is recorded as they report it. With so few writers, no rate is claimed.

**Blocked by:** 11

**Status:** ready-for-human

- [ ] Documents from the five volunteers are collected with their consent, stored outside git, and labelled with reported authorship and approximate date
- [ ] Each document is run through the app, and per-block results are recorded
- [ ] Every False accusation and every surprising Inconclusive is noted, with the block text kept private
- [ ] A short summary in this ticket's comments says whether there is any sign of systematic failure
- [ ] Confirmed: none of these documents were used for training, calibration or threshold tuning

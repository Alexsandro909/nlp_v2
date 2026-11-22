# 34: Run pilot 5 with copied run-on sentences

**What to build:** Re-run the pilot gate (08) with run-on copying (33) and one candidate per counterpart, and record the result.
- Use `artifacts/pilot-5`, the same seed and the same shared ledger, and leave `--candidates-per-request` at 1. Spend so far is US$1.59 of the US$20 cap. The prompt changed, so all generations are new, at about US$0.27.
- Load `.env` so its `OPENAI_API_KEY` overrides the different Windows-wide key.
- If an OpenAI batch stalls, `python -m paragraph_provenance.batch_generation --complete-directly <job id>` finishes it through the regular API at 2× the price.

**Blocked by:** 33

**Status:** ready-for-agent

- [ ] Gate report saved, with rules i–iv and their measured values, compared against pilots 1–4
- [ ] Register/readability features and sentence-length spread per Source compared against the pilot-4 table in 32
- [ ] For counterparts asked for run-ons: how often the output has a sentence over 30 words
- [ ] Rule ii and the top TF-IDF features checked for a new run-on giveaway
- [ ] Length rejection rate per model and the complete-triplet count, compared against pilots 3 and 4
- [ ] `scripts/topic_leakage.py artifacts/pilot-5` re-run (29)
- [ ] ICNALE False accusations reported (26)
- [ ] Decision recorded: pass, which unblocks 09 onward and 14, or fail with a fix list

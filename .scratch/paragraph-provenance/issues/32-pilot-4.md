# 32: Run pilot 4 with best-of-3 selection

**What to build:** Re-run the pilot gate (08) with best-of-3 selection (31) and record the result.
- Use `artifacts/pilot-4`, `--candidates-per-request 3`, the same seed and the same shared ledger. Spend so far is US$0.78 of the US$20 cap. All requests are new because the request now carries a candidate index, so expect about US$0.80.
- Load `.env` so its `OPENAI_API_KEY` overrides the different Windows-wide key.
- If an OpenAI batch stalls, `python -m paragraph_provenance.batch_generation --complete-directly <job id>` finishes it through the regular API at 2× the price.

**Blocked by:** 31

**Status:** ready-for-agent

- [ ] Gate report saved, with rules i–iv and their measured values, compared against pilots 1–3
- [ ] Register/readability features per Source compared against the pilot-3 table in 30
- [ ] How far selection moved each feature: kept candidates against candidate 0 alone (31)
- [ ] Length rejection rate per model, and the complete-triplet count, compared against pilot 3
- [ ] `scripts/topic_leakage.py artifacts/pilot-4` re-run (29)
- [ ] ICNALE False accusations reported from the `eval-only` breakdown (26)
- [ ] Decision recorded: pass, which unblocks 09 onward and 14, or fail with a fix list

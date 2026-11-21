# 30: Run pilot 3 after the register and length fixes

**What to build:** Re-run the pilot gate (08) with tickets 25, 27 and 28 in place, and record the result.
- Use `artifacts/pilot-3` and the same shared ledger. Spend so far is US$0.507 of the US$20 cap. Every prompt changed, so all generations are new, at about US$0.30 like pilot 2.
- Load `.env` so its `OPENAI_API_KEY` overrides the different Windows-wide key.
- If an OpenAI batch stalls, `python -m paragraph_provenance.batch_generation --complete-directly <job id>` finishes it through the regular API at 2× the price.

**Blocked by:** 25, 27, 28

**Status:** ready-for-human (spends money)

- [ ] Gate report saved, with rules i–iv and their measured values, compared against pilots 1 and 2
- [ ] Register/readability features per Source compared against the pilot-2 table in 25
- [ ] Length rejection rate per model compared against the table in 27
- [ ] Count of trimmed sign-offs and placeholder rejections (28)
- [ ] `scripts/topic_leakage.py artifacts/pilot-3` re-run (29)
- [ ] ICNALE False accusations reported from the `eval-only` breakdown (26)
- [ ] Decision recorded: pass, which unblocks 09 onward and 14, or fail with a fix list

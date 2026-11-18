# 06: Real Generator through the batch APIs

**What to build:** A real Generator behind the existing interface. It submits batch jobs to the Anthropic and OpenAI APIs, so Matched triplets are produced by script with no manual prompting.

Each request is randomly assigned:
- a model from its Source's pool:
  - Claude: Claude Haiku 5.5 and Claude Sonnet 5.5.
  - ChatGPT: the current consumer-default GPT model and its mini variant. Confirm exact IDs and prices against OpenAI's live docs.
- a Prompt style: plain, undergrad persona, humanize, expand-notes, or L2 persona (L1 sampled from the ICNALE country list);
- a temperature.

Before submitting, the Generator estimates cost and refuses any batch that would push cumulative spend past the US$20 hard cap. Completed request IDs are recorded, so a rerun never pays twice. Every output is logged in the generation manifest. Thinking or reasoning effort is set to each API's minimum for this short-output task (spec: Generator; ADR-0001, ADR-0003).

**Blocked by:** 00, 01

**Status:** ready-for-agent

- [ ] The Anthropic and OpenAI implementations both satisfy the Generator interface used by `build_dataset`
- [ ] Prompt-style, model and temperature assignment is seeded and recorded per request in the manifest
- [ ] The cost estimate is shown before submission, and a batch that would exceed the cumulative cap is refused (tested with a fake cost source, no network)
- [ ] An interrupted run, when rerun, skips completed request IDs (tested without network)
- [ ] One live verification run of about 10 real requests per provider succeeds, with the real spend recorded against the cap
- [ ] No API key appears in code, logs or the manifest

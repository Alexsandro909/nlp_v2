# 00: Provide API keys and corpus access (guided)

**What to build:** A guided setup that walks the developer through every step only a human can do, and ends with credentials and corpus files where the pipeline expects them. Generate it with the `/wizard` skill: an interactive script that opens each URL, explains what to click, captures each value and stores it locally. Nothing secret is ever committed.

API keys:
- Create an Anthropic API key in the Anthropic Console and add a small amount of prepaid credit. The total project generation budget is US$20, split across both providers.
- Create an OpenAI API key and add a small amount of prepaid credit.
- Set a monthly spend limit in each provider's console, as a safety net in addition to the cap enforced in code.
- Store both keys in a local, git-ignored environment file and confirm each works with one cheap test call.

Corpus access. The readers in ticket 04 need the real files to match their formats:
- PELIC: public (GitHub, Git LFS).
- ELLIPSE: public.
- LOCNESS: request access from its distributor.
- BAWE: accept the Oxford Text Archive agreement and download.
- PERSUADE 2.0: public (Google Drive, linked from GitHub). Added 2026-11-19 as the main native control (ADR-0004); LOCNESS and BAWE became optional.
- ICNALE Written Essays: register on the ICNALE site; the download is password-protected. Exclude the newer post-2022 "WE Plus" module.
- Place every corpus in a git-ignored raw-data location, untouched.
- Record each licence's terms next to the files. In particular, check whether ICNALE's terms allow ML use (marked unverified in `docs/research/data-sources.md`).

**Blocked by:** None (can start immediately)

**Status:** resolved

**Progress (2026-11-19):** PELIC, ELLIPSE, PERSUADE 2.0 and ICNALE WE 2.6 downloaded and checksummed. Every acceptance item is met. Optional and still pending: LOCNESS (the request form is broken; access requested by email) and BAWE (the Oxford archive resets every connection from this machine). When either arrives, re-run `scripts/setup-00.sh`.

- [x] The guided setup script exists and can be re-run safely; it skips steps already done
- [x] Anthropic and OpenAI keys are stored locally, git-ignored, and each passes a one-call smoke check
- [x] A spend limit is set in both provider consoles
- [x] The four required corpora (PELIC, ELLIPSE, PERSUADE, ICNALE) are downloaded into the raw-data location, unmodified, with their licence terms recorded
- [x] ICNALE's ML-use permission is confirmed or flagged as a risk in the research notes
- [x] No secret or corpus text is committed to git

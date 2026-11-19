# Data sources for a Human / Claude / ChatGPT paragraph classifier (L2 student academic prose)

Researched 2026-11-18. Web research only. Every claim cites a source. Claims I could not confirm against a primary source are marked **UNVERIFIED**. Claims marked **(measured)** are things I checked by downloading the public file and inspecting it (scratch analysis only, no project code).

Design constraints this note is written against:
- Human text must be verifiably written before Nov 2022 (ChatGPT was released 30 Nov 2022, per [Ghostbuster §3 footnote](https://arxiv.org/abs/2305.15047)).
- Generation is context-matched: assignment prompt + preceding paragraphs + target length, then the next paragraph is generated. So we need intact paragraph breaks and, ideally, prompt text.
- The main population is L2 student writers. The costliest error is a false positive on human text. The previous attempt failed on a register shortcut (forum Q&A).

---

## 1. Pre-2022 English learner and student writing corpora

### 1a. Summary table

| Corpus | Writers / level | L1 coverage | Size | Essay length | Conditions | Prompt text included? | Paragraph breaks | Collection dates (pre-Nov-2022?) |
|---|---|---|---|---|---|---|---|---|
| **ICNALE WE** v2.6 | College students in 10 Asian countries/regions; CEFR A2, B1_1, B1_2, B2+; plus native-speaker controls on the same tasks [1] | Countries, not L1s: CHN, HKG, IDN, JPN, KOR, PAK, PHL, SIN/MYS, TWN, THA [1] | 2,800 writers, 5,600 essays, ~1.3M words [1] | 200–300 words [1] | Writing time "controlled" [1]. Exact limit and dictionary/spell-check rules **UNVERIFIED** | Yes. Only 2 prompts (part-time job, smoking ban) [1] | **UNVERIFIED** | Version updated Jan 2025 [1]. Collection years **UNVERIFIED**. The newer *WE Plus* module (v0.6, 2026-01) [1] may contain post-2022 essays, so exclude it unless it is dated |
| **ICLE** v3 | Upper-intermediate to advanced EFL university students [2][3] | 25 L1 backgrounds [2] | 9,529 essays, 5,766,522 words [3] | Mean 605 words (SD 233; median 550) [3] | Mixed. Argumentative essays may be untimed at home (dictionaries and grammars allowed) or under exam conditions. Timed/untimed is recorded per essay [3][4] | Titles are removed from the text but kept in the metadata database [3] | **UNVERIFIED** | Project began 1990; v3 released 2020 [3][5] → pre-2022 |
| **PELIC** | Intensive EAP program at the University of Pittsburgh, levels 2–5 (≈CEFR A2–C1) [6] | Mainly Arabic, Chinese, Japanese, Korean, Spanish, Turkish [6] | 1,177 students, 46,230 texts, 4.25M tokens [6] | Mostly short. Only 4,633 texts are ≥250 tokens **(measured)** | Mixed: in-class timed (for example "You have 30 minutes") and homework. Prompts come with instructions **(measured, question.csv)** | Yes, in `question.csv` [6] | Mostly kept: 4,397 of 4,633 texts ≥250 tokens contain newlines **(measured)**. The README says excess blank lines and `\r` were removed [6] | `created_date` runs 2006–2012 **(measured)** → pre-2022 |
| **EFCAMDAT** (2nd release) | EF online-school learners, 16 CEFR-aligned levels [7] | Worldwide. Cleaned subcorpus covers the 11 largest nationalities [7] | 1,180,310 texts, 174,743 learners [7] | Short. Per-level length **UNVERIFIED** | Untimed online lesson tasks (resume, budget advice, etc.) [7] | Not shipped. The task list is available to academics on request [7] | **UNVERIFIED** | **UNVERIFIED** |
| **CLC-FCE** | Cambridge FCE (upper-intermediate) candidates; ages peak at 16–20 and 26–30 [8][9] | Multiple L1s with metadata [8] | 1,244 scripts [8] | 2 tasks totalling 200–400 words; letters, reports, articles, compositions, stories [9] | Timed exam [9] | Yes, "prompts … are provided with the data" [9] | **UNVERIFIED** | 2000–2001 [8] → pre-2022 |
| **ELLIPSE** | US grades 8–12 English Language Learners [10][11] | Not recorded. The ELL flag is a binary state label [11] | ~6,500 final essays (8,890 initial) [10][11]; 3,911 rows in the public train CSV **(measured)** | Median 391 words, median 5 paragraphs **(measured)** | Timed. State standardized test, 25–30 minutes, typed on computer, no source texts [11] | Short prompt *title* only (for example "Distance learning"), 44 prompts in the train CSV **(measured)**. Full prompt wording **UNVERIFIED** | Kept: `\n\n` between paragraphs, and a `num_para` column **(measured)** | Released for the 2022 Kaggle "Feedback Prize – ELL" competition [12] → pre-Nov-2022. Exact years **UNVERIFIED** |
| **PERSUADE 2.0** | US grades 6–12 [13][14] | ELL status recorded for 24,787 essays [14]. ELL share **UNVERIFIED** | ~26,000 essays (12,875 source-based + 13,121 independent), 15 prompts [14] | Mean 402 words, mean 5.52 paragraphs [14] | Timed/untimed **UNVERIFIED** | Yes. "All prompts and sources are available within the PERSUADE corpus" [14] | Kept (paragraph counts are reported) [14] | 1.0 paper accepted June 2022 and the Kaggle competition was 2021 [14] → pre-2022 |
| **TOEFL11** (LDC2014T06) | TOEFL iBT test takers, scored low/medium/high [15][16] | 11 L1s: Arabic, Chinese, French, German, Hindi, Italian, Japanese, Korean, Spanish, Telugu, Turkish [15] | 12,100 essays (1,100 per L1), 8 prompts [15][16] | Mean 348 tokens [16] | Timed high-stakes test, computer-delivered at test centres [16]. A 30-min limit is **UNVERIFIED** | Yes, in `data/text/prompts/` [17] | **UNVERIFIED** | 2006–2007 [16] → pre-2022 |
| **MERLIN** | — | Not English. Targets are German, Italian, Czech [18] | — | — | — | — | — | Not applicable |
| **CEDEL2** | — | Not English. It is L2 *Spanish*, with native control subcorpora [19] | — | — | — | — | — | Not applicable |
| **LOCNESS** (native control for ICLE) | British A-level pupils, plus British and American university students [20] | English L1 | 324,304 words (60,209 + 95,695 + 168,400) [20] | **UNVERIFIED** | **UNVERIFIED** | **UNVERIFIED** | **UNVERIFIED** | Years **UNVERIFIED** |
| **BAWE** | UK undergraduate and taught-master's students; Warwick, Reading, Oxford Brookes [21][22] | 1,953 of 2,761 texts by L1-English writers; the rest by "proficient users" with other L1s [22] (≈2/3 vs 1/3 [23]) | 6,506,995 words; "just under 3,000" assignments [21] | Long assignments; exact distribution **UNVERIFIED** | Untimed graded coursework, "good-standard" [21] | Assignment prompts **UNVERIFIED** | TEI-conformant XML [24]. `<p>` handling **UNVERIFIED** | 2000–2007 [22] → pre-2022 |
| **MICUSP** | Final-year undergraduates and grad students; A-grade papers only [25] | Native-speaker status is in each header [25]. NS/NNS counts **UNVERIFIED** | ~830 papers, ~2.6M words, 16 disciplines, 7 paper types [25] | Long; exact distribution **UNVERIFIED** | Untimed coursework [25] | **UNVERIFIED** | Per-paper HTML/XML/PDF; paragraphs **UNVERIFIED** | Compiled 2004–2009 **UNVERIFIED** (catalogue snippet only) |

### 1b. Markup, placeholders and anonymization artifacts

These matter because AI text will never contain them. If they are left in, they become a free "human" label leak.

| Corpus | Artifact | Source |
|---|---|---|
| ICLE | Deleted quotes are marked `<*>` or `<quote>`, deleted references `<R>`, illegible words `<?>`. Essay titles and student names are replaced by a code such as `<ICLE-FR-UCL-0001.2>` | [3] |
| PELIC | `ANON_NAME_n` (4,036 occurrences), `ANON_URLPAGE` (822), `ANON_URLSITE` (278), `ANON_EMAIL` | [6]; counts **(measured)** |
| ELLIPSE and PERSUADE | `Generic_Name` (1,363 in the train CSV), `Generic_City` (286), `Generic_School` (112), `PROPER_NAME`, `LOCATION_NAME`, `STUDENT_NAME`, `TEACHER_NAME`, `RESTAURANT_NAME` | **(measured)** on [10]. PERSUADE non-ELL essays: `Generic_Name` (2,677), `STUDENT_NAME` (974), `TEACHER_NAME` (538), `PROPER_NAME` (271), `Generic_School` (266), `Generic_City` (135); 1,693 of 13,467 essays contain at least one **(measured 2026-11-19)**. |

**Overlap correction for ADR-0004.** Across both releases' train and test files, 171 PERSUADE ELL=Yes essays match an ELLIPSE essay exactly. With NFC normalization and whitespace collapsing, 742 PERSUADE ELL=Yes essays match an ELLIPSE content hash. The readers retain these records and expose the hash for cross-corpus deduplication and grouping in ticket 05.
| ASAP (Hewlett) | Aggressive anonymization that "expunged both named entities and most other capitalized words" (`@PERSON`, `@LOCATION`…). Zeng et al. had to drop affected essays so their model would not learn "`@` ⇒ human" | [16], [26] |
| CLC-FCE | Inline XML error annotation, for example `<NS type="TV">waken|woken</NS>`. Strip it back to the original learner text | [9] |
| TOEFL11 | Original and ETS-tokenized versions ship side by side. Use `original` | [17] |

### 1c. Access and licensing

| Corpus | How to obtain | Cost | Licence / redistribution | Obtainability risk |
|---|---|---|---|---|
| ICNALE | Register via form; a password unzips `ICNALE_WE_2.6.zip` [27] | Free [27] | Terms of Use item 7 prohibits reproducing or redistributing all or part of the data [1]. **Checked 2026-11-19:** the Terms of Use (items 1–7) do not mention ML use either way. The developer accepted eval-only use; this rests on silence, not an explicit grant, so it stays a low residual risk and no ICNALE text may appear in any released artefact | Low to get. Medium on licence clarity |
| ICLE v3 | Buy single-user, multi-user or site licence (i6doc / Presses universitaires de Louvain). Access is via a web interface with "corpus download facilities" [5]. A planned free release is delayed with no date [2] | Paid; price **UNVERIFIED** [5] | "Non-profit educational purposes only" [5]. Bulk full-text export is **UNVERIFIED** | **High**: cost, web-only access, non-profit clause |
| PELIC | GitHub (Git-LFS CSVs) [6] | Free | CC BY-NC-ND 4.0 [6]. No redistribution of modified data; non-commercial | Low |
| EFCAMDAT | Request form with academic email; admin approval; Google Drive [7] | Free | User Agreement PDF, research purposes [7]. Detailed terms **UNVERIFIED** | Medium (approval gate) |
| CLC-FCE | Accept the licence on cambridge.org and download [8] | Free | Licence text **UNVERIFIED**. A citation is required [8] | Low |
| ELLIPSE | GitHub CSV; test zip is password-protected (password in the README) [10] | Free | CC BY 4.0 [10] | Low |
| PERSUADE 2.0 | Google Drive CSVs linked from GitHub [13]. **Downloaded 2026-11-19:** the train CSV has 15,594 essays (13,467 non-ELL, 1,330 ELL, 797 blank) and no writer-ID column **(measured)** | Free | CC BY 4.0 [13] | Low. **Chosen as the main native control (ADR-0004)** |
| TOEFL11 | LDC catalogue LDC2014T06 [15] | Fee shown only after login [15] | LDC licence PDF [15]; terms **UNVERIFIED** | Medium (fee and LDC membership) |
| LOCNESS | Web form agreeing to the licence; zip download [28]. **2026-11-19:** the form doesn't render (`[ninja_form id=43]`); access requested by email to CECL. 50 LOCNESS essays are public inside the W&I+LOCNESS (BEA 2019) release | Not stated [28] | Non-commercial; no third-party distribution; use limited to the licensee's group and project [28] | **Medium**: broken form, waiting on email. Optional since ADR-0004 |
| BAWE | Oxford Text Archive #2539 after registration (the archive has moved to Oxford LLDS); also via Sketch Engine, search only [21][22] | Free to researchers who accept the conditions [21] | Research only. Texts may not be reproduced in full; quotes up to 200 running words [29] | **Medium**: on 2026-11-19 both archive hosts reset every connection from the developer's machine. Optional since ADR-0004 |
| MICUSP | Per-paper download from the ELI site, which is "now read-only" [30] | Free | "Freely available for study, research and teaching" [30]. Commercial use needs permission and a licence fee (per catalogue summary, **UNVERIFIED**) | Medium (no bulk download confirmed) |

### 1d. Notes
- **Register match.** The best matches for "student academic prose" are ICLE (argumentative university essays, mostly untimed) [3][4], BAWE and MICUSP (graded coursework) [21][25], and PELIC (EAP coursework) [6]. ICNALE, TOEFL11, CLC-FCE and ELLIPSE are timed test essays [1][9][11][16], a different register again. EFCAMDAT tasks such as resumes are not academic prose [7]. This is the same kind of register risk that sank the previous attempt.
- **Prompt diversity.** ICNALE has only 2 prompts [1] and TOEFL11 has 8 [15]. A classifier can memorise topic. Split train/test by prompt.
- **Paragraph length is short.** In ELLIPSE the median paragraph is 69 words (IQR 36–103), and 73% of paragraphs are under 100 words **(measured)**. In PELIC (texts ≥250 tokens) the median is 48 words and the 25th percentile is 11 words, which suggests titles or stray line breaks count as "paragraphs" **(measured)**. PERSUADE averages about 73 words per paragraph (402 words / 5.52 paragraphs, derived from [14]). See §3 for why this matters.

---

## 2. Prior AI-text-detection datasets relevant to student essays

| Dataset | Human text | AI generators | How AI text was generated | Mixed / boundary docs? | Known shortcut or artifact issues |
|---|---|---|---|---|---|
| **ArguGPT** (2023) [31] | 4,115 essays from WECCL (Chinese learners, in-class), TOEFL11, and GRE | 7 GPT-family models (incl. text-davinci-003, gpt-3.5-turbo); claude-instant used for OOD only | **Prompt-only**: essay prompt plus an added instruction such as "Please write an essay of 400 words", at temperatures 0.2–0.8 | No | GRE human essays are "mostly sample essays with high scores" [31]. RoBERTa scores 99% at essay level but 93% at sentence level [31] |
| **Ghostbuster** (2023) [32] | IvyPanda student essays (high school and university), WritingPrompts, Reuters | gpt-3.5-turbo for training; Claude for OOD eval | **Prompt-only with a reconstructed prompt**: ChatGPT first writes a prompt from the human essay, then an essay for it, length-matched "to avoid spurious effects of document length" [32] | Paragraph-level benchmark proposed in its Appendix F and released [32] | Native-ish essays; evaluated on L2 data (§3) |
| **MAGE** (2023/ACL 2024) [33] | CMV, Yelp, XSum, TLDR, ELI5, WritingPrompts, ROCStories, HellaSwag, SQuAD, SciXGen. No student essays | 27 LLMs incl. text-davinci-002/003, gpt-3.5-turbo, LLaMA, BLOOM, T0 | Three modes: **continuation** from the first 30 words of the human text, topical, and topical plus source info [33] | No | Top detector reaches 86.54% on OOD text from an unseen LLM [33] |
| **M4** (2023) [34] | Wikipedia, WikiHow, Reddit ELI5, arXiv, PeerRead plus non-English sets. No student essays | davinci-003, ChatGPT, GPT-4, Cohere, Dolly-v2, BLOOMz | Prompt-only, with multiple prompts per domain [34] | No | Mixed licences per source [34] |
| **M4GT-Bench** (2024) [35] | Adds **OUTFOX student essays** to M4 | M4 generators plus GPT-4, LLaMA-2 | Task 3 is **context continuation**: the problem statement plus the first 0–50% of a human essay, then the LLM continues [35] | **Yes**: a single human→machine boundary, scored by MAE [35] | Their own conclusion: good performance "usually requires an access to the training data from the same domain and generators" [35] |
| **OUTFOX** (AAAI 2024) [36] | 15,400 triplets of problem statement, student essay and LLM essay. Human essays come from the Feedback Prize (PERSUADE) data and are described as "native-speaker" [36] | ChatGPT and others | Prompt-only from the problem statement, plus adversarial in-context attacks [36] | No (but used in M4GT Task 3) | The PERSUADE source includes ELL writers [14], so "native-speaker" is approximate |
| **RAID** (ACL 2024) [37] | ~2,000 docs per domain: abstracts, books, news, poetry, recipes, Reddit, reviews, Wikipedia. No student essays | 11 models incl. GPT-4, ChatGPT, GPT-3, Cohere, LLaMA-2-70B-chat, Mistral, MPT | Title-templated prompt ("Write a recipe for {title}"); length deliberately *not* controlled; 4 decoding strategies, 11 attacks [37] | No | Repetition penalty and sampling changes fool detectors. Naive thresholds give "unacceptably high" FPR, so RAID reports accuracy at a fixed 5% FPR [37] |
| **DetectRL** (NeurIPS 2024 D&B) [38] | arXiv abstracts (2002–2017), XSum, WritingPrompts, Yelp; 2,800 per domain | GPT-3.5-turbo, PaLM-2-bison, **Claude-instant**, Llama-2-70b | Prompt-based plus attacks (paraphrase, polish, spelling noise); length augmentation by sentence splitting into 20-word bins up to 360 words [38] | Mixes LLM sentences into human text to simulate AI-assisted writing [38] | "Longer test data improves detector performance"; LLM polishing reduces AUROC by an average of 8.97% [38] |
| **Zeng et al. hybrid essays** (AAAI 2024) [26] | ASAP essays, US grades 7–10, >100 words | ChatGPT | **Context fill-in**: random sentences are removed and ChatGPT fills the gaps, giving 1+ boundaries [26] | **Yes**, multi-boundary at sentence level [26] | Dropped `@`-anonymized essays to avoid a label leak [26] |
| **Kaggle "LLM – Detect AI Generated Text"** (2023–24) [39] | PERSUADE essays | Hidden. The winners fine-tuned many open LLMs on PERSUADE to produce "student like essays" [40] | Prompt-based (details **UNVERIFIED**) | No | Test-set noise/typo details **UNVERIFIED** |
| **ETS GRE (Jiang et al. 2024)** [41][42] | 10,000 real GRE essays, 50 items | ChatGPT (10,000 essays) | Prompt-only on GRE items [42] | No | Not public |
| **Style as a Confound** (EMNLP 2026) [43] | 135,389 pairs of non-native manuscripts and their native-edited versions (2018–2025) | — (tests 13 detectors) | Not a generation dataset | — | Human editing style moves detector scores. Not usable as pre-2022 human data, since it covers 2018–2025 |

Notes:
- **No public dataset found combines Claude and ChatGPT generations context-matched to L2 learner essays.** ArguGPT is the only L2-essay set, and it is prompt-only with GPT-family models [31]. M4GT Task 3 [35] and Zeng et al. [26] are the closest to context-matched generation, and both use native or US K-12 essays. A targeted search found no released ChatGPT counterpart to ICNALE, TOEFL11 or ELLIPSE for detection (my search, not a primary-source claim).
- **Shortcut families seen in the literature:** length mismatch, which Ghostbuster length-matches to avoid [32]; anonymization tokens [26]; prompt or topic mismatch (ArguGPT GRE human essays are high-scoring samples [31]); decoding settings [37]; editing or polishing style [38][43]. Context-matched generation with a target length directly addresses the first and third.

---

## 3. Detector bias against L2 writers, and accuracy versus length

### 3a. Evidence table

| Study | Data | Finding | Caveats |
|---|---|---|---|
| **Liang et al. 2023** (Patterns) [44] | 91 TOEFL essays from a Chinese forum (year ≤2020) vs 88 US 8th-grade ASAP essays; 7 commercial detectors | Average FPR on TOEFL essays was **61.22%**. 18/91 were flagged by all 7 detectors and 89/91 by at least one. Near-perfect on US essays. Flagged essays had lower perplexity. A GPT-4 "enhance word choices" rewrite cut FPR to 11.77% [44] | Short essays; forum-sourced; off-the-shelf detectors only |
| **Ghostbuster** 2023 [32] | TOEFL11 (1,000), Liang's TOEFL-91, Lang8 (1,000) | All models >95% accuracy on TOEFL11. Ghostbuster gets 74.7% on TOEFL-91 (≈25% FPR) and a perplexity-only baseline 13.2%. Authors attribute the drop "largely, though not entirely" to length: TOEFL-91 median is 104 words vs TOEFL11 median 315 [32] | Supervised detector trained on native-ish data |
| **Jiang et al. 2024** (Computers & Education, ETS) [41] | GRE: 10k human + 10k ChatGPT essays | Best detector (e-rater features + GPT-2 perplexity) was nearly 100% accurate on holdout and showed "no evidence of bias against non-native English speakers" (as summarised by co-authors in [42]) | Full text not accessed (paywall); details via [42]. In-distribution test |
| **Turnitin** 2023 (vendor) [45] | ASAP, PELIC, ICNALE; up to 2,000 texts per group (L1/L2 × 150–300 / 300+ words) | At ≥300 words the L1/L2 FPR difference was not significant, and both were slightly above the 1% target. Below 300 words the gap grew and FPR was significantly above 1% [45] | Vendor self-report; numeric FPRs only in a chart |
| **Pangram** tech report 2024 (vendor) [46] | TOEFL-91, 3,907 ELLIPSE essays, 5,600 ICNALE essays | 0% FPR on TOEFL-91, 0/3,907 on ELLIPSE, 0.09% on ICNALE [46] | Vendor self-report; trained with content- and length-matched "synthetic mirrors" (see mitigations) |
| **Park et al. 2026** "Style as a Confound" [43] | 135,389 non-native and native-edited pairs; 13 detectors | Human-text FPR ranged from **0.0% to 100.0%** across detectors. Edits moved scores in different directions for different detectors, and score shifts tracked the amount of editing [43] | Professional manuscripts, not student essays |
| **Zu, Fauss & Li 2025** (ETS) [42] | Standardized English test items; GPT-3.5 and GPT-4 essays | Training on one generator raised false negatives on the other, but did **not** raise false positives [42] | Single test program |

### 3b. Proposed mitigations (as reported)
- **Train on matched human data instead of using zero-shot perplexity.** Liang et al. tie the bias to perplexity-based detection [44]. Supervised detectors evaluated on L2 data report low FPR [41][45][46].
- **Content- and length-matched negatives.** Pangram's "hard negative mining with synthetic mirrors" generates AI text matching the topic and length of each human example, so the model learns only LLM-specific traits [46]. This is essentially our context-matched design.
- **Minimum length or abstention.** Turnitin raised its minimum from 150 to 300 words and flags low-AI-share scores with an asterisk [47]. Ghostbuster "may be unreliable for documents with ≤100 tokens" [32].
- **Fix the operating point by FPR**, not accuracy. RAID reports detection at 5% FPR [37]. Turnitin targets a 1% document FPR [45].
- **Do not treat a score as proof.** Style confounds such as editing and polishing shift scores [38][43].

### 3c. Sentence- or paragraph-level accuracy versus length

| Source | Finding |
|---|---|
| Ghostbuster [32] | F1 rises with document length. Unreliable at ≤100 tokens; levels off at ≥500 tokens. Out-of-domain F1 for ~100-word documents was 75.6–93.1 |
| ArguGPT [31] | Fine-tuned RoBERTa: 99% essay-level vs 93% sentence-level accuracy |
| Turnitin [47] | Sentence-level FPR ~4% vs document-level FPR <1% (for documents with >20% AI) |
| DetectRL [38] | Longer test text improves performance; shorter *training* texts help robustness |
| SeqXGPT [48] | "Previous methods struggle in solving sentence-level AIGT detection" |
| OpenAI AI Classifier (Jan 2023) [49] | Reported as unreliable on texts under 1,000 characters; 26% TPR and 9% FPR on its challenge set; withdrawn July 2023. **UNVERIFIED** against the primary page, which returned 403; figures come from consistent secondary coverage |

**Implication (analysis, not a sourced claim):** typical L2 paragraphs fall around 50–75 words (§1d), which is below Ghostbuster's ~100-token reliability floor [32] and far below Turnitin's 300-word minimum [47]. Expect paragraph-level FPR to be materially higher than document-level FPR. Consider using essay context (the preceding paragraphs) as classifier input, or abstaining on short paragraphs.

---

## 4. Statistics: how many human paragraphs bound the false-accusation rate?

Method: an exact one-sided 95% Clopper–Pearson upper bound for a binomial proportion [50]. With zero observed false positives this reduces to n ≥ ln(0.05)/ln(1−p). The "rule of three" approximation, upper bound ≈ 3/n, is from Hanley & Lippman-Hand [51]. Numbers below were computed by me with an exact binomial CDF.

### 4a. Minimum number of independent human items to show FPR ≤ p at 95% confidence (one-sided)

| False positives observed (k) | Target FPR ≤ 1% | Target FPR ≤ 5% |
|---|---|---|
| 0 | **299** (rule of three: 300) | **59** (rule of three: 60) |
| 1 | 473 | 93 |
| 2 | 628 | 124 |
| 3 | 773 | 153 |
| 5 | 1,049 | 208 |
| 10 | 1,693 | 336 |

Two-sided 95% interval (2.5% in the upper tail), k = 0: 368 for ≤1% and 72 for ≤5%.

### 4b. What a given test set can claim (95% upper bound)

| Observed | Upper bound |
|---|---|
| 0 / 100 | 2.95% |
| 1 / 100 | 4.66% |
| 0 / 300 | 0.99% |
| 0 / 1,000 | 0.30% |
| 2 / 1,000 | 0.63% |
| 5 / 1,000 | 1.05% (fails the 1% target) |
| 0 / 3,000 | 0.10% |
| 10 / 3,000 | 0.57% |

### 4c. Planning for a realistic, non-zero true FPR (probability the bound lands at or under the target)

| True FPR | Target | n = 500 | 1,000 | 1,500 | 2,000 | 3,000 |
|---|---|---|---|---|---|---|
| 0.25% | ≤1% | 64% | 89% | 99% | >99% | >99% |
| 0.5% | ≤1% | 29% | 44% | 66% | 79% | 92% |

| True FPR | Target | n = 200 | 300 | 500 | 800 |
|---|---|---|---|---|---|
| 1% | ≤5% | 95% | >99% | >99% | >99% |
| 2.5% | ≤5% | 44% | 66% | 87% | 98% |

### 4d. Caveats (analysis)
- Binomial bounds assume **independent** trials [50]. Paragraphs from the same essay or writer are correlated, so either evaluate one paragraph per writer or use a writer-clustered bootstrap. The effective n is closer to the number of writers than the number of paragraphs.
- If the claim must hold **per subgroup** (each L1, proficiency band, corpus), each subgroup needs its own n. For example, ≥299 clean paragraphs from distinct writers for each of 5 L1 groups means ≥1,495 in total.
- The test set must be held out by **prompt and writer**, and should include a native control, so the bound reflects new writers rather than memorised topics.

---

## 5. Recommended shortlist

| Role | Corpus | Why (one line) | Obtainability risk |
|---|---|---|---|
| L2 #1 | **ICLE v3** | Best register match: 9,529 mostly untimed argumentative university essays, 25 L1s, mean 605 words, timed/untimed recorded per essay [3] | **High**: paid non-profit licence, web-interface access, bulk export and ML use unconfirmed [5] |
| L2 #2 | **PELIC** | Free EAP coursework dated 2006–2012, prompts included, newlines kept in ~95% of longer texts **(measured)**, L2 levels A2–C1 [6] | **Low**: GitHub, CC BY-NC-ND (no redistribution of derived data) [6] |
| L2 #3 | **TOEFL11** (fallback: **PERSUADE 2.0 ELL subset / ELLIPSE**) | 12,100 essays with 11 balanced L1s, prompts, score levels, dated 2006–07 [15][16]. It is also the dataset family behind the bias debate [32][44]. Fallback is free, paragraph-intact, CC BY 4.0 [10][13] | **Medium**: LDC fee and licence [15]. Fallback is **Low**, but it is US K-12 timed writing with `Generic_Name` placeholders |
| Native control | **LOCNESS** (add **BAWE L1-English** if more volume is needed) | Built as ICLE's native comparison, so genre-matched essays and no register confound [20]. BAWE adds 1,953 L1-English university assignments [22] | **Low**: free form-based licence, non-commercial, no third-party distribution [28]. BAWE is research-only [29]. Caveat: LOCNESS is small (324k words) [20] |

Why a native control is required (analysis): if the only human text is L2 English, the classifier can learn "fluent ⇒ AI". That would falsely accuse advanced L2 and native writers, the mirror image of the register failure in the previous attempt.

---

## References

1. ICNALE home page — https://language.sakura.ne.jp/icnale/
2. ICLE (UCLouvain CECL) — https://uclouvain.be/en/research-institutes/ilc/cecl/icle.html
3. ICLEv3 Handbook (Granger et al. 2020), PDF — https://www.new.enl.auth.gr/flt/wp-content/uploads/sites/8/2021/02/ICLEv3_manual.pdf
4. ICLE corpus collection guidelines — https://www.uclouvain.be/en/research-institutes/ilc/cecl/corpus-collection-guidelines
5. ICLE v3 release announcement — https://uclouvain.be/en/research-institutes/ilc/cecl/news/we-are-pleased-to-announce-the-release-of-the-international-corpus-of-learner-english-version-3
6. PELIC dataset (GitHub) — https://github.com/ELI-Data-Mining-Group/PELIC-dataset (DOI 10.5281/zenodo.3991977)
7. EFCAMDAT — https://ef-lab.mmll.cam.ac.uk/EFCAMDAT.html
8. CLC FCE Dataset (iLexIR) — https://ilexir.co.uk/datasets/index.html
9. Yannakoudakis, Briscoe & Medlock 2011, ACL — https://aclanthology.org/P11-1019.pdf
10. ELLIPSE corpus (GitHub) — https://github.com/scrosseye/ELLIPSE-Corpus
11. Crossley et al., ELLIPSE preprint (Zenodo) — https://zenodo.org/records/11217937
12. Pangram tech report reference list citing "Feedback prize – English language learning, 2022" (Kaggle) — https://arxiv.org/abs/2402.14873
13. PERSUADE 2.0 (GitHub) — https://github.com/scrosseye/persuade_corpus_2.0 ; preprint https://zenodo.org/records/8221504
14. Crossley et al. 2022, PERSUADE 1.0, Assessing Writing 54 — https://pmc.ncbi.nlm.nih.gov/articles/PMC9767095/
15. LDC2014T06 catalogue entry — https://catalog.ldc.upenn.edu/LDC2014T06
16. Blanchard et al. 2013, TOEFL11, ETS RR-13-24 — https://files.eric.ed.gov/fulltext/EJ1109982.pdf
17. LDC2014T06 README — https://catalog.ldc.upenn.edu/docs/LDC2014T06/README.txt
18. MERLIN platform — https://www.merlin-platform.eu/
19. Lozano 2021, CEDEL2 (repository record) — https://digibug.ugr.es/handle/10481/74855
20. LOCNESS (CECL) — https://uclouvain.be/en/research-institutes/ilc/cecl/locness.html
21. BAWE (Coventry University) — https://www.coventry.ac.uk/research/research-directories/current-projects/2015/british-academic-written-english-corpus-bawe/
22. BAWE (Helsinki CoRD) — https://varieng.helsinki.fi/CoRD/corpora/BAWE/
23. H. Nesi, Corpora-List post, April 2014 — https://listserv.linguistlist.org/pipermail/corpora/2014-April/024434.html
24. BAWE encoding (TEI) — https://text.www2.warwick.ac.uk/fac/soc/al/research/collections/bawe/papers/encoding_document.pdf (not opened; TEI conformance also stated in [22]) **UNVERIFIED**
25. MICUSP basic structure (Helsinki CoRD) — https://varieng.helsinki.fi/CoRD/corpora/MICUSP/basic.html
26. Zeng et al. 2024, hybrid-essay boundary detection (AAAI) — https://arxiv.org/abs/2307.12267
27. ICNALE download page — https://language.sakura.ne.jp/icnale/download.html
28. LOCNESS licence and download (Learner Corpus Association) — https://www.learnercorpusassociation.org/resources/tools/locness-corpus/
29. BAWE OTA conditions, Corpora-List announcement, Oct 2008 — https://listserv.linguistlist.org/pipermail/corpora/2008-October/012508.html (terms as quoted in search results; post not opened directly)
30. Michigan ELI, MICASE/MICUSP — https://prod.lsa.umich.edu/eli/language-resources/micase-micusp.html
31. Liu et al., ArguGPT — https://arxiv.org/abs/2304.07666
32. Verma et al., Ghostbuster (NAACL 2024) — https://arxiv.org/abs/2305.15047
33. Li et al., MAGE (ACL 2024) — https://arxiv.org/abs/2305.13242
34. Wang et al., M4 — https://arxiv.org/abs/2305.14902
35. Wang et al., M4GT-Bench — https://arxiv.org/abs/2402.11175
36. Koike et al., OUTFOX (AAAI 2024) — https://arxiv.org/abs/2307.11729
37. Dugan et al., RAID (ACL 2024) — https://arxiv.org/abs/2405.07940
38. Wu et al., DetectRL (NeurIPS 2024 D&B) — https://arxiv.org/abs/2410.23746
39. Kaggle, LLM – Detect AI Generated Text — https://www.kaggle.com/competitions/llm-detect-ai-generated-text
40. 1st-place solution repo — https://github.com/rbiswasfc/llm-detect-ai
41. Jiang, Hao, Fauss & Li 2024, Computers & Education 217:105070 — https://doi.org/10.1016/j.compedu.2024.105070
42. Zu, Fauss & Li 2025, AIME-Con (summarises [41]) — https://aclanthology.org/2025.aimecon-sessions.11.pdf
43. Park, Jeong & Kim 2026, "Style as a Confound" — https://arxiv.org/abs/2608.26710
44. Liang et al. 2023, "GPT detectors are biased against non-native English writers" (Patterns) — https://arxiv.org/abs/2304.02819
45. Turnitin blog, 26 Oct 2023, ELL bias study — https://www.turnitin.ca/blog/new-research-turnitin-s-ai-detector-shows-no-statistically-significant-bias-against-english-language-learners
46. Pangram Text technical report — https://arxiv.org/abs/2402.14873
47. Turnitin blog, 23 May 2023, CPO update — https://www.turnitin.co.uk/blog/ai-writing-detection-update-from-turnitins-chief-product-officer
48. Wang et al., SeqXGPT — https://arxiv.org/abs/2310.08903
49. OpenAI, "New AI classifier for indicating AI-written text" — https://openai.com/index/new-ai-classifier-for-indicating-ai-written-text/ (403 on fetch; **UNVERIFIED**)
50. Clopper & Pearson 1934, Biometrika 26(4):404–413 — https://doi.org/10.1093/biomet/26.4.404
51. Hanley & Lippman-Hand 1983, JAMA 249(13):1743–1745 — https://doi.org/10.1001/jama.1983.03330370053031

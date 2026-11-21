# 28: Handle template placeholders in generated text

**What to build:** Stop template slots such as `[Your Name]` from reaching the dataset.
- In pilot 2 (23), 3 ChatGPT letters ended with "Sincerely, [Your Name]" and passed the meta-text check.

**Blocked by:** 23

**Status:** resolved

- [x] A placeholder sign-off at the end is trimmed, so the Paragraph is kept
- [x] A placeholder anywhere else is rejected as meta-text
- [x] The manifest records which outputs were trimmed

## Answer

**2026-11-21: Trim the sign-off, reject other placeholders (agreed with the user).**
- **Why trim instead of reject:** across all four corpora, about 1,900 of roughly 1,950 Human letter closings ("Sincerely,", "Best regards") sit on their own line. They become separate blocks and never join the Paragraph above. A generated Paragraph with the sign-off cut off therefore matches how Human Paragraphs look.
- **Built:**
  - `DatasetConfig.sign_off_pattern` removes a trailing placeholder from the raw output before normalization, with an optional closing word before it (sincerely, regards, best wishes, thank you, and so on).
  - The length and overlap rules then run on what is left.
  - Each manifest entry has `trimmed_sign_off`.
- **Rejected as `meta_text`:** a placeholder anywhere else, such as `Dear [Recipient Name],` or `[Insert name] replaced…`, because cutting it out would leave a broken sentence.
- **Placeholder words:** a bracket starting with your, insert, enter, name, student, signature or recipient. Other brackets such as `[sic]` are untouched.
- All 3 pilot-2 cases were raw single-line endings, and all 3 would now be trimmed. Out of 1,241 outputs, no other generated text contained brackets.

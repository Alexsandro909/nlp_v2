# Context-matched generation on pre-2022 student prose

v1 trained on forum Q&A as Human text and assistant answers as AI text. It reached ~96% validation accuracy even after length matching, because it had learned register (casual forum vs polished assistant), not Source. Every real person who wrote new answers for it was flagged as AI. v2 therefore builds every training example as a Matched triplet. The Human Paragraph comes from a student-writing corpus collected before November 2022. Its Claude and ChatGPT counterparts are generated from the same Writing context (assignment prompt plus preceding Paragraphs) at the same target length. This leaves Source as the main remaining difference.

## Considered Options

- Reuse existing AI-text datasets from Hugging Face. Rejected: their human and AI sides come from different genres, which is v1's failure.
- Prompt-matched answers (same question, independent answers). Rejected: v1 did this, and register still differed.
- Recent human writing scraped from the web. Rejected: it may already contain AI text, so the Human Source can't be trusted.

## Consequences

The dataset can't come from public sources alone. It needs API generation spend and a manifest recording the model, prompt, settings and date for every generated Paragraph. Human coverage is limited to the corpora we can license.

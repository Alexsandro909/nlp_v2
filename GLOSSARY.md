# Paragraph Provenance

A tool for academic integrity reviewers that estimates, paragraph by paragraph, whether English student prose was written by a Human, Claude, or ChatGPT, and says how confident it is.

## Text

**Document**:
A student submission given to the tool by a reviewer, made of an ordered sequence of Paragraphs.
_Avoid_: File, essay (when meaning any submission), sample

**Paragraph**:
One free-standing block of prose within a Document; the unit the tool classifies. It is not assumed to answer any question.
_Avoid_: Response, answer, sample, chunk

**Mixed document**:
A Document containing Human Paragraphs together with Paragraphs from a single AI Source. Documents mixing Claude and ChatGPT are treated as rare.
_Avoid_: Hybrid, co-written

**Writing context**:
The assignment prompt plus the Paragraphs preceding a given Paragraph in its Document.
_Avoid_: Question, prompt (alone)

**L2 writer**:
A writer for whom English is not a first language. L2 writers are the primary population the tool must serve without False accusations.
_Avoid_: Non-native speaker (when meaning writing ability), ESL student

## Provenance

**Source**:
The true origin of a Paragraph: Human, Claude, or ChatGPT.
_Avoid_: Author, class, label (for the true origin)

**Known-human text**:
Text whose Human Source is trusted because it was collected before November 2022, when AI writing assistants became widely available.
_Avoid_: Human data (unqualified), organic text

**Matched triplet**:
A Human Paragraph plus one Claude and one ChatGPT Paragraph, each generated from that Paragraph's Writing context at its length and sentence count. When several candidates are generated for a counterpart, the passing one closest to the Human Paragraph in register is kept, unedited.
_Avoid_: Pair, QA triple

**Prompt style**:
The way an AI Paragraph was requested: plain, undergrad persona, humanize, expand-notes, or L2 persona. It stands in for the different ways students actually prompt AI.
_Avoid_: Template, instruction

## Output

**Verdict**:
The tool's output for one Paragraph: Human, Claude, ChatGPT, or Inconclusive, with a calibrated Confidence.
_Avoid_: Prediction, detection, label (for the output)

**Confidence**:
The calibrated probability that a Verdict's Source is correct.
_Avoid_: Score, certainty

**Inconclusive**:
The Verdict given when Confidence is below the abstention threshold or the Paragraph is too short to judge.
_Avoid_: Unknown, neutral, mixed

**Not assessed**:
The outcome for a block that is not student prose, such as a heading, reference entry, bullet item, or block quote. It carries no Verdict, unlike Inconclusive.
_Avoid_: Skipped, Inconclusive (for non-prose)

**False accusation**:
A Human Paragraph given a Claude or ChatGPT Verdict. This is the costliest error, and its rate is capped.
_Avoid_: False positive (ambiguous about which class is positive)

## Evaluation

**Confound baseline**:
A model that sees only a non-authorship property (length, register, readability, or topic). The classifier counts as working only if it clearly beats every confound baseline.
_Avoid_: Naive baseline

**Spliced document**:
A Mixed document built for evaluation by replacing some Human Paragraphs of a held-out Document with their Matched-triplet counterparts from one AI Source.
_Avoid_: Synthetic document, fake essay

**Fresh-writer set**:
Paragraphs from real people outside every training corpus, collected under conditions that rule out AI use. It is used only for evaluation.
_Avoid_: User test, manual test

**Stress test**:
An evaluation on text outside the trained Sources or conditions, such as other AI models, AI-edited human text, or human-edited AI text. It is measured but not trained on.
_Avoid_: Out-of-scope test

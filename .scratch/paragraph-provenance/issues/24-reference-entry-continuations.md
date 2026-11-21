# 24: Reference-entry continuation lines assessed as Paragraphs

**What to build:** Stop wrapped lines of reference-list entries from being assessed and sent for generation.
- The pilot review (08) found `PELIC:37543:8`, a 4-word fragment of a reference entry. It was assessed, and both AIs were asked to "continue" it.
- Segmentation is line-based, and only the first line of an entry matched the reference pattern. Lines such as "Opportunities. In: PTO Today. Retrieved July 10, 2010, from" and URL fragments stayed as Paragraphs, even after a "References:" heading. Entries dated "(n.d.)" did not match either.

**Blocked by:** 08

**Status:** resolved

- [x] Inside a references section, citation fragments (Retrieved, In:, vol., URLs, (n.d.)) and lines that do not end a sentence are reference entries
- [x] A full sentence after a reference list is still assessed
- [x] `PREPROCESSING_VERSION` bumped to 6

## Comments

**2026-11-21: Fixed in `text.py`, with tests in `tests/test_text.py`.** All 23 blocks after the heading in PELIC 37543 are now classified as reference entries.

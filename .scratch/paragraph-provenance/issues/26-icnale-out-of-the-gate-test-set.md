# 26: Take ICNALE out of the gate's test set

**What to build:** Evaluate the pilot gate on test Paragraphs from the training corpora only, and keep ICNALE for the release evaluation (15).
- Proposed after pilot 2 (23): 20 of the 33 falsely accused Human test Paragraphs were ICNALE essays, which have no training data and unseen prompts.

**Blocked by:** 23

**Status:** wontfix

- [x] Effect measured on pilot 2 before building

## Answer

**2026-11-21: Not built. On pilot 2 it makes the gate weaker and harder to pass.** Re-scoring pilot 2's saved models on test without ICNALE:

| | TF-IDF | register/readability | margin | native writers accused | L2 writers accused |
|---|---|---|---|---|---|
| test with ICNALE | 0.745 | 0.563 | 0.181 | 10/24 | 14/25 |
| test without ICNALE | 0.678 | 0.594 | 0.084 | 2/5 | 2/5 |

- Rule i gets worse (0.594) and rule ii would fail (0.084, minimum 0.15).
- Rule iv would rest on 5 native and 5 L2 writers. ICNALE supplies almost all of the test set's writers: 39 of 49.
- The spec also fixes the gate before results ("so that I can't move the goalposts"), and changing its test set after seeing pilot 2 would do exactly that.
- ICNALE's False accusations are a real problem, but for the release criterion (15), which is evaluated on ICNALE anyway. The gate report already breaks them down by `corpus` and `corpus_length_bin`.

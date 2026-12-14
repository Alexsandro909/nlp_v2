"""Measure how much TF-IDF relies on its highest-weight words.

Deletes the words TF-IDF weights most from every Paragraph, retrains, and
compares test macro-F1 and False accusations with the unedited baseline.
A random-word deletion of the same size is the control: if deleting the top
words costs much more than deleting random words, a few words carry the model.

    uv run python scripts/word_removal.py artifacts/pilot-5
"""
import dataclasses
import random
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from paragraph_provenance.assessment import DecisionSettings  # noqa: E402
from paragraph_provenance.dataset import FrozenDataset  # noqa: E402
from paragraph_provenance.evaluation import evaluate  # noqa: E402
from paragraph_provenance.tfidf import TfidfScorer, train_tfidf  # noqa: E402
from paragraph_provenance.tfidf_features import tokenize  # noqa: E402

SIZES = (10, 20, 50, 100, 200, 500)
ROUNDS, PER_ROUND = 8, 20


def ranked_words(scorer: TfidfScorer) -> list[str]:
    """Vocabulary ordered by the largest absolute coefficient over the three Sources."""
    vectorizer, model = (step for _, step in scorer.pipeline.steps)
    weights = abs(model.coef_).max(axis=0)
    terms = vectorizer.get_feature_names_out()
    return [str(terms[i]) for i in weights.argsort()[::-1]]


def without(dataset: FrozenDataset, words: set[str]) -> FrozenDataset:
    paragraphs = tuple(
        row if row["not_assessed"] else
        {**row, "text": " ".join(t for t in tokenize(row["text"]) if t.lower() not in words)}
        for row in dataset.paragraphs
    )
    return dataclasses.replace(dataset, paragraphs=paragraphs)


def run(label: str, dataset: FrozenDataset) -> tuple[TfidfScorer, float]:
    scorer = train_tfidf(dataset)
    result = evaluate(scorer, dataset, ("test",), DecisionSettings())
    f1 = result.macro_f1["test"]
    accused = result.false_accusations["test"]["overall"]["all"]
    print(f"{label:<34} test macro-F1 {f1:.3f}   False accusations "
          f"{accused.writer_accused}/{accused.writer_trials} writers", flush=True)
    return scorer, f1


def main(output_dir: Path) -> None:
    dataset = FrozenDataset.load(output_dir)
    train_counts = Counter(
        token.lower() for row in dataset.paragraphs_for("train") for token in tokenize(row["text"])
    )
    print(f"{len(dataset.paragraphs_for('train'))} train / {len(dataset.paragraphs_for('test'))} test "
          f"Paragraphs, {len(train_counts)} train word types\n")

    baseline, _ = run("baseline (nothing removed)", dataset)
    ranking = ranked_words(baseline)
    print(f"\nTop 20 words: {', '.join(ranking[:20])}\n")

    print("One-shot: delete the baseline's top-N words, retrain")
    common = [word for word, _ in train_counts.most_common(2000)]
    for size in SIZES:
        top = set(ranking[:size])
        run(f"  top {size}", without(dataset, top))
        # Control: same number of random words from the 2000 most frequent train words.
        pool = [word for word in common if word not in top]
        rand = set(random.Random(size).sample(pool, size))
        run(f"  random {size} (control)", without(dataset, rand))

    print(f"\nIterative: retrain, delete the new top {PER_ROUND}, repeat")
    removed: set[str] = set()
    scorer = baseline
    for round_number in range(1, ROUNDS + 1):
        new = [word for word in ranked_words(scorer) if word not in removed][:PER_ROUND]
        removed |= set(new)
        scorer, _ = run(f"  round {round_number} ({len(removed)} removed)", without(dataset, removed))
        print(f"      removed this round: {', '.join(new)}")


if __name__ == "__main__":
    main(Path(sys.argv[1] if len(sys.argv) > 1 else "artifacts/pilot-5"))

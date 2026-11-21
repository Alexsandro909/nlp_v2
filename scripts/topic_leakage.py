"""Measure how much TF-IDF relies on assignment-prompt words (ticket 22).

Retrains TF-IDF on a frozen pilot with each Paragraph's prompt words masked and
compares macro-F1 and test-set False accusations against the unmasked baseline.

    uv run python scripts/topic_leakage.py artifacts/pilot
"""
import dataclasses
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from paragraph_provenance.assessment import DecisionSettings  # noqa: E402
from paragraph_provenance.dataset import FrozenDataset, ParagraphRow  # noqa: E402
from paragraph_provenance.evaluation import evaluate  # noqa: E402
from paragraph_provenance.tfidf import train_tfidf  # noqa: E402
from paragraph_provenance.tfidf_features import tokenize  # noqa: E402

STOPWORDS = set(
    "a an the and or but if of to in on at for by with from as is are was were be been it this "
    "that these those you your i we they he she his her their our my me us them do does did not "
    "no yes can could should would will may might must have has had so than then there here what "
    "which who whom when where why how all any each more most other some such only own same too "
    "very just also about into over after before".split()
)


def prompt_words(row: ParagraphRow) -> set[str]:
    prompt = row["metadata"].get("prompt") or ""
    return {word.lower() for word in re.findall(r"[A-Za-z']+", prompt)} - STOPWORDS


def masked(row: ParagraphRow) -> str:
    words = prompt_words(row)
    return " ".join("TOPICWORD" if token.lower() in words else token for token in tokenize(row["text"]))


def report(label: str, dataset: FrozenDataset) -> None:
    sets = tuple(name for name in ("validation", "test", "eval-only") if dataset.paragraphs_for(name))
    result = evaluate(train_tfidf(dataset), dataset, sets, DecisionSettings())
    scores = "  ".join(f"{name} {result.macro_f1[name]:.3f}" for name in sets)
    accused = result.false_accusations["test"]["overall"]["all"]
    print(f"{label:<20} macro-F1 {scores}  test False accusations "
          f"{accused.writer_accused}/{accused.writer_trials} writers")


def main(output_dir: Path) -> None:
    dataset = FrozenDataset.load(output_dir)
    shares = []
    for row in dataset.paragraphs_for("train"):
        tokens = [token.lower() for token in tokenize(row["text"])]
        if tokens:
            words = prompt_words(row)
            shares.append(sum(token in words for token in tokens) / len(tokens))
    print(f"Prompt words are {sum(shares) / len(shares):.1%} of train tokens.")
    report("baseline", dataset)
    paragraphs = tuple(row if row["not_assessed"] else {**row, "text": masked(row)}
                       for row in dataset.paragraphs)
    report("prompt words masked", dataclasses.replace(dataset, paragraphs=paragraphs))


if __name__ == "__main__":
    main(Path(sys.argv[1] if len(sys.argv) > 1 else "artifacts/pilot"))

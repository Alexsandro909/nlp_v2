from collections.abc import Sequence
from typing import Literal

from .corpus import KnownHumanDocument


type Split = Literal["train", "validation", "test"]


def split_essays(documents: Sequence[KnownHumanDocument]) -> dict[tuple[str, str], Split]:
    """Assign each essay to one split in stable corpus and essay ID order."""
    eligible = sorted(
        (doc.metadata["corpus"], doc.metadata["essay_id"])
        for doc in documents
        if doc.metadata["role"] != "eval-only"
    )
    holdout = max(1, len(eligible) // 5)
    splits: dict[tuple[str, str], Split] = dict.fromkeys(eligible, "train")
    if len(eligible) >= 2:
        splits.update(dict.fromkeys(eligible[-holdout:], "test"))
    if len(eligible) >= 3:
        splits.update(dict.fromkeys(eligible[-2 * holdout:-holdout], "validation"))
    for doc in documents:
        if doc.metadata["role"] == "eval-only":
            splits[doc.metadata["corpus"], doc.metadata["essay_id"]] = "test"
    return splits

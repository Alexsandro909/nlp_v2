"""Spliced documents: held-out essays with some Paragraphs replaced by one AI Source (ticket 12).

For every eligible essay this builds one Document with k = 0 (all Human) and, for each AI Source
and each k from 1 to the number of assessed Paragraphs, one Document in which a run of k adjacent
Paragraphs is replaced by that Source's Matched-triplet counterparts. The run starts at a seeded
position. A run, not a scattered set, because pasted AI text tends to arrive as a section, and
neighbour smoothing (ticket 13) is meant to use that clustering.

Every block keeps its ground truth: the Source of the text now in it, or None for a Not-assessed
block, which stays as it was.
"""
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from random import Random
from typing import Literal

from .corpus import DocumentMetadata
from .dataset import FrozenDataset, ParagraphRow
from .generation import AI_SOURCES, AISource, Source
from .splits import EvalSet

type EssayKey = tuple[str, str]
type TrainingSplit = Literal["train", "validation"]


@dataclass(frozen=True)
class SplicedBlock:
    text: str
    truth: Source | None  # None for a Not-assessed block.


@dataclass(frozen=True)
class SplicedDocument:
    document_id: str
    essay: EssayKey
    source: AISource | None  # None when k = 0.
    k: int
    n: int  # Assessed Paragraphs in the Document.
    blocks: tuple[SplicedBlock, ...]
    metadata: DocumentMetadata

    @property
    def paragraphs(self) -> tuple[SplicedBlock, ...]:
        return tuple(block for block in self.blocks if block.truth is not None)

    @property
    def text(self) -> str:
        return "\n\n".join(block.text for block in self.blocks)


def _essay(row: ParagraphRow) -> EssayKey:
    return row["metadata"]["corpus"], row["metadata"]["essay_id"]


def eligible_essays(
    dataset: FrozenDataset, split: EvalSet = "test", exclude: Sequence[EvalSet] = ("unseen-model",),
    *, allow_gaps: bool = False, allow_training: bool = False,
) -> dict[EssayKey, list[ParagraphRow]]:
    """Essays of a split whose every assessed Paragraph has a complete triplet.

    Returns each essay's rows (Human, Not-assessed and both AI counterparts) in document order.
    By default only held-out splits are allowed so evaluation never touches training essays; pass
    `allow_training=True` (or use `build_training_spliced_documents`) when fitting smoothing on
    the training side. Essays touching an excluded slice are left out: the unseen-model slice's
    counterparts come from held-out models, so mixing them in would blur what a Spliced document
    measures.

    With `allow_gaps`, an essay with Incomplete triplets is kept without those Paragraphs. Their
    Human text left the dataset with them, so the Document is the essay minus those Paragraphs.
    Most multi-Paragraph essays have at least one Incomplete triplet.
    """
    if split in ("train", "validation") and not allow_training:
        raise ValueError("Spliced documents are built only from held-out essays.")
    in_split = {row["paragraph_id"] for row in dataset.paragraphs_for(split)}
    excluded = {pid for name in exclude for pid in dataset.test_slices.get(name, ())}
    incomplete = {triplet.rsplit(":", 1)[0] for triplet in dataset.incomplete_triplet_ids}
    rows_by_essay: dict[EssayKey, list[ParagraphRow]] = defaultdict(list)
    for row in dataset.paragraphs:
        rows_by_essay[_essay(row)].append(row)

    eligible = {}
    for essay, rows in rows_by_essay.items():
        assessed = [r for r in rows if not r["not_assessed"]]
        if not assessed or any(r["paragraph_id"] not in in_split or r["paragraph_id"] in excluded for r in assessed):
            continue
        humans = [r for r in rows if r["source"] == "Human"]
        positions = sorted(r["position"] for r in humans)
        if not allow_gaps and (f"{essay[0]}:{essay[1]}" in incomplete
                               or positions != list(range(len(positions)))):
            continue  # A block is missing, so the essay cannot be rebuilt faithfully.
        sources = defaultdict(set)
        for r in assessed:
            sources[r["triplet_id"]].add(r["source"])
        if any(found != {"Human", *AI_SOURCES} for found in sources.values()):
            continue
        eligible[essay] = sorted(rows, key=lambda r: (r["position"], r["source"] != "Human"))
    return eligible


def build_spliced_documents(
    dataset: FrozenDataset, split: EvalSet = "test", *, seed: int = 0,
    exclude: Sequence[EvalSet] = ("unseen-model",), allow_gaps: bool = False,
    allow_training: bool = False,
) -> list[SplicedDocument]:
    documents = []
    essays = eligible_essays(
        dataset, split, exclude, allow_gaps=allow_gaps, allow_training=allow_training,
    )
    for essay, rows in sorted(essays.items()):
        humans = [r for r in rows if r["source"] == "Human"]
        counterparts = {(r["triplet_id"], r["source"]): r["text"] for r in rows if r["source"] != "Human"}
        assessed = [i for i, r in enumerate(humans) if not r["not_assessed"]]
        n = len(assessed)
        metadata = humans[0]["metadata"]
        plans: list[tuple[AISource | None, int]] = [(None, 0)]
        plans += [(source, k) for source in AI_SOURCES for k in range(1, n + 1)]
        for source, k in plans:
            start = Random(f"{seed}:{essay}:{source}:{k}").randrange(n - k + 1)
            replaced = set(assessed[start:start + k])
            blocks = []
            for index, row in enumerate(humans):
                if row["not_assessed"]:
                    blocks.append(SplicedBlock(row["text"], None))
                elif index in replaced:
                    assert source is not None
                    blocks.append(SplicedBlock(counterparts[row["triplet_id"], source], source))
                else:
                    blocks.append(SplicedBlock(row["text"], "Human"))
            documents.append(SplicedDocument(
                f"{essay[0]}:{essay[1]}:{source or 'Human'}:k{k}", essay, source, k, n,
                tuple(blocks), metadata,
            ))
    return documents


def build_training_spliced_documents(
    dataset: FrozenDataset, split: TrainingSplit = "train", *, seed: int = 0,
    allow_gaps: bool = False,
) -> list[SplicedDocument]:
    """Build Spliced documents strictly from the training side (`train` or `validation`)."""
    if split not in ("train", "validation"):
        raise ValueError("Training Spliced documents must come from the 'train' or 'validation' split.")
    return build_spliced_documents(
        dataset, split, seed=seed, exclude=(), allow_gaps=allow_gaps, allow_training=True,
    )

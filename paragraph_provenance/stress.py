"""Stress-test sets: text outside the trained conditions, measured but never trained on (ticket 16).

The polish set asks each AI Source to fix the grammar of held-out Known-human Paragraphs, the way
a student would before handing work in. Stress-test Paragraphs never enter a FrozenDataset:
they are generated and stored apart from it, so `build_dataset` and every trainer, which read only
FrozenDataset splits, cannot see them. `require_held_out` refuses any Paragraph whose essay or
writer is in the dataset, so a stress result never rests on a writer the Scorer trained or was
tuned on.
"""
from collections.abc import Hashable, Iterable, Sequence
from dataclasses import dataclass, replace
from pathlib import Path

from .dataset import DatasetConfig, FrozenDataset, _rejection_reason
from .generation import AI_SOURCES, GenerationRequest, WritingContext
from .generation_config import GenerationConfig
from .text import normalize

POLISH_SET = "polished"


@dataclass(frozen=True)
class StressSource:
    """A held-out Known-human Paragraph to stress-test with."""
    paragraph_id: str
    text: str
    corpus: str
    essay_id: str
    writer: Hashable
    cohort: str  # "L2", "native" or "unknown"


def require_held_out(dataset: FrozenDataset, sources: Iterable[StressSource]) -> None:
    essays = {(r["metadata"]["corpus"], r["metadata"]["essay_id"]) for r in dataset.paragraphs}
    writers = {(r["metadata"]["corpus"], r["metadata"]["writer_id"]) for r in dataset.paragraphs
               if r["metadata"]["writer_id"]}
    for source in sources:
        writer = source.writer if isinstance(source.writer, tuple) else (source.corpus, source.writer)
        if (source.corpus, source.essay_id) in essays or writer in writers:
            raise ValueError(f"Stress-test Paragraph {source.paragraph_id!r} comes from the dataset.")


def polish_requests(config: GenerationConfig, sources: Sequence[StressSource]) -> list[GenerationRequest]:
    """One "polish" request per Paragraph and AI Source, on the ordinary training-model pool.

    The Paragraph rides in the Writing context as its only preceding Paragraph, which is where
    `GenerationConfig.prompt` reads it for the "polish" style. Models and temperatures are
    assigned as for training generation, so the polish set uses the models students would reach.
    """
    requests = []
    for source in sources:
        context = WritingContext(f"stress-{POLISH_SET}:{source.paragraph_id}", None, (source.text,))
        for ai_source in AI_SOURCES:
            request = GenerationRequest(
                context, len(source.text.split()), ai_source, "", "polish", "provider-default",
                f"{context.context_id}:{ai_source}",
            )
            assigned = config.assign(request)
            requests.append(replace(assigned, prompt_style="polish"))
    return requests


def accept_polished(text: str, original: str) -> tuple[str, str]:
    """Normalize a polished Paragraph and apply the meta-text and length rules.

    The overlap rule is off: a grammar fix is meant to keep most of the original wording.
    """
    config = replace(DatasetConfig(Path(".")), overlap_threshold=1.0)
    cleaned = normalize(text)
    return cleaned, _rejection_reason(cleaned, original, len(original.split()), config)

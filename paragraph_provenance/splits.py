from collections import Counter, defaultdict
from collections.abc import Callable, Hashable, Iterable, Sequence
from dataclasses import dataclass
from hashlib import sha256
from random import Random
from typing import Literal
from unicodedata import normalize as unicode_normalize

from .corpus import KnownHumanDocument, document_content_hash
from .text import normalize


type Split = Literal["train", "validation", "test"]
type EvalSlice = Literal["eval-only", "unseen-discipline", "unseen-corpus", "unseen-model"]
type EvalSet = Split | EvalSlice
type EssayKey = tuple[str, str]
SPLITS: tuple[Split, ...] = ("train", "validation", "test")
EVAL_SLICES: tuple[EvalSlice, ...] = ("eval-only", "unseen-corpus", "unseen-discipline", "unseen-model")
SEMESTERS = {"spring": 0, "summer": 1, "fall": 2}


def essay_key(document: KnownHumanDocument) -> EssayKey:
    return document.metadata["corpus"], document.metadata["essay_id"]


@dataclass(frozen=True)
class EssaySplits:
    assignments: dict[EssayKey, Split]
    exclusions: dict[str, dict[str, str]]
    counts: dict[str, dict[Split, int]]
    proportions: dict[str, dict[Split, float]]
    holdouts: dict[EssayKey, tuple[EvalSlice, ...]]

    @property
    def exclusion_counts(self) -> dict[str, dict[str, int]]:
        return {corpus: dict(Counter(reasons.values())) for corpus, reasons in self.exclusions.items()}


def _prompt_text(document: KnownHumanDocument) -> str | None:
    return normalize(document.metadata["prompt"] or "").casefold() or None


def _prompt_key(document: KnownHumanDocument) -> tuple[str, str]:
    if prompt_id := document.metadata["prompt_id"]:
        return "id", prompt_id
    if prompt := _prompt_text(document):
        return "text", prompt
    return "essay", document.metadata["essay_id"]


def _writer_key(document: KnownHumanDocument) -> tuple[str, str] | None:
    writer = document.metadata["writer_id"]
    return (document.metadata["corpus"], writer) if writer else None


def _draft_family(document: KnownHumanDocument, canonical_prompt: EssayKey) -> Hashable | None:
    writer = _writer_key(document)
    prompt = _prompt_key(document)
    if writer and prompt[0] != "essay" and document.metadata.get("draft_version") is not None:
        return writer, canonical_prompt
    return None


def _linked_groups(
    documents: Sequence[KnownHumanDocument],
    keys_for: Callable[[KnownHumanDocument], Iterable[tuple[str, ...]]],
) -> Iterable[list[KnownHumanDocument]]:
    parents = list(range(len(documents)))
    indices: dict[tuple[str, ...], int] = {}

    def root(index: int) -> int:
        while index != parents[index]:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    for index, document in enumerate(documents):
        for key in keys_for(document):
            previous = indices.setdefault(key, index)
            parents[root(index)] = root(previous)

    grouped: dict[int, list[KnownHumanDocument]] = defaultdict(list)
    for index, document in enumerate(documents):
        grouped[root(index)].append(document)
    return grouped.values()


def _prompt_links(document: KnownHumanDocument) -> Iterable[tuple[str, ...]]:
    yield ("local", document.metadata["corpus"], *_prompt_key(document))
    if prompt := _prompt_text(document):
        yield ("shared", prompt)


def _content_links(document: KnownHumanDocument) -> Iterable[tuple[str, ...]]:
    if digest := document_content_hash(document.text):
        yield ("prose", digest)
    # Preserve links between raw copies even if their line breaks classify blocks differently.
    if raw := " ".join(unicode_normalize("NFC", document.text).split()):
        yield ("raw", sha256(raw.encode("utf-8")).hexdigest())


def _predominant_semester(bucket: Sequence[KnownHumanDocument]) -> tuple[str, int]:
    periods = Counter(document.metadata["collection_period"] for document in bucket)
    period = periods.most_common(1)[0][0]
    year, _, term = period.partition("_")
    return year, SEMESTERS.get(term, 0)


def _prompt_assignments(
    documents: Sequence[KnownHumanDocument], forced_test: set[EssayKey], rng: Random,
    canonical_prompts: dict[EssayKey, EssayKey],
) -> dict[EssayKey, Split]:
    by_corpus = defaultdict(list)
    for document in documents:
        by_corpus[document.metadata["corpus"]].append(document)

    assignments: dict[EssayKey, Split] = {}
    for corpus, corpus_documents in by_corpus.items():
        prompts = defaultdict(list)
        for document in corpus_documents:
            key = canonical_prompts[essay_key(document)] if corpus == "PELIC" else _prompt_key(document)
            prompts[key].append(document)
        buckets = list(prompts.values())
        rng.shuffle(buckets)
        semester_order = corpus == "PELIC" and any(
            document.metadata["collection_period"].partition("_")[2] in SEMESTERS
            for document in corpus_documents
        )
        if semester_order:
            buckets.sort(key=_predominant_semester)
        else:
            buckets.sort(key=len, reverse=True)
        targets = dict(zip(SPLITS, (len(corpus_documents) * share for share in (0.7, 0.15, 0.15))))
        counts: Counter[Split] = Counter()
        open_buckets = []
        for documents_in_bucket in buckets:
            bucket = [essay_key(document) for document in documents_in_bucket]
            if forced_test.intersection(bucket):
                assignments.update(dict.fromkeys(bucket, "test"))
                counts["test"] += len(bucket)
            else:
                open_buckets.append(bucket)

        # Leave a prompt for each split when the corpus has enough prompts.
        active_splits = SPLITS if len(buckets) >= 3 else ("train", "test")[:len(buckets)]
        for index, bucket in enumerate(open_buckets):
            empty = [split for split in active_splits if counts[split] == 0]
            choices = empty if len(open_buckets) - index <= len(empty) else active_splits
            if semester_order:
                split = next((s for s in choices if counts[s] < targets[s]), choices[-1])
            else:
                split = max(choices, key=lambda candidate: targets[candidate] - counts[candidate])
            assignments.update(dict.fromkeys(bucket, split))
            counts[split] += len(bucket)
    return assignments


def split_essays(
    documents: Sequence[KnownHumanDocument],
    *,
    seed: int = 0,
    held_out_corpus: str | None = None,
    held_out_discipline: str | None = None,
) -> EssaySplits:
    """Assign prompts, then remove records whose links would cross splits."""
    rng = Random(seed)
    documents = sorted(documents, key=essay_key)
    exclusions: dict[str, dict[str, str]] = {}

    def exclude(key: EssayKey, reason: str) -> None:
        corpus, essay = key
        exclusions.setdefault(corpus, {})[essay] = reason

    for document in documents:
        metadata = document.metadata
        if metadata["corpus"] == "PERSUADE" and metadata.get("ell_status") is None:
            exclude(essay_key(document), "unknown-ell-status")
    eligible = [
        document for document in documents
        if essay_key(document)[1] not in exclusions.get(document.metadata["corpus"], {})
    ]
    holdouts: dict[EssayKey, tuple[EvalSlice, ...]] = {}
    for document in eligible:
        metadata = document.metadata
        slices: list[EvalSlice] = []
        if metadata["role"] == "eval-only":
            slices.append("eval-only")
        if metadata["corpus"] == held_out_corpus:
            slices.append("unseen-corpus")
        if held_out_discipline is not None and metadata.get("discipline") == held_out_discipline:
            slices.append("unseen-discipline")
        if slices:
            holdouts[essay_key(document)] = tuple(slices)
    forced_test = set(holdouts)
    prompt_groups = list(_linked_groups(eligible, _prompt_links))
    canonical_prompts = {
        essay_key(document): essay_key(group[0])
        for group in prompt_groups for document in group
    }
    assignments = _prompt_assignments(eligible, forced_test, rng, canonical_prompts)

    def groups(group_key: Callable[[KnownHumanDocument], Hashable | None]):
        grouped: dict[Hashable, list[KnownHumanDocument]] = defaultdict(list)
        for document in eligible:
            if essay_key(document) in assignments and (key := group_key(document)) is not None:
                grouped[key].append(document)
        return grouped.values()

    def discard(document: KnownHumanDocument, reason: str) -> None:
        key = essay_key(document)
        exclude(key, reason)
        del assignments[key]

    def trim_bridges(group: list[KnownHumanDocument], reason: str) -> None:
        keys = [essay_key(document) for document in group]
        votes = Counter(assignments[key] for key in keys)
        if len(votes) <= 1:
            return
        split = "test" if forced_test.intersection(keys) else rng.choice(sorted(
            candidate for candidate, votes_for_split in votes.items()
            if votes_for_split == max(votes.values())
        ))
        for document in group:
            if assignments[essay_key(document)] != split:
                discard(document, reason)

    for group in groups(lambda document: _draft_family(document, canonical_prompts[essay_key(document)])):
        final = max(group, key=lambda document: document.metadata["draft_version"] or 0)
        if (final.metadata["draft_version"] or 0) > 1:
            for document in group:
                if document is not final:
                    discard(document, "superseded-draft")
    for group in prompt_groups:
        trim_bridges([document for document in group if essay_key(document) in assignments],
                     "bridging-prompt")
    for group in groups(_writer_key):
        trim_bridges(group, "bridging-writer")

    retained_documents = [document for document in eligible if essay_key(document) in assignments]
    for group in _linked_groups(retained_documents, _content_links):
        if len({document.metadata["corpus"] for document in group}) > 1:
            # Retain an evaluation-only copy first, otherwise prefer ELLIPSE's dedicated L2 cohort.
            retained = min(group, key=lambda document: (
                essay_key(document) not in forced_test,
                document.metadata["role"] != "eval-only",
                document.metadata["corpus"] != "ELLIPSE",
                essay_key(document),
            ))
            for document in group:
                if document is not retained:
                    reason = (
                        "duplicate" if assignments[essay_key(document)] == assignments[essay_key(retained)]
                        else "bridging-duplicate"
                    )
                    discard(document, reason)
        else:
            trim_bridges(group, "bridging-duplicate")

    counts: dict[str, Counter[Split]] = {document.metadata["corpus"]: Counter() for document in documents}
    for (corpus, _), split in assignments.items():
        counts[corpus][split] += 1
    proportions = {
        corpus: {split: count[split] / count.total() if count else 0.0 for split in SPLITS}
        for corpus, count in counts.items()
    }
    retained_holdouts = {
        key: slices for key, slices in holdouts.items() if key in assignments
    }
    selected_slices = {name for names in retained_holdouts.values() for name in names}
    if held_out_corpus is not None and "unseen-corpus" not in selected_slices:
        raise ValueError(f"Held-out corpus {held_out_corpus!r} has no retained essays.")
    if held_out_discipline is not None and "unseen-discipline" not in selected_slices:
        raise ValueError(f"Held-out discipline {held_out_discipline!r} has no retained essays.")
    split_counts = {corpus: {split: count[split] for split in SPLITS}
                    for corpus, count in counts.items()}
    return EssaySplits(assignments, exclusions, split_counts, proportions, retained_holdouts)

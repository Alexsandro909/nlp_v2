import hashlib
import json
import os
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any, NotRequired, TypedDict

from .corpus import DocumentMetadata, KnownHumanDocument
from .generation import (
    AI_SOURCES, AISource, GeneratedText, GenerationFailure, GenerationRequest,
    Generator, PromptStyle, Source, Temperature, WritingContext,
)
from .splits import EvalSet, EvalSlice, SPLITS, Split, essay_key, split_essays
from .text import normalize, segment


class ParagraphRow(TypedDict):
    paragraph_id: str
    text: str
    source: Source
    not_assessed: bool
    metadata: DocumentMetadata
    position: int
    triplet_id: str | None


class GenerationEntry(TypedDict):
    request_id: str
    writing_context_id: str
    source: AISource
    model: str
    prompt_style: PromptStyle
    temperature: Temperature
    date: str
    cost_usd: NotRequired[float | None]
    accepted: bool
    reason: str


@dataclass(frozen=True)
class DatasetConfig:
    output_dir: Path
    claude_model: str = "scripted-claude"
    chatgpt_model: str = "scripted-chatgpt"
    prompt_style: PromptStyle = "plain"
    temperature: float = 0.0
    split_seed: int = 0


@dataclass(frozen=True)
class FrozenDataset:
    input_hash: str
    paragraphs: tuple[ParagraphRow, ...]
    generation_manifest: tuple[GenerationEntry, ...]
    rejection_audit: tuple[GenerationEntry, ...]
    split_manifest: dict[str, Split]
    generation_config: dict[str, Any] | None = None
    split_exclusions: dict[str, dict[str, str]] = field(default_factory=dict)
    split_exclusion_counts: dict[str, dict[str, int]] = field(default_factory=dict)
    split_proportions: dict[str, dict[Split, float]] = field(default_factory=dict)
    test_slices: dict[EvalSlice, tuple[str, ...]] = field(default_factory=dict)

    def paragraphs_for(self, split: EvalSet) -> tuple[ParagraphRow, ...]:
        if split in SPLITS:
            members = {paragraph_id for paragraph_id, assigned in self.split_manifest.items()
                       if assigned == split}
        else:
            members = set(self.test_slices.get(split, ()))
        return tuple(
            row for row in self.paragraphs
            if not row["not_assessed"] and row["paragraph_id"] in members
        )

    @classmethod
    def load(cls, output_dir: Path) -> "FrozenDataset":
        payload = json.loads((output_dir / "dataset.json").read_text(encoding="utf-8"))
        return cls(
            input_hash=payload["input_hash"],
            paragraphs=tuple(payload["paragraphs"]),
            generation_manifest=tuple(payload["generation_manifest"]),
            rejection_audit=tuple(payload["rejection_audit"]),
            split_manifest=payload["split_manifest"],
            generation_config=payload.get("generation_config"),
            split_exclusions=payload.get("split_exclusions", {}),
            split_exclusion_counts=payload.get("split_exclusion_counts", {}),
            split_proportions=payload.get("split_proportions", {}),
            test_slices={name: tuple(ids) for name, ids in payload.get("test_slices", {}).items()},
        )


def _paragraphs_and_requests(
    documents: Sequence[KnownHumanDocument], config: DatasetConfig
) -> tuple[list[ParagraphRow], list[GenerationRequest]]:
    paragraphs = []
    requests = []
    models = {"Claude": config.claude_model, "ChatGPT": config.chatgpt_model}
    for doc in documents:
        preceding = []
        for position, block in enumerate(segment(doc.text)):
            metadata = doc.metadata
            context_id = f"{metadata['corpus']}:{metadata['essay_id']}:{position}"
            text = block.text if block.not_assessed else normalize(block.text)
            paragraphs.append(ParagraphRow(
                paragraph_id=f"{context_id}:Human",
                text=text,
                source="Human",
                not_assessed=block.not_assessed,
                metadata=metadata,
                position=position,
                triplet_id=None if block.not_assessed else context_id,
            ))
            if block.not_assessed:
                continue
            context = WritingContext(context_id, metadata["prompt"], tuple(preceding))
            for source in AI_SOURCES:
                requests.append(GenerationRequest(
                    context, len(text.split()), source, models[source],
                    config.prompt_style, config.temperature, f"{context_id}:{source}",
                ))
            preceding.append(text)
    return paragraphs, requests


def _generate(
    generator: Generator, requests: Sequence[GenerationRequest]
) -> dict[str, GeneratedText]:
    if not requests:
        return {}

    outcomes = generator.generate(requests)
    if not isinstance(outcomes, Mapping):
        raise TypeError("Generator must return a mapping from request IDs to outcomes.")
    if outcomes.keys() != {request.request_id for request in requests}:
        raise ValueError("Generator must return exactly one outcome per request ID.")

    generated = {}
    failed_ids = []
    for request in requests:
        request_id = request.request_id
        outcome = outcomes[request_id]
        if isinstance(outcome, GeneratedText):
            generated[request_id] = outcome
        elif isinstance(outcome, GenerationFailure):
            failed_ids.append(request_id)
        else:
            raise TypeError(
                f"Generator outcome for {request_id!r} must be GeneratedText or "
                f"GenerationFailure, got {type(outcome).__name__}."
            )
    if failed_ids:
        raise RuntimeError(
            f"Generation failed for request IDs: {', '.join(failed_ids)}. "
            "Retry with the same output directory."
        )
    return generated


def build_dataset(
    corpora: Iterable[Iterable[KnownHumanDocument]], generator: Generator, config: DatasetConfig
) -> FrozenDataset:
    """Build or reuse the frozen dataset at config.output_dir."""
    documents = sorted((doc for corpus in corpora for doc in corpus), key=essay_key)
    essay_ids = {essay_key(doc) for doc in documents}
    if len(essay_ids) != len(documents):
        raise ValueError("Each (corpus, essay ID) must identify a single Document.")

    settings = asdict(config)
    del settings["output_dir"]
    get_fingerprint = getattr(generator, "fingerprint", None)
    generation_config = get_fingerprint() if callable(get_fingerprint) else None
    if generation_config is not None:
        settings["generation"] = generation_config
    fingerprint = json.dumps([settings, [asdict(doc) for doc in documents]], sort_keys=True)
    input_hash = hashlib.sha256(fingerprint.encode("utf-8")).hexdigest()
    path = config.output_dir / "dataset.json"
    if path.exists():
        return _load_matching(config.output_dir, input_hash)

    essay_splits = split_essays(documents, seed=config.split_seed)
    retained = [doc for doc in documents if essay_key(doc) in essay_splits.assignments]
    paragraphs, requests = _paragraphs_and_requests(retained, config)
    prepare_requests = getattr(generator, "prepare_requests", None)
    if callable(prepare_requests):
        requests = list(prepare_requests(requests))
    outcomes = _generate(generator, requests)

    manifest = []
    counterparts: dict[str, list[tuple[GenerationRequest, str]]] = {}
    for request in requests:
        outcome = outcomes[request.request_id]
        context_id = request.writing_context.context_id
        counterparts.setdefault(context_id, []).append((request, normalize(outcome.text)))
        manifest.append(GenerationEntry(
            request_id=request.request_id,
            writing_context_id=context_id,
            source=request.source,
            model=request.model,
            prompt_style=request.prompt_style,
            temperature=request.temperature,
            date=outcome.date,
            cost_usd=outcome.cost_usd,
            accepted=True,
            reason="accepted",
        ))

    rows = []
    for paragraph in paragraphs:
        triplet_id = paragraph["triplet_id"]
        rows.append(paragraph)
        for request, text in counterparts.get(triplet_id or "", []):
            counterpart = paragraph.copy()
            counterpart["paragraph_id"] = request.request_id
            counterpart["text"] = text
            counterpart["source"] = request.source
            rows.append(counterpart)

    dataset = FrozenDataset(
        input_hash=input_hash,
        generation_config=generation_config,
        paragraphs=tuple(rows),
        generation_manifest=tuple(manifest),
        rejection_audit=tuple(entry for entry in manifest if not entry["accepted"]),
        split_manifest={
            row["paragraph_id"]: essay_splits.assignments[
                row["metadata"]["corpus"], row["metadata"]["essay_id"]
            ]
            for row in rows
        },
        split_exclusions=essay_splits.exclusions,
        split_exclusion_counts=essay_splits.exclusion_counts,
        split_proportions=essay_splits.proportions,
        test_slices={"eval-only": tuple(
            row["paragraph_id"] for row in rows if row["metadata"]["role"] == "eval-only"
        )},
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as file:
        temporary = Path(file.name)
        try:
            json.dump(asdict(dataset), file, indent=2, ensure_ascii=False)
            file.write("\n")
            file.close()
            os.link(temporary, path)  # Publish atomically without replacing an existing freeze.
        except FileExistsError:
            return _load_matching(config.output_dir, input_hash)
        finally:
            file.close()
            temporary.unlink()
    return dataset


def _load_matching(output_dir: Path, input_hash: str) -> FrozenDataset:
    dataset = FrozenDataset.load(output_dir)
    if dataset.input_hash != input_hash:
        raise ValueError("Dataset inputs changed. Choose a new output directory.")
    return dataset

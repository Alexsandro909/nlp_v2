import hashlib
import json
import os
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from random import Random
from tempfile import NamedTemporaryFile
from typing import Any, NotRequired, TypedDict

from .corpus import DocumentMetadata, KnownHumanDocument
from .generation import (
    AI_SOURCES, AISource, GeneratedText, GenerationFailure, GenerationRequest,
    Generator, PromptStyle, Source, Temperature, WritingContext,
)
from .splits import EvalSet, EvalSlice, Split, essay_key, split_essays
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
    length_tolerance: float = 0.3
    overlap_ngram_size: int = 3
    overlap_threshold: float = 0.8
    meta_text_patterns: tuple[str, ...] = (
        r"(?i)^\s*(?:sure[!.](?=\s|$)|sure,\s+here\b|sure thing\b|certainly[!,.:])",
        r"(?i)^\s*as an ai\b",
        r"(?i)^\s*here(?:['\u2019]s| is) (?:(?:the|a|your) )?(?:next )?(?:paragraph|continuation)\s*:",
        r"(?is)(?:^|[.!?]\s+|\n\s*)let me know if\b[^\n]*\s*$",
    )
    incomplete_triplet_rule: str = "exclude"
    split_seed: int = 0
    held_out_corpus: str | None = None
    held_out_discipline: str | None = None
    held_out_model_triplets: int = 33
    held_out_claude_model: str = "scripted-claude-held-out"
    held_out_chatgpt_model: str = "scripted-chatgpt-held-out"


@dataclass(frozen=True)
class FrozenDataset:
    input_hash: str
    paragraphs: tuple[ParagraphRow, ...]
    generation_manifest: tuple[GenerationEntry, ...]
    rejection_audit: tuple[GenerationEntry, ...]
    split_manifest: dict[str, Split]
    config: dict
    rejection_counts: dict[str, int]
    incomplete_triplet_count: int
    incomplete_triplet_ids: tuple[str, ...]
    generation_config: dict[str, Any] | None = None
    split_exclusions: dict[str, dict[str, str]] = field(default_factory=dict)
    split_exclusion_counts: dict[str, dict[str, int]] = field(default_factory=dict)
    split_proportions: dict[str, dict[Split, float]] = field(default_factory=dict)
    test_slices: dict[EvalSlice, tuple[str, ...]] = field(default_factory=dict)

    def paragraphs_for(self, split: EvalSet) -> tuple[ParagraphRow, ...]:
        if split == "train" or split == "validation" or split == "test":
            return tuple(
                row for row in self.paragraphs
                if not row["not_assessed"] and self.split_manifest[row["paragraph_id"]] == split
            )
        members = set(self.test_slices.get(split, ()))
        return tuple(
            row for row in self.paragraphs
            if not row["not_assessed"] and row["paragraph_id"] in members
        )

    @classmethod
    def load(cls, output_dir: Path) -> "FrozenDataset":
        payload = json.loads((output_dir / "dataset.json").read_text(encoding="utf-8"))
        if "config" not in payload:
            raise ValueError("Incompatible freeze: dataset inputs changed. Choose a new output directory.")
        return cls(
            input_hash=payload["input_hash"],
            paragraphs=tuple(payload["paragraphs"]),
            generation_manifest=tuple(payload["generation_manifest"]),
            rejection_audit=tuple(payload["rejection_audit"]),
            split_manifest=payload["split_manifest"],
            config=payload["config"],
            rejection_counts=payload["rejection_counts"],
            incomplete_triplet_count=payload["incomplete_triplet_count"],
            incomplete_triplet_ids=tuple(payload["incomplete_triplet_ids"]),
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


def _prepare_split_requests(
    generator: Generator, requests: Sequence[GenerationRequest], unseen_model_contexts: set[str],
    config: DatasetConfig,
) -> list[GenerationRequest]:
    prepare = getattr(generator, "prepare_requests", None)
    assign = getattr(generator, "assign", None)
    prepared = list(prepare(requests) if callable(prepare) else requests)
    held_out_models = {"Claude": config.held_out_claude_model, "ChatGPT": config.held_out_chatgpt_model}
    ordinary_models: set[str] = set()
    test_models: set[str] = set()
    for index, request in enumerate(prepared):
        if request.writing_context.context_id in unseen_model_contexts:
            held_out = (
                assign(request, held_out=True) if callable(assign)
                else replace(request, model=held_out_models[request.source])
            )
            prepared[index] = held_out
            test_models.add(held_out.model)
        else:
            ordinary_models.add(request.model)
    if test_models & ordinary_models:
        raise ValueError("Held-out models must differ from other generation models.")
    return prepared


def _test_slices(
    rows: Sequence[ParagraphRow], config: DatasetConfig, unseen_model_contexts: set[str],
) -> dict[EvalSlice, tuple[str, ...]]:
    return {
        "eval-only": tuple(
            row["paragraph_id"] for row in rows if row["metadata"]["role"] == "eval-only"
        ),
        "unseen-corpus": tuple(
            row["paragraph_id"] for row in rows if row["metadata"]["corpus"] == config.held_out_corpus
        ),
        "unseen-discipline": tuple(
            row["paragraph_id"] for row in rows if config.held_out_discipline is not None
            and row["metadata"]["discipline"] == config.held_out_discipline
        ),
        "unseen-model": tuple(
            row["paragraph_id"] for row in rows if row["triplet_id"] in unseen_model_contexts
        ),
    }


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
    settings = json.loads(json.dumps(settings))
    fingerprint = json.dumps([settings, [asdict(doc) for doc in documents]], sort_keys=True)
    input_hash = hashlib.sha256(fingerprint.encode("utf-8")).hexdigest()
    path = config.output_dir / "dataset.json"
    if path.exists():
        return _load_matching(config.output_dir, input_hash)

    if config.incomplete_triplet_rule != "exclude" or not 0 <= config.length_tolerance <= 1 or not 0 <= config.overlap_threshold <= 1 or config.overlap_ngram_size < 1:
        raise ValueError("Invalid rejection configuration.")
    if config.held_out_model_triplets < 0:
        raise ValueError("Held-out model triplet count must be nonnegative.")
    essay_splits = split_essays(
        documents, seed=config.split_seed, held_out_corpus=config.held_out_corpus,
        held_out_discipline=config.held_out_discipline,
    )
    retained = [doc for doc in documents if essay_key(doc) in essay_splits.assignments]
    paragraphs, requests = _paragraphs_and_requests(retained, config)
    model_candidates = [
        row["triplet_id"] for row in paragraphs
        if row["triplet_id"] is not None
        and essay_splits.assignments[row["metadata"]["corpus"], row["metadata"]["essay_id"]] == "test"
        and row["metadata"]["role"] != "eval-only"
        and row["metadata"]["corpus"] != config.held_out_corpus
        and (config.held_out_discipline is None
             or row["metadata"]["discipline"] != config.held_out_discipline)
    ]
    unseen_model_contexts = set(Random(config.split_seed).sample(
        model_candidates, min(config.held_out_model_triplets, len(model_candidates)),
    ))
    requests = _prepare_split_requests(generator, requests, unseen_model_contexts, config)
    outcomes = _generate(generator, requests)

    human = {p["triplet_id"]: p["text"] for p in paragraphs if p["triplet_id"]}
    manifest = []
    counterparts: dict[str, list[tuple[GenerationRequest, str]]] = {}
    for request in requests:
        outcome = outcomes[request.request_id]
        context_id = request.writing_context.context_id
        text = normalize(outcome.text)
        reason = _rejection_reason(outcome.text, text, human[context_id], request.target_length, config)
        if reason == "accepted":
            counterparts.setdefault(context_id, []).append((request, text))
        manifest.append(GenerationEntry(
            request_id=request.request_id,
            writing_context_id=context_id,
            source=request.source,
            model=request.model,
            prompt_style=request.prompt_style,
            temperature=request.temperature,
            date=outcome.date,
            cost_usd=outcome.cost_usd,
            accepted=reason == "accepted",
            reason=reason,
        ))

    rows = []
    for paragraph in paragraphs:
        triplet_id = paragraph["triplet_id"]
        if triplet_id is not None and len(counterparts.get(triplet_id, [])) != len(AI_SOURCES):
            continue
        rows.append(paragraph)
        for request, text in counterparts.get(triplet_id or "", []):
            counterpart = paragraph.copy()
            counterpart["paragraph_id"] = request.request_id
            counterpart["text"] = text
            counterpart["source"] = request.source
            rows.append(counterpart)

    dataset = FrozenDataset(
        input_hash=input_hash,
        config=settings,
        rejection_counts={reason: sum(e["reason"] == reason for e in manifest) for reason in ("meta_text", "length", "overlap")},
        incomplete_triplet_count=sum(len(counterparts.get(t, [])) != len(AI_SOURCES) for t in human),
        incomplete_triplet_ids=tuple(t for t in human if len(counterparts.get(t, [])) != len(AI_SOURCES)),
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
        test_slices=_test_slices(rows, config, unseen_model_contexts),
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


def _rejection_reason(raw: str, text: str, human: str, target: int, config: DatasetConfig) -> str:
    detection_text = raw.lstrip(" \t\r\n*_#>")
    if any(re.search(pattern, detection_text) for pattern in config.meta_text_patterns):
        return "meta_text"
    length = len(text.split())
    if abs(length - target) > target * config.length_tolerance + 1e-9:
        return "length"
    generated_words = re.findall(r"\w+", text.casefold())
    original_words = re.findall(r"\w+", human.casefold())
    n = min(config.overlap_ngram_size, len(generated_words), len(original_words))
    def ngrams(words: list[str]) -> set[tuple[str, ...]]:
        return {tuple(words[i:i + n]) for i in range(len(words) - n + 1)} if n else set()
    generated, original = ngrams(generated_words), ngrams(original_words)
    if generated and len(generated & original) / len(generated) > config.overlap_threshold:
        return "overlap"
    return "accepted"


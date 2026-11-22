import hashlib
import json
import math
import os
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from random import Random
from statistics import pstdev
from tempfile import NamedTemporaryFile
from typing import Any, NotRequired, TypedDict

from .corpus import DocumentMetadata, KnownHumanDocument
from .generation import (
    AI_SOURCES, AISource, GeneratedText, GenerationFailure, GenerationRequest,
    Generator, PromptStyle, Source, Temperature, WritingContext,
)
from .splits import EssayKey, EvalSet, EvalSlice, Split, essay_key, split_essays
from .text import (
    PREPROCESSING_VERSION, has_word, normalize, prepare_blocks, register_features, sentence_lengths,
)


class ParagraphRow(TypedDict):
    paragraph_id: str
    text: str
    source: Source
    not_assessed: bool
    metadata: DocumentMetadata
    position: int
    triplet_id: str | None
    kind: NotRequired[str]


# A template slot the model left for the student to fill, such as "[Your Name]" (ticket 28).
_PLACEHOLDER = r"\[(?:your|insert|enter|name|student|signature|recipient)\b[^\[\]\n]{0,40}\]"
_CLOSING = (r"sincerely|(?:best|kind|warm) regards|regards|best wishes|respectfully|thank you|thanks"
            r"|yours (?:truly|sincerely|faithfully)")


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
    trimmed_sign_off: NotRequired[bool]
    # Best-of-n selection (ticket 31): which candidate this is, and for one that passed the
    # rejection rules, its register distance from the Human Paragraph.
    candidate: NotRequired[int]
    register_distance: NotRequired[float]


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
        rf"(?i){_PLACEHOLDER}",
    )
    # Human letters put the sign-off on its own line, so it never joins a Paragraph. A generated
    # Paragraph ending "Sincerely, [Your Name]" is trimmed to match, not rejected (ticket 28).
    sign_off_pattern: str = rf"(?i)\s*(?:\b(?:{_CLOSING})\b[,.:!]?\s*)?{_PLACEHOLDER}\s*$"
    incomplete_triplet_rule: str = "exclude"
    # Identical requests per counterpart. Of those passing the rejection rules, the one whose
    # register features are closest to the Human Paragraph is kept (ticket 31).
    candidates_per_request: int = 1
    split_seed: int = 0
    held_out_corpus: str | None = None
    held_out_discipline: str | None = None
    held_out_model_triplets: int = 0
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
    split_counts: dict[str, dict[Split, int]] = field(default_factory=dict)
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
            split_counts=payload.get("split_counts", {}),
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
        for position, (block, text) in enumerate(prepare_blocks(doc.text)):
            metadata = doc.metadata
            context_id = f"{metadata['corpus']}:{metadata['essay_id']}:{position}"
            paragraphs.append(ParagraphRow(
                paragraph_id=f"{context_id}:Human",
                text=text,
                source="Human",
                not_assessed=block.not_assessed,
                metadata=metadata,
                position=position,
                triplet_id=None if block.not_assessed else context_id,
                kind=block.kind,
            ))
            if block.not_assessed:
                continue
            prompt = metadata["prompt"]
            context = WritingContext(
                context_id, normalize(prompt) if prompt else None, tuple(preceding),
                metadata.get("proficiency"),
            )
            for source in AI_SOURCES:
                # Candidates share the request ID until finalized, so they get the same model,
                # Prompt style and temperature; only the candidate index tells them apart.
                for candidate in range(config.candidates_per_request):
                    requests.append(GenerationRequest(
                        context, len(text.split()), source, models[source],
                        config.prompt_style, config.temperature, f"{context_id}:{source}",
                        sentence_lengths(text), candidate,
                    ))
            preceding.append(text)
    return paragraphs, requests


def _generate(
    generator: Generator, requests: Sequence[GenerationRequest]
) -> dict[str, GeneratedText | GenerationFailure]:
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
            if outcome.retryable:
                failed_ids.append(request_id)
            else:
                generated[request_id] = outcome  # Final: its triplet becomes incomplete.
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
    held_out_models: Mapping[AISource, str], reserved_models: set[str],
) -> list[GenerationRequest]:
    prepare = getattr(generator, "prepare_requests", None)
    assign = getattr(generator, "assign", None)
    finalized = []
    payload_fingerprint = getattr(generator, "request_fingerprint", None)
    ordinary_models: set[str] = set()
    for request in requests:
        held_out = request.writing_context.context_id in unseen_model_contexts
        if callable(assign):
            request = assign(request, held_out=held_out)
        elif held_out:
            request = replace(request, model=held_out_models[request.source])
        if held_out:
            reserved_models.add(request.model)
        else:
            ordinary_models.add(request.model)
        fields = asdict(request)
        del fields["request_id"]
        payload = payload_fingerprint(request) if callable(payload_fingerprint) else None
        fingerprint = json.dumps([fields, payload], sort_keys=True).encode("utf-8")
        digest = hashlib.sha256(fingerprint).hexdigest()[:16]
        finalized.append(replace(request, request_id=f"{request.request_id}:{digest}"))
    if overlap := sorted(ordinary_models & reserved_models):
        raise ValueError(f"Held-out model {overlap[0]!r} cannot be assigned to ordinary generation.")
    if not callable(prepare):
        return finalized
    prepared = list(prepare(tuple(finalized)))
    if len(prepared) != len(finalized) or set(prepared) != set(finalized):
        raise ValueError("prepare_requests must preserve finalized requests. Use assign to set generation fields.")
    return prepared


def _test_slices(
    rows: Sequence[ParagraphRow], holdouts: Mapping[EssayKey, tuple[EvalSlice, ...]],
    unseen_model_contexts: set[str],
) -> dict[EvalSlice, tuple[str, ...]]:
    members: dict[EvalSlice, list[str]] = {
        "eval-only": [], "unseen-corpus": [], "unseen-discipline": [], "unseen-model": [],
    }
    for row in rows:
        if row["not_assessed"]:
            continue
        metadata = row["metadata"]
        for name in holdouts.get((metadata["corpus"], metadata["essay_id"]), ()):
            members[name].append(row["paragraph_id"])
        if row["triplet_id"] is not None and row["triplet_id"] in unseen_model_contexts:
            members["unseen-model"].append(row["paragraph_id"])
    return {name: tuple(ids) for name, ids in members.items() if ids}


def build_dataset(
    corpora: Iterable[Iterable[KnownHumanDocument]], generator: Generator, config: DatasetConfig,
    *, required_eval_sets: Sequence[EvalSet] = (),
) -> FrozenDataset:
    """Build or reuse a dataset, checking required candidates before generation."""
    documents = sorted((doc for corpus in corpora for doc in corpus), key=essay_key)
    essay_ids = {essay_key(doc) for doc in documents}
    if len(essay_ids) != len(documents):
        raise ValueError("Each (corpus, essay ID) must identify a single Document.")

    settings = asdict(config)
    del settings["output_dir"]
    if config.candidates_per_request == 1:
        del settings["candidates_per_request"]  # Keeps freezes from before ticket 31 loadable.
    get_fingerprint = getattr(generator, "fingerprint", None)
    generation_config = get_fingerprint() if callable(get_fingerprint) else None
    if generation_config is not None:
        settings["generation"] = generation_config
    settings = json.loads(json.dumps(settings))
    fingerprint = json.dumps(
        [PREPROCESSING_VERSION, "normalized-split-keys", settings, [asdict(doc) for doc in documents]],
        sort_keys=True,
    )
    input_hash = hashlib.sha256(fingerprint.encode("utf-8")).hexdigest()
    path = config.output_dir / "dataset.json"
    if path.exists():
        dataset = _load_matching(config.output_dir, input_hash)
        _require_eval_sets(required_eval_sets, {name for name in required_eval_sets if dataset.paragraphs_for(name)})
        return dataset

    if config.incomplete_triplet_rule != "exclude" or not 0 <= config.length_tolerance <= 1 or not 0 <= config.overlap_threshold <= 1 or config.overlap_ngram_size < 1 or config.candidates_per_request < 1:
        raise ValueError("Invalid rejection configuration.")
    model_count = config.held_out_model_triplets
    if model_count < 0:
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
        and (row["metadata"]["corpus"], row["metadata"]["essay_id"]) not in essay_splits.holdouts
    ]
    if model_count and not model_candidates:
        raise ValueError("Requested unseen-model holdout has no eligible test triplets.")
    unseen_model_contexts = set(Random(config.split_seed).sample(
        model_candidates, min(model_count, len(model_candidates)),
    ))
    requested_slices: tuple[tuple[EvalSlice, object], ...] = (
        ("unseen-corpus", config.held_out_corpus),
        ("unseen-discipline", config.held_out_discipline),
        ("unseen-model", model_count),
    )
    candidate_sets: set[EvalSet] = set(_test_slices(paragraphs, essay_splits.holdouts, unseen_model_contexts))
    candidate_sets.update(
        essay_splits.assignments[row["metadata"]["corpus"], row["metadata"]["essay_id"]]
        for row in paragraphs if not row["not_assessed"]
    )
    _require_eval_sets((*required_eval_sets, *(name for name, enabled in requested_slices if enabled)),
                       candidate_sets)
    held_out_models: dict[AISource, str] = {
        "Claude": config.held_out_claude_model, "ChatGPT": config.held_out_chatgpt_model,
    }
    reserved_models = set(held_out_models.values()) | set(getattr(generator, "held_out_models", ()))
    requests = _prepare_split_requests(generator, requests, unseen_model_contexts,
                                       held_out_models, reserved_models)
    outcomes = _generate(generator, requests)

    human = {p["triplet_id"]: p["text"] for p in paragraphs if p["triplet_id"]}
    best_of_n = config.candidates_per_request > 1
    distance = _register_distance(human.values())
    manifest = []
    selected: dict[tuple[str, AISource], tuple[float, int]] = {}
    checked: list[tuple[GenerationRequest, str, str, float | None]] = []
    for request in requests:
        outcome = outcomes[request.request_id]
        context_id = request.writing_context.context_id
        trimmed = False
        if isinstance(outcome, GenerationFailure):
            text, reason = "", "generation_failed"
        else:
            raw = re.sub(config.sign_off_pattern, "", outcome.text)
            trimmed = raw != outcome.text
            text = normalize(raw)
            reason = _rejection_reason(text, human[context_id], request.target_length, config)
        score = distance(text, human[context_id]) if best_of_n and reason == "accepted" else None
        if score is not None:
            key = (context_id, request.source)
            # Closest register wins; the lower candidate index breaks ties.
            selected[key] = min(selected.get(key, (score, len(checked))), (score, len(checked)))
        checked.append((request, text, reason, score))
        entry = GenerationEntry(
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
            trimmed_sign_off=trimmed,
        )
        if best_of_n:
            entry["candidate"] = request.candidate
            if score is not None:
                entry["register_distance"] = score
        manifest.append(entry)

    kept = {index for _, index in selected.values()}
    counterparts: dict[str, list[tuple[GenerationRequest, str]]] = {}
    for index, (request, text, reason, _) in enumerate(checked):
        if reason != "accepted":
            continue
        if best_of_n and index not in kept:
            # Passed every rule but another candidate was closer; not a rejection.
            manifest[index]["accepted"] = False
            manifest[index]["reason"] = "not_selected"
            continue
        counterparts.setdefault(request.writing_context.context_id, []).append((request, text))

    rows = []
    for paragraph in paragraphs:
        triplet_id = paragraph["triplet_id"]
        if triplet_id is not None and len(counterparts.get(triplet_id, [])) != len(AI_SOURCES):
            continue
        rows.append(paragraph)
        for request, text in counterparts.get(triplet_id or "", []):
            counterpart = paragraph.copy()
            counterpart["paragraph_id"] = f"{triplet_id}:{request.source}"
            counterpart["text"] = text
            counterpart["source"] = request.source
            rows.append(counterpart)

    test_slices = _test_slices(rows, essay_splits.holdouts, unseen_model_contexts)
    for name, requested in requested_slices:
        if requested and name not in test_slices:
            raise ValueError(f"Requested {name} holdout has no complete assessed triplets.")
    context_splits = {
        row["triplet_id"]: essay_splits.assignments[row["metadata"]["corpus"], row["metadata"]["essay_id"]]
        for row in paragraphs if row["triplet_id"] is not None
    }
    if any(entry["model"] in reserved_models and context_splits[entry["writing_context_id"]] != "test"
           for entry in manifest):
        raise ValueError("Held-out models cannot appear in train or validation.")

    dataset = FrozenDataset(
        input_hash=input_hash,
        config=settings,
        rejection_counts={reason: sum(e["reason"] == reason for e in manifest) for reason in ("meta_text", "length", "overlap", "generation_failed")},
        incomplete_triplet_count=sum(len(counterparts.get(t, [])) != len(AI_SOURCES) for t in human),
        incomplete_triplet_ids=tuple(t for t in human if len(counterparts.get(t, [])) != len(AI_SOURCES)),
        generation_config=generation_config,
        paragraphs=tuple(rows),
        generation_manifest=tuple(manifest),
        rejection_audit=tuple(
            entry for entry in manifest if not entry["accepted"] and entry["reason"] != "not_selected"
        ),
        split_manifest={
            row["paragraph_id"]: essay_splits.assignments[
                row["metadata"]["corpus"], row["metadata"]["essay_id"]
            ]
            for row in rows
        },
        split_exclusions=essay_splits.exclusions,
        split_exclusion_counts=essay_splits.exclusion_counts,
        split_counts=essay_splits.counts,
        split_proportions=essay_splits.proportions,
        test_slices=test_slices,
    )
    _require_eval_sets(required_eval_sets, {name for name in required_eval_sets if dataset.paragraphs_for(name)})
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


def _require_eval_sets(required: Sequence[EvalSet], available: set[EvalSet]) -> None:
    for name in required:
        if name not in available:
            raise ValueError(f"Requested evaluation set {name!r} has no assessable Paragraphs.")


def _load_matching(output_dir: Path, input_hash: str) -> FrozenDataset:
    dataset = FrozenDataset.load(output_dir)
    if dataset.input_hash != input_hash:
        raise ValueError("Dataset inputs changed. Choose a new output directory.")
    return dataset


def _register_distance(human_texts: Iterable[str]):
    """Distance in register features, each scaled by its spread across these Human Paragraphs.

    It uses the same features as the register/readability confound baseline, weighted equally,
    so selection matches register the way the length rule matches length (ticket 31).
    """
    features = [register_features(text) for text in human_texts]
    spread = {name: pstdev(row[name] for row in features) for name in features[0]} if features else {}
    scale = {name: value for name, value in spread.items() if value > 0}

    def distance(generated: str, human: str) -> float:
        a, b = register_features(generated), register_features(human)
        return math.sqrt(sum(((a[name] - b[name]) / value) ** 2 for name, value in scale.items()))
    return distance


def _rejection_reason(text: str, human: str, target: int, config: DatasetConfig) -> str:
    if any(re.search(pattern, text) for pattern in config.meta_text_patterns):
        return "meta_text"
    length = len(text.split())
    if not has_word(text) or abs(length - target) > target * config.length_tolerance + 1e-9:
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

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal, Protocol

from .corpus import Proficiency


type AISource = Literal["Claude", "ChatGPT"]
type Source = Literal["Human", "Claude", "ChatGPT"]
# "polish" asks for a grammar fix of a Human Paragraph, for the Stress-test set only (ticket 16).
# Training generation never assigns it.
type PromptStyle = Literal["plain", "undergrad persona", "humanize", "expand-notes", "L2 persona", "polish"]
type Temperature = float | Literal["provider-default"]

SOURCES: tuple[Source, ...] = ("Human", "Claude", "ChatGPT")
AI_SOURCES: tuple[AISource, ...] = ("Claude", "ChatGPT")


@dataclass(frozen=True)
class WritingContext:
    context_id: str
    prompt: str | None
    preceding_paragraphs: tuple[str, ...]
    proficiency: Proficiency | None = None


@dataclass(frozen=True)
class GenerationRequest:
    writing_context: WritingContext
    target_length: int
    source: AISource
    model: str
    prompt_style: PromptStyle
    temperature: Temperature
    request_id: str
    # Words per sentence in the Human Paragraph, so counterparts match its sentence shape (ticket 25).
    target_sentence_lengths: tuple[int, ...] = ()
    # Which of the n identical requests this is, for best-of-n selection (ticket 31).
    candidate: int = 0

    @property
    def base_request_id(self) -> str:
        stem = f"{self.writing_context.context_id}:{self.source}"
        prefix, _, digest = self.request_id.rpartition(":")
        if prefix == stem and len(digest) == 16 and all(c in "0123456789abcdef" for c in digest):
            return stem
        return self.request_id


@dataclass(frozen=True)
class GeneratedText:
    text: str
    date: str  # ISO 8601 generation date
    cost_usd: float | None = None


@dataclass(frozen=True)
class GenerationFailure:
    reason: str
    date: str
    cost_usd: float | None = None
    # False when retrying cannot change the outcome, so its triplet is dropped as incomplete.
    retryable: bool = True


class Generator(Protocol):
    def estimate_cost(self, requests: Sequence[GenerationRequest]) -> float:
        """Estimate the batch cost in USD before generating."""

    def generate(
        self, requests: Sequence[GenerationRequest]
    ) -> Mapping[str, GeneratedText | GenerationFailure]:
        """Return exactly one outcome for each request ID."""

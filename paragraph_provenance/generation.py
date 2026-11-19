from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal, Protocol


type AISource = Literal["Claude", "ChatGPT"]
type Source = Literal["Human", "Claude", "ChatGPT"]
type PromptStyle = Literal["plain", "undergrad persona", "humanize", "expand-notes", "L2 persona"]

SOURCES: tuple[Source, ...] = ("Human", "Claude", "ChatGPT")
AI_SOURCES: tuple[AISource, ...] = ("Claude", "ChatGPT")


@dataclass(frozen=True)
class WritingContext:
    context_id: str
    prompt: str | None
    preceding_paragraphs: tuple[str, ...]


@dataclass(frozen=True)
class GenerationRequest:
    writing_context: WritingContext
    target_length: int
    source: AISource
    model: str
    prompt_style: PromptStyle
    temperature: float
    request_id: str


@dataclass(frozen=True)
class GeneratedText:
    text: str
    date: str  # ISO 8601 generation date


@dataclass(frozen=True)
class GenerationFailure:
    reason: str
    date: str


class Generator(Protocol):
    def generate(
        self, requests: Sequence[GenerationRequest]
    ) -> Mapping[str, GeneratedText | GenerationFailure]:
        """Return exactly one outcome for each request ID."""

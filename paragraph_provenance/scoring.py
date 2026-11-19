from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True)
class ParagraphScore:
    p_ai: float
    p_claude_given_ai: float


class Scorer(Protocol):
    def score(self, paragraphs: Sequence[str]) -> Sequence[ParagraphScore]:
        """Return P(AI) and P(Claude | AI) per normalized Paragraph, in order."""

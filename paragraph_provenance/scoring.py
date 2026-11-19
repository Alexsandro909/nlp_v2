from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True)
class ParagraphScore:
    p_ai: float
    p_claude_given_ai: float


class Scorer(Protocol):
    def score(self, paragraphs: Sequence[str]) -> Sequence[ParagraphScore]:
        """Return P(AI) and P(Claude | AI) per normalized Paragraph, in order."""

def source_scores(
    classes: Iterable[str], probabilities: Iterable[Sequence[float]],
) -> list[ParagraphScore]:
    """Convert three-class probabilities to the Scorer contract."""
    labels = list(classes)
    claude, chatgpt = labels.index("Claude"), labels.index("ChatGPT")
    scores = []
    for row in probabilities:
        p_claude = float(row[claude])
        p_ai = p_claude + float(row[chatgpt])
        scores.append(ParagraphScore(p_ai, p_claude / p_ai if p_ai else 0.5))
    return scores

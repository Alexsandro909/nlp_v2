from dataclasses import dataclass
from typing import Literal

from .generation import AISource, Source
from .scoring import ParagraphScore, Scorer
from .text import Block, prepare_blocks


DISCLAIMER = (
    "These results are evidence for review, not proof of authorship. "
    "The tool cannot recognize other AI models or AI-edited text."
)


@dataclass(frozen=True)
class DecisionSettings:
    ai_threshold: float = 0.5


@dataclass(frozen=True)
class BlockAssessment:
    block: Block
    verdict: Source | Literal["Inconclusive"] | None = None
    confidence: float | None = None
    reason: Literal["too-short", "low-confidence"] | None = None


@dataclass(frozen=True)
class DocumentAssessment:
    blocks: tuple[BlockAssessment, ...]
    ai_family: AISource | None = None
    ai_family_confidence: float | None = None
    disclaimer: str = DISCLAIMER


def decide(score: ParagraphScore, settings: DecisionSettings) -> tuple[Source, float]:
    if score.p_ai < settings.ai_threshold:
        return "Human", 1 - score.p_ai
    if score.p_claude_given_ai >= 0.5:
        return "Claude", score.p_ai * score.p_claude_given_ai
    return "ChatGPT", score.p_ai * (1 - score.p_claude_given_ai)


def assess(document: str, scorer: Scorer, settings: DecisionSettings) -> DocumentAssessment:
    """Assess the prose Paragraphs in pasted text."""
    prepared = prepare_blocks(document)
    if not prepared:
        raise ValueError("The Document contains no prose Paragraphs.")
    paragraphs = [text for block, text in prepared if not block.not_assessed]
    scores = scorer.score(paragraphs) if paragraphs else ()
    if len(scores) != len(paragraphs):
        raise ValueError("Scorer must return one score per Paragraph.")

    results = []
    ordered_scores = iter(scores)
    for block, _ in prepared:
        if block.not_assessed:
            results.append(BlockAssessment(block))
            continue
        score = next(ordered_scores)
        verdict, confidence = decide(score, settings)
        results.append(BlockAssessment(block, verdict, confidence))
    return DocumentAssessment(tuple(results))

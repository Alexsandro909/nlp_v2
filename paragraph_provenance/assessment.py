from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from .generation import AISource, Source
from .scoring import ParagraphScore, Scorer
from .text import Block, normalize, segment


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
    ai_family: AISource | None
    ai_family_confidence: float | None
    disclaimer: str = DISCLAIMER


def decide(score: ParagraphScore, settings: DecisionSettings) -> tuple[Source, float]:
    if score.p_ai < settings.ai_threshold:
        return "Human", 1 - score.p_ai
    if score.p_claude_given_ai >= 0.5:
        return "Claude", score.p_ai * score.p_claude_given_ai
    return "ChatGPT", score.p_ai * (1 - score.p_claude_given_ai)


def assess(document: str | Path, scorer: Scorer, settings: DecisionSettings) -> DocumentAssessment:
    """Assess pasted text or a UTF-8 text file."""
    if isinstance(document, Path):
        if document.suffix.lower() != ".txt":
            raise ValueError("Assessment currently accepts pasted text and .txt files.")
        document = document.read_text(encoding="utf-8-sig")

    blocks = segment(document)
    paragraphs = [normalize(block.text) for block in blocks if not block.not_assessed]
    if not paragraphs:
        raise ValueError("The Document contains no prose Paragraphs.")
    scores = scorer.score(paragraphs)
    if len(scores) != len(paragraphs):
        raise ValueError("Scorer must return one score per Paragraph.")

    results = []
    ai_scores = []
    ordered_scores = iter(scores)
    for block in blocks:
        if block.not_assessed:
            results.append(BlockAssessment(block))
            continue
        score = next(ordered_scores)
        verdict, confidence = decide(score, settings)
        results.append(BlockAssessment(block, verdict, confidence))
        if verdict != "Human":
            ai_scores.append(score.p_claude_given_ai)

    if not ai_scores:
        return DocumentAssessment(tuple(results), None, None)
    mean_claude = sum(ai_scores) / len(ai_scores)
    family = "Claude" if mean_claude >= 0.5 else "ChatGPT"
    return DocumentAssessment(tuple(results), family, max(mean_claude, 1 - mean_claude))

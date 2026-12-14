import json
import math
import os
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

from .documents import DocumentError, prepare_document
from .generation import AISource, Source
from .scoring import ParagraphScore, Scorer
from .smoothing import SmoothingSettings, smooth_scores
from .text import Block


DISCLAIMER = (
    "These results are evidence for review, not proof of authorship. "
    "The tool cannot recognize other AI models or AI-edited text."
)
DECISION_FILE = "decision.json"

type Verdict = Source | Literal["Inconclusive"]
type InconclusiveReason = Literal["too-short", "low-confidence"]


@dataclass(frozen=True)
class DecisionSettings:
    """Fitted values that turn a Scorer's raw P(AI) into Verdicts (ticket 09).

    The defaults reproduce the uncalibrated 0.5 rule used by the pilot gate.
    """
    # Calibrated P(AI) at or above this gives a Claude or ChatGPT Verdict.
    ai_threshold: float = 0.5
    # Calibrated P(AI) below this gives a Human Verdict. Between the two thresholds the Paragraph
    # is Inconclusive (low-confidence). None means no band: everything below ai_threshold is Human.
    human_threshold: float | None = None
    # Stage 1 temperature, fitted on validation. P(AI) = sigmoid(logit(raw P(AI)) / temperature).
    temperature: float = 1.0
    # Paragraphs with fewer words are Inconclusive (too-short).
    minimum_words: int = 0
    # AI thresholds by Paragraph length (ticket 38), as (shortest word count, threshold) pairs in
    # ascending order. A Paragraph uses the last band it reaches, and ai_threshold below the first.
    # Short Paragraphs carry less evidence, so they can need a stricter threshold than long ones.
    length_thresholds: tuple[tuple[int, float], ...] | None = None
    # Stage 2 (ticket 12, ADR-0002): an AI-flagged Paragraph keeps its own AI family, instead of
    # the Document's, only when its own P(that family | AI) reaches this.
    strong_disagreement: float = 0.99
    # Stage 1 neighbour-score smoothing (ticket 13): adjusts calibrated P(AI) across a Document
    # using neighbours' scores only, never their text. None disables smoothing.
    smoothing: SmoothingSettings | None = None

    def __post_init__(self) -> None:
        if self.temperature <= 0:
            raise ValueError("The temperature must be positive.")
        if not 0.5 < self.strong_disagreement <= 1:
            raise ValueError("The strong-disagreement threshold must be above 0.5 and at most 1.")
        if self.length_thresholds is not None:
            bands = tuple((int(words), float(t)) for words, t in self.length_thresholds)
            if not bands or any(a[0] >= b[0] for a, b in zip(bands, bands[1:])):
                raise ValueError("Length bands must be nonempty and strictly ascending.")
            object.__setattr__(self, "length_thresholds", bands)
        if isinstance(self.smoothing, Mapping):
            object.__setattr__(self, "smoothing", SmoothingSettings(**self.smoothing))
        elif self.smoothing is not None and not isinstance(self.smoothing, SmoothingSettings):
            raise TypeError("smoothing must be a SmoothingSettings instance or None.")
        thresholds = [self.ai_threshold, *(t for _, t in self.length_thresholds or ())]
        if self.human_threshold is not None and self.human_threshold > min(thresholds):
            raise ValueError("The Human threshold cannot exceed the AI threshold.")

    def threshold_for(self, words: int) -> float:
        """The AI threshold for a Paragraph of this many words."""
        threshold = self.ai_threshold
        for shortest, band_threshold in self.length_thresholds or ():
            if words >= shortest:
                threshold = band_threshold
        return threshold

    def save(self, model_dir: Path) -> None:
        model_dir.mkdir(parents=True, exist_ok=True)
        (model_dir / DECISION_FILE).write_text(json.dumps(asdict(self), indent=2) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, model_dir: Path) -> "DecisionSettings":
        return cls(**json.loads((model_dir / DECISION_FILE).read_text(encoding="utf-8")))


@dataclass(frozen=True)
class BlockAssessment:
    block: Block
    verdict: Verdict | None = None
    # For a Human, Claude or ChatGPT Verdict, the calibrated probability that it is right. For
    # Inconclusive, the calibrated probability of the most likely Source.
    confidence: float | None = None
    reason: InconclusiveReason | None = None


@dataclass(frozen=True)
class DocumentAssessment:
    blocks: tuple[BlockAssessment, ...]
    ai_family: AISource | None = None
    ai_family_confidence: float | None = None
    disclaimer: str = DISCLAIMER


def calibrate(p_ai: float, temperature: float) -> float:
    """Temperature-scale a raw P(AI)."""
    if temperature == 1.0:
        return p_ai
    p = min(max(p_ai, 1e-12), 1 - 1e-12)
    return 1 / (1 + math.exp(-math.log(p / (1 - p)) / temperature))


def _leading(score: ParagraphScore, p_ai: float) -> tuple[Source, float]:
    if p_ai < 0.5:
        return "Human", 1 - p_ai
    if score.p_claude_given_ai >= 0.5:
        return "Claude", p_ai * score.p_claude_given_ai
    return "ChatGPT", p_ai * (1 - score.p_claude_given_ai)


def _decide_calibrated(
    text: str, p_ai: float, score: ParagraphScore, settings: DecisionSettings,
) -> tuple[Verdict, float, InconclusiveReason | None]:
    source, confidence = _leading(score, p_ai)
    words = len(text.split())
    if words < settings.minimum_words:
        return "Inconclusive", confidence, "too-short"
    ai_threshold = settings.threshold_for(words)
    if p_ai >= ai_threshold:
        if source == "Human":  # Only when the AI threshold is below 0.5.
            source = "Claude" if score.p_claude_given_ai >= 0.5 else "ChatGPT"
            confidence = p_ai * max(score.p_claude_given_ai, 1 - score.p_claude_given_ai)
        return source, confidence, None
    human_threshold = ai_threshold if settings.human_threshold is None else settings.human_threshold
    if p_ai < human_threshold:
        return "Human", 1 - p_ai, None
    return "Inconclusive", confidence, "low-confidence"


def decide(
    text: str, score: ParagraphScore, settings: DecisionSettings,
) -> tuple[Verdict, float, InconclusiveReason | None]:
    """Give one Paragraph's Verdict, Confidence and, for Inconclusive, the reason."""
    p_ai = calibrate(score.p_ai, settings.temperature)
    return _decide_calibrated(text, p_ai, score, settings)


type Decision = tuple[Verdict, float, InconclusiveReason | None]


def _log_odds(p: float) -> float:
    p = min(max(p, 1e-12), 1 - 1e-12)
    return math.log(p / (1 - p))


def stage_one_decisions(
    texts: Sequence[str], scores: Sequence[ParagraphScore], settings: DecisionSettings,
) -> tuple[list[Decision], list[float]]:
    """Stage 1 decisions for a Document's Paragraphs, applying smoothing before thresholds."""
    if len(texts) != len(scores):
        raise ValueError("Scorer must return one score per Paragraph.")
    calibrated = [calibrate(score.p_ai, settings.temperature) for score in scores]
    if settings.smoothing is not None:
        calibrated = smooth_scores(calibrated, settings.smoothing)
    decisions = [
        _decide_calibrated(text, p_ai, score, settings)
        for text, p_ai, score in zip(texts, calibrated, scores, strict=True)
    ]
    return decisions, calibrated


def decide_document(
    texts: Sequence[str], scores: Sequence[ParagraphScore], settings: DecisionSettings,
) -> tuple[list[Decision], AISource | None, float | None]:
    """Stage 1 per Paragraph (with optional smoothing), then Stage 2: one AI family (ADR-0002).

    Stage 2 averages the Claude-vs-ChatGPT log-odds of every AI-flagged Paragraph. The Document's
    family is the side the average falls on, with Confidence sigmoid(|average|). Each AI-flagged
    Paragraph then carries that family, with Confidence P(AI) x the family Confidence, unless its
    own P(other family | AI) reaches the strong-disagreement threshold, when it keeps its own.
    A Document with no AI-flagged Paragraph has no family.
    """
    decisions, calibrated = stage_one_decisions(texts, scores, settings)
    flagged = [i for i, (verdict, _, _) in enumerate(decisions) if verdict in ("Claude", "ChatGPT")]
    if not flagged:
        return decisions, None, None
    average = sum(_log_odds(scores[i].p_claude_given_ai) for i in flagged) / len(flagged)
    family: AISource = "Claude" if average >= 0 else "ChatGPT"
    other: AISource = "ChatGPT" if family == "Claude" else "Claude"
    family_confidence = 1 / (1 + math.exp(-abs(average)))
    for i in flagged:
        p_ai = calibrated[i]
        own_claude = scores[i].p_claude_given_ai
        p_other = 1 - own_claude if family == "Claude" else own_claude
        if p_other >= settings.strong_disagreement:
            decisions[i] = (other, p_ai * p_other, None)
        else:
            decisions[i] = (family, p_ai * family_confidence, None)
    return decisions, family, family_confidence


def assess(
    document: str | os.PathLike[str], scorer: Scorer, settings: DecisionSettings,
) -> DocumentAssessment:
    """Assess the prose Paragraphs in pasted text or a .txt / .docx Document."""
    if getattr(scorer, "ablation_only", False):
        raise ValueError(
            "Perplexity ablation scorers are for evaluation only and cannot be used in assess."
        )
    prepared = prepare_document(document)
    paragraphs = [text for block, text in prepared if not block.not_assessed]
    if not paragraphs:
        raise DocumentError("The Document contains no prose Paragraphs.")
    scores = scorer.score(paragraphs)
    decisions, family, family_confidence = decide_document(paragraphs, scores, settings)

    results = []
    ordered = iter(decisions)
    for block, _ in prepared:
        if block.not_assessed:
            results.append(BlockAssessment(block))
            continue
        verdict, confidence, reason = next(ordered)
        results.append(BlockAssessment(block, verdict, confidence, reason))
    return DocumentAssessment(tuple(results), family, family_confidence)

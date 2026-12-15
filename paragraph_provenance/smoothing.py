"""Score-only neighbour smoothing for Stage 1 probabilities across a Document (ticket 13).

Each Paragraph's calibrated Stage 1 probability P(AI) is adjusted using its neighbours' scores
only, never their text, so AI evidence cannot leak into a Human Paragraph through its wording.

The model is a symmetric two-state hidden Markov model over the Document's Paragraph sequence:
adjacent Paragraphs keep the same Stage 1 provenance (Human or AI) with probability `stay_probability`
and switch with probability `1 - stay_probability`. Exact forward-backward inference gives:

- A single-Paragraph Document is unchanged (stationary prior is 0.5 / 0.5).
- `stay_probability == 0.5` is the identity map (no smoothing).
- The log-odds shift from neighbours is strictly bounded by `2 * log(stay / (1 - stay))`, so
  extreme AI neighbours cannot override a lone confident Human Paragraph.
"""
import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

from scipy.optimize import minimize_scalar

from .scoring import Scorer
from .spliced import SplicedDocument

if TYPE_CHECKING:
    from .assessment import DecisionSettings

_EPSILON = 1e-12
DEFAULT_MAX_STAY = 0.80


@dataclass(frozen=True)
class SmoothingSettings:
    """Parameters for score-only neighbour smoothing."""
    # Probability that an adjacent Paragraph shares the same Stage 1 provenance (Human or AI).
    stay_probability: float = 0.5

    def __post_init__(self) -> None:
        stay = float(self.stay_probability)
        if not 0.5 <= stay < 1.0:
            raise ValueError("The stay probability must be at least 0.5 and below 1.")
        object.__setattr__(self, "stay_probability", stay)


def smooth_scores(p_ai: Sequence[float], settings: SmoothingSettings) -> list[float]:
    """Smooth calibrated Stage 1 P(AI) values in document order using scores only."""
    n = len(p_ai)
    if n <= 1 or settings.stay_probability == 0.5:
        return [float(p) for p in p_ai]

    stay = settings.stay_probability
    switch = 1.0 - stay
    emissions = [min(max(float(p), _EPSILON), 1.0 - _EPSILON) for p in p_ai]

    # Normalized forward messages alpha[i] = P(S_i = AI | x_0..i).
    forward = [0.0] * n
    forward[0] = emissions[0]
    for i in range(1, n):
        pred_ai = stay * forward[i - 1] + switch * (1.0 - forward[i - 1])
        pred_human = 1.0 - pred_ai
        a_ai = pred_ai * emissions[i]
        a_human = pred_human * (1.0 - emissions[i])
        forward[i] = a_ai / (a_ai + a_human)

    # Normalized backward messages beta[i] proportional to P(x_{i+1..n-1} | S_i = AI).
    backward = [0.5] * n
    for i in range(n - 2, -1, -1):
        m_ai = backward[i + 1] * emissions[i + 1]
        m_human = (1.0 - backward[i + 1]) * (1.0 - emissions[i + 1])
        b_ai = stay * m_ai + switch * m_human
        b_human = switch * m_ai + stay * m_human
        backward[i] = b_ai / (b_ai + b_human)

    smoothed = []
    for f, b in zip(forward, backward, strict=True):
        post_ai = f * b
        post_human = (1.0 - f) * (1.0 - b)
        smoothed.append(post_ai / (post_ai + post_human))
    return smoothed


def _sequence_nll(
    score_sequences: Sequence[Sequence[float]],
    is_ai_sequences: Sequence[Sequence[bool]],
    stay_probability: float,
) -> float:
    settings = SmoothingSettings(stay_probability=stay_probability)
    total = 0.0
    count = 0
    for scores, is_ai_flags in zip(score_sequences, is_ai_sequences, strict=True):
        smoothed = smooth_scores(scores, settings)
        for p, is_ai in zip(smoothed, is_ai_flags, strict=True):
            q = min(max(p, _EPSILON), 1.0 - _EPSILON)
            total -= math.log(q if is_ai else 1.0 - q)
            count += 1
    return total / count


def fit_smoothing_from_scores(
    score_sequences: Sequence[Sequence[float]],
    is_ai_sequences: Sequence[Sequence[bool]],
    *,
    max_stay: float = DEFAULT_MAX_STAY,
) -> SmoothingSettings:
    """Fit `stay_probability` by minimizing Stage 1 log loss on calibrated score sequences only."""
    if not 0.5 <= max_stay < 1.0:
        raise ValueError("max_stay must be at least 0.5 and below 1.")
    if len(score_sequences) != len(is_ai_sequences) or not score_sequences:
        raise ValueError("Smoothing fitting needs at least one Document with matching Source flags.")
    has_human = False
    has_ai = False
    has_multi = False
    for scores, is_ai_flags in zip(score_sequences, is_ai_sequences, strict=True):
        if len(scores) != len(is_ai_flags):
            raise ValueError("Each Document must have one Source flag per Paragraph score.")
        if len(scores) >= 2:
            has_multi = True
        for is_ai in is_ai_flags:
            if is_ai:
                has_ai = True
            else:
                has_human = True
    if not has_multi:
        raise ValueError("Smoothing fitting needs at least one multi-Paragraph Document.")
    if not (has_human and has_ai):
        raise ValueError("Smoothing fitting needs both Human and AI Paragraphs.")
    if max_stay == 0.5:
        return SmoothingSettings(stay_probability=0.5)

    result = minimize_scalar(
        lambda stay: _sequence_nll(score_sequences, is_ai_sequences, float(stay)),
        bounds=(0.5, max_stay),
        method="bounded",
    )
    candidates = (0.5, float(result.x), max_stay)
    best = min(candidates, key=lambda stay: _sequence_nll(score_sequences, is_ai_sequences, stay))
    return SmoothingSettings(stay_probability=best)


def fit_smoothing(
    documents: Sequence[SplicedDocument],
    scorer: Scorer,
    settings: "DecisionSettings | None" = None,
    *,
    max_stay: float = DEFAULT_MAX_STAY,
) -> SmoothingSettings:
    """Fit neighbour-score smoothing on training-side Spliced documents using calibrated scores only."""
    if not documents:
        raise ValueError("Smoothing fitting needs at least one Spliced document.")
    from .assessment import calibrate

    temperature = 1.0 if settings is None else settings.temperature
    texts = list(dict.fromkeys(block.text for document in documents for block in document.paragraphs))
    scored = scorer.score(texts)
    if len(scored) != len(texts):
        raise ValueError("Scorer must return one score per Paragraph.")
    calibrated_by_text = {
        text: calibrate(score.p_ai, temperature)
        for text, score in zip(texts, scored, strict=True)
    }
    score_sequences = [
        [calibrated_by_text[block.text] for block in document.paragraphs]
        for document in documents
    ]
    is_ai_sequences = [
        [block.truth != "Human" for block in document.paragraphs]
        for document in documents
    ]
    return fit_smoothing_from_scores(score_sequences, is_ai_sequences, max_stay=max_stay)

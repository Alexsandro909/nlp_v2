"""Fit the values that turn raw P(AI) into Verdicts (ticket 09).

- Stage 1 temperature, fitted on validation Paragraphs.
- The AI threshold, tuned on held-out Known-human writers so the writer-level False-accusation
  rate stays within the cap.
- The minimum Paragraph length: the shortest length at which the cap still leaves useful recall.
"""
import math
from bisect import bisect_left
from collections import defaultdict
from collections.abc import Hashable, Mapping, Sequence, Set
from dataclasses import dataclass

from scipy.optimize import minimize_scalar
from scipy.stats import beta

from .assessment import DecisionSettings, calibrate


FALSE_ACCUSATION_CAP = 0.01
_EPSILON = 1e-12


def _logit(p: float) -> float:
    p = min(max(p, _EPSILON), 1 - _EPSILON)
    return math.log(p / (1 - p))


def binary_nll(p_ai: Sequence[float], is_ai: Sequence[bool], temperature: float = 1.0) -> float:
    total = 0.0
    for p, label in zip(p_ai, is_ai, strict=True):
        q = min(max(calibrate(p, temperature), _EPSILON), 1 - _EPSILON)
        total -= math.log(q if label else 1 - q)
    return total / len(p_ai)


def expected_calibration_error(
    p_ai: Sequence[float], is_ai: Sequence[bool], temperature: float = 1.0, bins: int = 10,
) -> float:
    """Equal-width ECE of the Stage 1 (Human vs AI) probability."""
    grouped: dict[int, list[tuple[float, bool]]] = defaultdict(list)
    for p, label in zip(p_ai, is_ai, strict=True):
        q = calibrate(p, temperature)
        grouped[min(int(q * bins), bins - 1)].append((q, label))
    return sum(
        abs(sum(q for q, _ in members) - sum(label for _, label in members))
        for members in grouped.values()
    ) / len(p_ai)


def fit_temperature(p_ai: Sequence[float], is_ai: Sequence[bool]) -> float:
    """The temperature that minimizes Stage 1 log loss, searched over [0.05, 20]."""
    if not p_ai or len(set(is_ai)) < 2:
        raise ValueError("Temperature fitting needs both Human and AI Paragraphs.")
    result = minimize_scalar(
        lambda log_t: binary_nll(p_ai, is_ai, math.exp(log_t)),
        bounds=(math.log(0.05), math.log(20.0)), method="bounded",
    )
    return float(math.exp(result.x))


def writer_upper_95(accused: int, writers: int) -> float:
    """One-sided 95% Clopper–Pearson upper bound, as in the evaluation report."""
    return 1.0 if accused == writers else float(beta.ppf(0.95, accused + 1, writers - accused))


@dataclass(frozen=True)
class ThresholdFit:
    threshold: float
    writers: int
    accused: int
    rate: float
    upper_95: float


def tune_ai_threshold(
    human_scores: Sequence[tuple[Hashable, float]],
    cap: float = FALSE_ACCUSATION_CAP,
    *, use_upper_bound: bool = False,
) -> ThresholdFit:
    """The loosest AI threshold whose writer-level False-accusation rate is within the cap.

    `human_scores` holds (writer, calibrated P(AI)) for every held-out Human Paragraph. A writer
    is accused when any of their Paragraphs reaches the threshold. With `use_upper_bound`, the
    95% upper bound, not the observed rate, must be within the cap (the release criterion).
    """
    worst: dict[Hashable, float] = defaultdict(float)
    for writer, p in human_scores:
        worst[writer] = max(worst[writer], p)
    if not worst:
        raise ValueError("Threshold tuning needs held-out Human Paragraphs.")
    ranked = sorted(worst.values(), reverse=True)
    n = len(ranked)
    # Accusing the k highest-scoring writers needs a threshold just above the (k+1)th score.
    for allowed in range(n, -1, -1):
        if (writer_upper_95(allowed, n) if use_upper_bound else allowed / n) > cap:
            continue
        # Just above the first writer who must not be accused. Ties with that writer drop out
        # too, so count again. A threshold above 1 accuses nobody.
        threshold = math.nextafter(ranked[allowed], math.inf) if allowed < n else 0.0
        accused = sum(p >= threshold for p in ranked)
        return ThresholdFit(threshold, n, accused, accused / n, writer_upper_95(accused, n))
    raise AssertionError("Accusing no writer always meets the cap.")


@dataclass(frozen=True)
class LengthFit:
    minimum_words: int
    threshold: ThresholdFit
    # Per candidate length: the recall of AI Paragraphs in that length band at its threshold.
    band_recall: dict[int, float]


def choose_minimum_length(
    human_scores: Sequence[tuple[Hashable, int, float]],
    ai_scores: Sequence[tuple[int, float]],
    candidates: Sequence[int] = (0, 25, 50, 75, 100, 150),
    *, cap: float = FALSE_ACCUSATION_CAP, minimum_recall: float = 0.5,
) -> LengthFit:
    """The shortest length at which the cap is achievable with useful AI recall.

    For each candidate length L (ascending), the threshold is tuned on the Human writers'
    Paragraphs of at least L words, and recall is measured on the AI Paragraphs in the band from L
    to the next candidate. The minimum length is the first L whose band recall reaches
    `minimum_recall`. If none does, it is the longest candidate.
    """
    ordered = sorted(set(candidates))
    band_recall: dict[int, float] = {}
    fits: dict[int, ThresholdFit] = {}
    for index, length in enumerate(ordered):
        upper = ordered[index + 1] if index + 1 < len(ordered) else math.inf
        humans = [(writer, p) for writer, words, p in human_scores if words >= length]
        if not humans:
            break
        fit = tune_ai_threshold(humans, cap)
        band = [p for words, p in ai_scores if length <= words < upper]
        fits[length] = fit
        band_recall[length] = sum(p >= fit.threshold for p in band) / len(band) if band else 0.0
        if band and band_recall[length] >= minimum_recall:
            return LengthFit(length, fit, band_recall)
    if not fits:
        raise ValueError("No held-out Human Paragraph reaches the shortest candidate length.")
    last = max(fits)
    return LengthFit(last, fits[last], band_recall)


def fitted_settings(
    temperature: float, length: LengthFit, human_threshold: float = 0.5,
) -> DecisionSettings:
    ai_threshold = length.threshold.threshold
    return DecisionSettings(
        ai_threshold=ai_threshold, human_threshold=min(human_threshold, ai_threshold),
        temperature=temperature, minimum_words=length.minimum_words,
    )


# Paragraph-length bands for per-band AI thresholds (ticket 38): 25-49, 50-99 and 100+ words.
LENGTH_BANDS = (25, 50, 100)


@dataclass(frozen=True)
class GroupRate:
    writers: int
    accused: int
    rate: float
    upper_95: float


@dataclass(frozen=True)
class BandFit:
    # (shortest word count, AI threshold) per band, as DecisionSettings.length_thresholds takes it.
    thresholds: tuple[tuple[int, float], ...]
    groups: dict[str, GroupRate]
    # AI Paragraphs at or above the first band caught at these thresholds, and how many there are.
    ai_caught: int
    ai_total: int


def tune_band_thresholds(
    human_scores: Sequence[tuple[Hashable, int, float]],
    ai_scores: Sequence[tuple[int, float]],
    bands: Sequence[int] = LENGTH_BANDS,
    cap: float = FALSE_ACCUSATION_CAP,
    *, use_upper_bound: bool = False, groups: Mapping[str, Set[Hashable]] | None = None,
) -> BandFit:
    """AI thresholds per length band that catch the most AI Paragraphs within the writer cap.

    `human_scores` holds (writer, words, calibrated P(AI)) for held-out Human Paragraphs and
    `ai_scores` holds (words, calibrated P(AI)) for AI Paragraphs the thresholds are tuned to catch.
    Paragraphs shorter than the first band are ignored: they are Inconclusive. A writer is accused
    when any of their Paragraphs reaches its band's threshold. Every writer group in `groups`
    (default: one group of all writers) must keep its accused share, or with `use_upper_bound` its
    95% upper bound, within the cap. This lets native controls be held to the cap on their own.

    The thresholds start above every Human score. Each step lowers one band's threshold past the
    next Human scores, choosing the step that catches the most AI Paragraphs per newly accused
    writer, while every group stays within the cap.
    """
    edges = sorted(set(bands))
    if not edges:
        raise ValueError("Band tuning needs at least one length band.")

    def band_of(words: int) -> int | None:
        index = None
        for position, shortest in enumerate(edges):
            if words >= shortest:
                index = position
        return index

    humans: list[list[tuple[float, Hashable]]] = [[] for _ in edges]
    ai: list[list[float]] = [[] for _ in edges]
    for writer, words, p in human_scores:
        if (b := band_of(words)) is not None:
            humans[b].append((p, writer))
    for words, p in ai_scores:
        if (b := band_of(words)) is not None:
            ai[b].append(p)
    writers = {writer for band in humans for _, writer in band}
    if not writers:
        raise ValueError("Band tuning needs held-out Human Paragraphs in the length bands.")
    for band in humans:
        band.sort(key=lambda item: item[0], reverse=True)
    for band in ai:
        band.sort()
    members = {"all": set(writers)} if groups is None else {
        name: set(group) & writers for name, group in groups.items()
    }

    def within_cap(accused: Set[Hashable]) -> bool:
        for group in members.values():
            if not group:
                continue
            k = len(group & accused)
            if (writer_upper_95(k, len(group)) if use_upper_bound else k / len(group)) > cap:
                return False
        return True

    def threshold(b: int, taken: int) -> float:
        # Just above the highest Human score not yet accepted; 0 once all are accepted.
        return math.nextafter(humans[b][taken][0], math.inf) if taken < len(humans[b]) else 0.0

    def caught(b: int, t: float) -> int:
        return len(ai[b]) - bisect_left(ai[b], t)

    taken = [0] * len(edges)
    accused: set[Hashable] = set()
    if not within_cap(accused):
        raise ValueError("A writer group is too small for its upper bound to meet the cap "
                         "even with no writer accused.")
    while True:
        best: tuple[float, int, int, int, set[Hashable]] | None = None
        for b in range(len(edges)):
            base = caught(b, threshold(b, taken[b]))
            position, new = taken[b], set()
            while position < len(humans[b]):
                # Accept every Human score tied with the next one together.
                score = humans[b][position][0]
                while position < len(humans[b]) and humans[b][position][0] == score:
                    if humans[b][position][1] not in accused:
                        new.add(humans[b][position][1])
                    position += 1
                if not within_cap(accused | new):
                    break
                gain = caught(b, threshold(b, position)) - base
                if gain <= 0:
                    continue
                ratio = math.inf if not new else gain / len(new)
                candidate = (ratio, gain, b, position, set(new))
                if best is None or candidate[:2] > best[:2]:
                    best = candidate
        if best is None:
            break
        _, _, b, position, new = best
        taken[b] = position
        accused |= new

    thresholds = tuple((edges[b], threshold(b, taken[b])) for b in range(len(edges)))
    rates = {}
    for name, group in members.items():
        k = len(group & accused)
        n = len(group)
        rates[name] = GroupRate(n, k, k / n if n else 0.0, writer_upper_95(k, n) if n else 0.0)
    return BandFit(
        thresholds, rates,
        sum(caught(b, t) for b, (_, t) in enumerate(thresholds)), sum(map(len, ai)),
    )


def band_settings(
    temperature: float, fit: BandFit, minimum_words: int, human_threshold: float = 0.5,
) -> DecisionSettings:
    """Decision settings from a band fit. ai_threshold, used below the first band, is the strictest."""
    strictest = max(t for _, t in fit.thresholds)
    return DecisionSettings(
        ai_threshold=strictest,
        human_threshold=min(human_threshold, *(t for _, t in fit.thresholds)),
        temperature=temperature, minimum_words=minimum_words, length_thresholds=fit.thresholds,
    )

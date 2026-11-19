from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction

from .splits import EvalSet
from .tfidf_features import TfidfFeature, is_artifact


@dataclass(frozen=True)
class PilotGateConfig:
    evaluation_set: EvalSet = "test"
    max_confound_f1: float = 0.45
    min_tfidf_margin: float = 0.15
    top_features_per_source: int = 20
    max_false_accusation_ratio: float = 2.0

    def __post_init__(self) -> None:
        if not 0 <= self.max_confound_f1 <= 1 or not 0 <= self.min_tfidf_margin <= 1:
            raise ValueError("Pilot macro-F1 thresholds must be in [0, 1].")
        if self.top_features_per_source < 1 or not 1 <= self.max_false_accusation_ratio < float("inf"):
            raise ValueError("The feature count must be positive and the cohort ratio at least 1.")


@dataclass(frozen=True)
class GateRule:
    passed: bool
    measured: dict[str, object]


def pilot_rules(
    config: PilotGateConfig,
    tfidf_f1: Fraction,
    confound_f1: Mapping[str, Fraction],
    top_features: Sequence[TfidfFeature],
    native_rate: Fraction | None,
    l2_rate: Fraction | None,
) -> dict[str, GateRule]:
    best = max(confound_f1.values())
    margin = tfidf_f1 - best
    artifacts = sorted({feature.token for feature in top_features if is_artifact(feature.token)})

    ratio = None
    if native_rate is None or l2_rate is None:
        cohort_status = "missing-cohort"
    elif max(native_rate, l2_rate) == 0:
        ratio = Fraction(1)
        cohort_status = "both-zero"
    elif min(native_rate, l2_rate) == 0:
        cohort_status = "one-zero"
    else:
        ratio = max(native_rate, l2_rate) / min(native_rate, l2_rate)
        cohort_status = "measured"

    return {
        "i": GateRule(best <= Fraction(str(config.max_confound_f1)), {
            "confound_macro_f1": {name: float(value) for name, value in confound_f1.items()},
            "maximum": config.max_confound_f1,
        }),
        "ii": GateRule(margin >= Fraction(str(config.min_tfidf_margin)), {
            "tfidf_macro_f1": float(tfidf_f1), "best_confound_macro_f1": float(best),
            "margin": float(margin), "minimum_margin": config.min_tfidf_margin,
        }),
        "iii": GateRule(not artifacts, {
            "artifact_tokens": artifacts, "features_examined": len(top_features),
        }),
        "iv": GateRule(ratio is not None and ratio <= Fraction(str(config.max_false_accusation_ratio)), {
            "native_writer_rate": float(native_rate) if native_rate is not None else None,
            "l2_writer_rate": float(l2_rate) if l2_rate is not None else None,
            "ratio": float(ratio) if ratio is not None else None,
            "status": cohort_status, "maximum_ratio": config.max_false_accusation_ratio,
            "recommendation": "Read both writer upper bounds before interpreting equal zero rates."
            if cohort_status == "both-zero" else None,
        }),
    }

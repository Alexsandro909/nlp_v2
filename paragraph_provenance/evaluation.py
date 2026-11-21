from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction

from scipy.stats import beta

from .assessment import DecisionSettings, decide
from .confounds import CONFOUND_NAMES, ConfoundScorer
from .dataset import FrozenDataset, ParagraphRow
from .generation import AI_SOURCES, SOURCES, Source
from .pilot_rules import GateRule, PilotGateConfig, pilot_rules
from .scoring import Scorer
from .splits import EvalSet
from .tfidf_features import FeatureAuditableScorer, TfidfFeature


@dataclass(frozen=True)
class FalseAccusationRate:
    writer_accused: int
    writer_trials: int
    writer_rate: float
    writer_upper_95: float
    paragraph_accused: int
    paragraph_trials: int
    paragraph_rate: float
    assumed_writer_trials: int


type Breakdown = dict[str, dict[str, FalseAccusationRate]]


@dataclass(frozen=True)
class EvaluationReport:
    macro_f1: dict[EvalSet, float]
    false_accusations: dict[EvalSet, Breakdown]
    confound_macro_f1: dict[EvalSet, dict[str, float]]
    margin_over_best_confound: dict[EvalSet, float]
    pilot_gate: dict[str, GateRule] | None
    top_tfidf_features: tuple[TfidfFeature, ...]


def _breakdown(rows: Sequence[ParagraphRow], verdicts: Sequence[Source]) -> Breakdown:
    trials = defaultdict(list)
    for row, verdict in zip(rows, verdicts, strict=True):
        if row["source"] != "Human":
            continue
        metadata = row["metadata"]
        corpus = metadata["corpus"]
        writer = (corpus, metadata["writer_id"], None if metadata["writer_id"] else metadata["essay_id"])
        native = metadata["role"] == "native-control" or bool(metadata["native_control_group"])
        learner = metadata["role"] == "train" or corpus == "ICNALE" or metadata["ell_status"] == "Yes"
        cohort = "native-control" if native else "L2" if learner else "unknown"
        length = len(row["text"].split())
        length_bin = "1-49" if length < 50 else "50-99" if length < 100 else "100+"
        groups = [
            ("overall", "all"), ("corpus", corpus), ("cohort", cohort),
            ("length_bin", length_bin), ("corpus_length_bin", f"{corpus} {length_bin}"),
            ("proficiency", metadata.get("proficiency") or "unknown"),
        ]
        if corpus == "ICNALE":
            groups.append(("icnale_country", metadata["country"] or ("ENS" if native else "unknown")))
        if metadata["native_control_group"]:
            groups.append(("native_control", metadata["native_control_group"]))
        for group in groups:
            assumed = metadata["writer_id_is_assumed"] or not metadata["writer_id"]
            trials[group].append((writer, verdict in AI_SOURCES, assumed))

    result: Breakdown = {}
    for (dimension, group), paragraphs in sorted(trials.items()):
        writers = {writer for writer, _, _ in paragraphs}
        accused = {writer for writer, flagged, _ in paragraphs if flagged}
        assumed = {writer for writer, _, proxy in paragraphs if proxy}
        n, k = len(writers), len(accused)
        paragraph_accused = sum(flagged for _, flagged, _ in paragraphs)
        upper = 1.0 if k == n else float(beta.ppf(0.95, k + 1, n - k))
        result.setdefault(dimension, {})[group] = FalseAccusationRate(
            k, n, k / n, upper, paragraph_accused, len(paragraphs),
            paragraph_accused / len(paragraphs), len(assumed),
        )
    return result


def _verdicts(
    scorer: Scorer, rows: Sequence[ParagraphRow], settings: DecisionSettings,
) -> list[Source]:
    scores = (
        scorer.score_rows(rows) if isinstance(scorer, ConfoundScorer)
        else scorer.score([row["text"] for row in rows])
    )
    if len(scores) != len(rows):
        raise ValueError("Scorer must return one score per Paragraph.")
    return [decide(score, settings)[0] for score in scores]


def _macro_f1(rows: Sequence[ParagraphRow], verdicts: Sequence[Source]) -> Fraction:
    actual = Counter(row["source"] for row in rows)
    predicted = Counter(verdicts)
    true_positive = Counter(
        verdict for row, verdict in zip(rows, verdicts, strict=True) if row["source"] == verdict
    )
    return sum(
        (Fraction(2 * true_positive[source], actual[source] + predicted[source])
         for source in SOURCES if actual[source] + predicted[source]),
        start=Fraction(),
    ) / len(SOURCES)


def evaluate(
    scorer: Scorer,
    frozen_dataset: FrozenDataset,
    eval_sets: Sequence[EvalSet],
    settings: DecisionSettings,
    *,
    confounds: Mapping[str, Scorer] | None = None,
    gate: PilotGateConfig | None = None,
) -> EvaluationReport:
    top_features: tuple[TfidfFeature, ...] = ()
    if gate is not None:
        if set(confounds or {}) != set(CONFOUND_NAMES) or not isinstance(scorer, FeatureAuditableScorer):
            raise ValueError("The pilot gate requires all confounds and a Scorer with a feature audit.")
        if gate.evaluation_set not in eval_sets or gate.evaluation_set in ("train", "validation"):
            raise ValueError("The pilot gate must use a requested held-out evaluation set.")
        top_features = tuple(scorer.top_features(gate.top_features_per_source))

    macro_f1: dict[EvalSet, float] = {}
    false_accusations: dict[EvalSet, Breakdown] = {}
    confound_macro_f1: dict[EvalSet, dict[str, float]] = {}
    margins: dict[EvalSet, float] = {}
    rules = None
    for split in eval_sets:
        rows = frozen_dataset.paragraphs_for(split)
        if not rows:
            raise ValueError(f"Evaluation split {split!r} contains no Paragraphs.")
        verdicts = _verdicts(scorer, rows, settings)
        model_f1 = _macro_f1(rows, verdicts)
        macro_f1[split] = float(model_f1)
        false_accusations[split] = _breakdown(rows, verdicts)
        baseline_f1 = {
            name: _macro_f1(rows, _verdicts(baseline, rows, settings))
            for name, baseline in (confounds or {}).items()
        }
        if baseline_f1:
            confound_macro_f1[split] = {name: float(value) for name, value in baseline_f1.items()}
            margins[split] = float(model_f1 - max(baseline_f1.values()))
        if gate is not None and gate.evaluation_set == split:
            cohorts = false_accusations[split].get("cohort", {})
            native, l2 = cohorts.get("native-control"), cohorts.get("L2")
            rules = pilot_rules(
                gate, model_f1, baseline_f1, top_features,
                Fraction(native.writer_accused, native.writer_trials) if native else None,
                Fraction(l2.writer_accused, l2.writer_trials) if l2 else None,
            )
    return EvaluationReport(macro_f1, false_accusations, confound_macro_f1, margins, rules, top_features)

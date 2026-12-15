from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from fractions import Fraction
from typing import Literal

from scipy.stats import beta

from .assessment import (
    Decision, DecisionSettings, Verdict, decide, decide_document, stage_one_decisions,
)
from .confounds import CONFOUND_NAMES, ConfoundScorer
from .dataset import FrozenDataset, ParagraphRow
from .generation import AI_SOURCES, SOURCES, AISource
from .pilot_rules import GateRule, PilotGateConfig, pilot_rules
from .scoring import ParagraphScore, Scorer
from .spliced import SplicedDocument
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


type FalseAccusationGapStatus = Literal[
    "measured", "both-zero", "native-zero", "l2-zero", "missing-cohort",
]


@dataclass(frozen=True)
class FalseAccusationGap:
    """Native-vs-L2 writer-level False-accusation comparison (ticket 17)."""
    native_writer_rate: float | None
    native_writer_upper_95: float | None
    l2_writer_rate: float | None
    l2_writer_upper_95: float | None
    # l2_writer_rate / native_writer_rate when both cohorts are present and native > 0;
    # 1.0 when both are zero; 0.0 when only L2 is zero; None when native is zero (L2 > 0)
    # or either cohort is absent.
    l2_to_native_ratio: float | None
    rate_difference: float | None
    status: FalseAccusationGapStatus


@dataclass(frozen=True)
class ScorerSummary:
    """Key evaluation metrics for one Scorer on an evaluation set."""
    macro_f1: float
    margin_over_best_confound: float | None
    inconclusive_rate: float
    false_accusation_gap: FalseAccusationGap
    false_accusations: Breakdown


@dataclass(frozen=True)
class AblationComparison:
    """Side-by-side main model vs ablation Scorer metrics on one evaluation set."""
    main: ScorerSummary
    ablations: dict[str, ScorerSummary]


def false_accusation_gap(breakdown: Breakdown) -> FalseAccusationGap:
    """Compute the native-vs-L2 False-accusation gap from a Breakdown."""
    cohorts = breakdown.get("cohort", {})
    native = cohorts.get("native-control")
    l2 = cohorts.get("L2")
    native_rate = native.writer_rate if native is not None else None
    native_upper = native.writer_upper_95 if native is not None else None
    l2_rate = l2.writer_rate if l2 is not None else None
    l2_upper = l2.writer_upper_95 if l2 is not None else None
    if native is None or l2 is None:
        return FalseAccusationGap(
            native_rate, native_upper, l2_rate, l2_upper, None, None, "missing-cohort",
        )
    diff = float(Fraction(l2.writer_accused, l2.writer_trials)
                 - Fraction(native.writer_accused, native.writer_trials))
    if native.writer_accused == 0 and l2.writer_accused == 0:
        return FalseAccusationGap(native_rate, native_upper, l2_rate, l2_upper, 1.0, diff, "both-zero")
    if native.writer_accused == 0:
        return FalseAccusationGap(native_rate, native_upper, l2_rate, l2_upper, None, diff, "native-zero")
    if l2.writer_accused == 0:
        return FalseAccusationGap(native_rate, native_upper, l2_rate, l2_upper, 0.0, diff, "l2-zero")
    ratio = float(
        Fraction(l2.writer_accused, l2.writer_trials)
        / Fraction(native.writer_accused, native.writer_trials)
    )
    return FalseAccusationGap(native_rate, native_upper, l2_rate, l2_upper, ratio, diff, "measured")


@dataclass(frozen=True)
class SmoothingComparison:
    """False-accusation and Spliced-document results with and without smoothing (ticket 13)."""
    false_accusations_without_smoothing: dict[EvalSet, Breakdown]
    false_accusations_with_smoothing: dict[EvalSet, Breakdown]
    macro_f1_without_smoothing: dict[EvalSet, float]
    macro_f1_with_smoothing: dict[EvalSet, float]
    inconclusive_rate_without_smoothing: dict[EvalSet, float]
    inconclusive_rate_with_smoothing: dict[EvalSet, float]
    spliced_without_smoothing: "dict[str, SplicedResult] | None" = None
    spliced_with_smoothing: "dict[str, SplicedResult] | None" = None


@dataclass(frozen=True)
class SplicedSmoothingComparison:
    """Spliced-document results side by side with and without smoothing (ticket 13)."""
    without_smoothing: "dict[str, SplicedResult]"
    with_smoothing: "dict[str, SplicedResult]"


@dataclass(frozen=True)
class IcnaleIsolation:
    """Verification that no ICNALE Paragraph appears in train or validation (ticket 15)."""
    isolated: bool
    train_paragraphs: int
    validation_paragraphs: int
    test_paragraphs: int
    eval_only_paragraphs: int


@dataclass(frozen=True)
class ReleaseCriterionConfig:
    """Configuration for the ICNALE release criterion check (ticket 15)."""
    min_writers: int = 300
    max_upper_95: float = 0.01
    evaluation_set: EvalSet | None = None

    def __post_init__(self) -> None:
        if self.min_writers < 1:
            raise ValueError("min_writers must be at least 1.")
        if not 0 < self.max_upper_95 <= 1:
            raise ValueError("max_upper_95 must be in (0, 1].")


@dataclass(frozen=True)
class ReleaseCriterion:
    """Release criterion verdict on ICNALE (evaluation only, >= 300 writers, 95% upper bound <= 1%)."""
    passed: bool
    evaluation_set: EvalSet | None
    min_writers: int
    max_upper_95: float
    icnale_isolation: IcnaleIsolation
    icnale_overall: FalseAccusationRate | None
    icnale_l2: FalseAccusationRate | None
    icnale_by_country: dict[str, FalseAccusationRate]
    native_controls: dict[str, FalseAccusationRate]
    reasons: tuple[str, ...] = ()


def check_icnale_isolation(frozen_dataset: FrozenDataset) -> IcnaleIsolation:
    """Confirm no ICNALE Paragraph appears in train or validation splits."""
    train = validation = test = 0
    eval_only_ids = set(frozen_dataset.test_slices.get("eval-only", ()))
    eval_only = 0
    for row in frozen_dataset.paragraphs:
        if row["metadata"]["corpus"] != "ICNALE":
            continue
        split = frozen_dataset.split_manifest.get(row["paragraph_id"])
        if split == "train":
            train += 1
        elif split == "validation":
            validation += 1
        elif split == "test":
            test += 1
        if row["paragraph_id"] in eval_only_ids:
            eval_only += 1
    return IcnaleIsolation(
        isolated=(train == 0 and validation == 0),
        train_paragraphs=train,
        validation_paragraphs=validation,
        test_paragraphs=test,
        eval_only_paragraphs=eval_only,
    )


@dataclass(frozen=True)
class EvaluationReport:
    macro_f1: dict[EvalSet, float]
    false_accusations: dict[EvalSet, Breakdown]
    confound_macro_f1: dict[EvalSet, dict[str, float]]
    margin_over_best_confound: dict[EvalSet, float]
    pilot_gate: dict[str, GateRule] | None
    top_tfidf_features: tuple[TfidfFeature, ...]
    # Share of Paragraphs given Inconclusive, per evaluation set (ticket 09).
    inconclusive_rate: dict[EvalSet, float] = field(default_factory=dict)
    # Side-by-side main vs ablation Scorer comparisons per evaluation set (ticket 17).
    ablation_comparisons: dict[EvalSet, AblationComparison] = field(default_factory=dict)
    # Spliced-document results under `settings`, when `spliced_documents` is passed to `evaluate`.
    spliced: "dict[str, SplicedResult] | None" = None
    # With vs without neighbour-score smoothing (ticket 13), populated when smoothing is configured.
    smoothing_comparison: SmoothingComparison | None = None
    # Release criterion verdict on ICNALE (ticket 15), populated for eval-only or release_check.
    release_criterion: ReleaseCriterion | None = None
    # Stress-test results (ticket 16), when `stress_items` is passed to `evaluate`.
    stress: "dict[str, StressResult] | None" = None


def _breakdown(rows: Sequence[ParagraphRow], verdicts: Sequence[Verdict]) -> Breakdown:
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


def _score_rows(scorer: Scorer, rows: Sequence[ParagraphRow]) -> Sequence[ParagraphScore]:
    scores = (
        scorer.score_rows(rows) if isinstance(scorer, ConfoundScorer)
        else scorer.score([row["text"] for row in rows])
    )
    if len(scores) != len(rows):
        raise ValueError("Scorer must return one score per Paragraph.")
    return scores


def _verdicts_from_scores(
    rows: Sequence[ParagraphRow],
    scores: Sequence[ParagraphScore],
    settings: DecisionSettings,
) -> list[Verdict]:
    if settings.smoothing is None:
        return [decide(row["text"], score, settings)[0] for row, score in zip(rows, scores, strict=True)]
    # Smooth per essay in document order, isolating each Source so Matched-triplet counterparts
    # from the same essay never cross-contaminate one another.
    groups: dict[tuple[str, str, str], list[int]] = defaultdict(list)
    for index, row in enumerate(rows):
        meta = row["metadata"]
        groups[(meta["corpus"], meta["essay_id"], row["source"])].append(index)
    verdicts: list[Verdict] = ["Inconclusive"] * len(rows)
    for indices in groups.values():
        ordered = sorted(indices, key=lambda i: (rows[i]["position"], i))
        decisions, _ = stage_one_decisions(
            [rows[i]["text"] for i in ordered],
            [scores[i] for i in ordered],
            settings,
        )
        for i, (verdict, _, _) in zip(ordered, decisions, strict=True):
            verdicts[i] = verdict
    return verdicts


def _verdicts(
    scorer: Scorer, rows: Sequence[ParagraphRow], settings: DecisionSettings,
) -> list[Verdict]:
    return _verdicts_from_scores(rows, _score_rows(scorer, rows), settings)


def _macro_f1(rows: Sequence[ParagraphRow], verdicts: Sequence[Verdict]) -> Fraction:
    # An Inconclusive Paragraph counts as a miss for its true Source.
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


def _release_criterion(
    frozen_dataset: FrozenDataset,
    eval_sets: Sequence[EvalSet],
    false_accusations: Mapping[EvalSet, Breakdown],
    rows_by_split: Mapping[EvalSet, Sequence[ParagraphRow]],
    verdicts_by_split: Mapping[EvalSet, Sequence[Verdict]],
    config: ReleaseCriterionConfig,
) -> ReleaseCriterion:
    isolation = check_icnale_isolation(frozen_dataset)
    if config.evaluation_set is not None:
        if config.evaluation_set not in eval_sets:
            raise ValueError(
                f"Release criterion evaluation set {config.evaluation_set!r} must be in eval_sets."
            )
        target: EvalSet | None = config.evaluation_set
    else:
        target = None
        for preferred in ("eval-only", "test", *eval_sets):
            if preferred in false_accusations and "ICNALE" in false_accusations[preferred].get("corpus", {}):
                target = preferred
                break
        if target is None and eval_sets:
            target = "eval-only" if "eval-only" in eval_sets else eval_sets[0]

    breakdown = false_accusations.get(target, {}) if target is not None else {}
    icnale_overall = breakdown.get("corpus", {}).get("ICNALE")
    icnale_by_country = dict(breakdown.get("icnale_country", {}))

    icnale_l2: FalseAccusationRate | None = None
    if target is not None and target in rows_by_split:
        l2_pairs = [
            (row, verdict)
            for row, verdict in zip(rows_by_split[target], verdicts_by_split[target], strict=True)
            if row["source"] == "Human"
            and row["metadata"]["corpus"] == "ICNALE"
            and row["metadata"]["role"] != "native-control"
            and not row["metadata"]["native_control_group"]
        ]
        if l2_pairs:
            l2_rows, l2_verdicts = zip(*l2_pairs, strict=True)
            icnale_l2 = _breakdown(l2_rows, l2_verdicts).get("overall", {}).get("all")

    native_controls: dict[str, FalseAccusationRate] = {}
    if "ENS" in icnale_by_country:
        native_controls["ENS"] = icnale_by_country["ENS"]
    for group, rate in breakdown.get("native_control", {}).items():
        native_controls[group] = rate
    if "test" in false_accusations and target != "test":
        for group, rate in false_accusations["test"].get("native_control", {}).items():
            native_controls.setdefault(group, rate)

    reasons: list[str] = []
    if not isolation.isolated:
        reasons.append(
            "ICNALE isolation failed: "
            f"{isolation.train_paragraphs} train and {isolation.validation_paragraphs} validation Paragraphs."
        )
    if icnale_overall is None:
        reasons.append("No ICNALE Human Paragraphs found in evaluated splits.")
    else:
        if icnale_overall.writer_trials < config.min_writers:
            reasons.append(
                f"Insufficient independent ICNALE writers: "
                f"{icnale_overall.writer_trials} < {config.min_writers}."
            )
        if icnale_overall.writer_upper_95 > config.max_upper_95:
            reasons.append(
                f"ICNALE 95% upper bound {icnale_overall.writer_upper_95:.4f} exceeds "
                f"{config.max_upper_95:.4f} "
                f"({icnale_overall.writer_accused}/{icnale_overall.writer_trials} writers accused)."
            )

    return ReleaseCriterion(
        passed=not reasons,
        evaluation_set=target,
        min_writers=config.min_writers,
        max_upper_95=config.max_upper_95,
        icnale_isolation=isolation,
        icnale_overall=icnale_overall,
        icnale_l2=icnale_l2,
        icnale_by_country=icnale_by_country,
        native_controls=native_controls,
        reasons=tuple(reasons),
    )


def evaluate(
    scorer: Scorer,
    frozen_dataset: FrozenDataset,
    eval_sets: Sequence[EvalSet],
    settings: DecisionSettings,
    *,
    confounds: Mapping[str, Scorer] | None = None,
    gate: PilotGateConfig | None = None,
    ablation_scorers: Mapping[str, Scorer] | None = None,
    ablation_settings: Mapping[str, DecisionSettings] | None = None,
    spliced_documents: Sequence[SplicedDocument] | None = None,
    release_check: bool | ReleaseCriterionConfig | None = None,
    stress_items: Sequence[Mapping[str, str]] | None = None,
) -> EvaluationReport:
    top_features: tuple[TfidfFeature, ...] = ()
    if gate is not None:
        if set(confounds or {}) != set(CONFOUND_NAMES) or not isinstance(scorer, FeatureAuditableScorer):
            raise ValueError("The pilot gate requires all confounds and a Scorer with a feature audit.")
        if gate.evaluation_set not in eval_sets or gate.evaluation_set in ("train", "validation"):
            raise ValueError("The pilot gate must use a requested held-out evaluation set.")
        top_features = tuple(scorer.top_features(gate.top_features_per_source))

    release_config: ReleaseCriterionConfig | None
    if isinstance(release_check, ReleaseCriterionConfig):
        release_config = release_check
    elif release_check is True or (release_check is None and "eval-only" in eval_sets):
        release_config = ReleaseCriterionConfig()
    else:
        release_config = None

    has_smoothing = settings.smoothing is not None
    unsmoothed_settings = replace(settings, smoothing=None) if has_smoothing else settings

    macro_f1: dict[EvalSet, float] = {}
    false_accusations: dict[EvalSet, Breakdown] = {}
    confound_macro_f1: dict[EvalSet, dict[str, float]] = {}
    margins: dict[EvalSet, float] = {}
    inconclusive: dict[EvalSet, float] = {}
    ablation_comparisons: dict[EvalSet, AblationComparison] = {}
    unsmoothed_macro_f1: dict[EvalSet, float] = {}
    unsmoothed_false_accusations: dict[EvalSet, Breakdown] = {}
    unsmoothed_inconclusive: dict[EvalSet, float] = {}
    rows_by_split: dict[EvalSet, Sequence[ParagraphRow]] = {}
    verdicts_by_split: dict[EvalSet, Sequence[Verdict]] = {}
    rules = None
    for split in eval_sets:
        rows = frozen_dataset.paragraphs_for(split)
        if not rows:
            raise ValueError(f"Evaluation split {split!r} contains no Paragraphs.")
        scores = _score_rows(scorer, rows)
        verdicts = _verdicts_from_scores(rows, scores, settings)
        rows_by_split[split] = rows
        verdicts_by_split[split] = verdicts
        model_f1 = _macro_f1(rows, verdicts)
        macro_f1[split] = float(model_f1)
        inconclusive[split] = sum(verdict == "Inconclusive" for verdict in verdicts) / len(rows)
        false_accusations[split] = _breakdown(rows, verdicts)
        if has_smoothing:
            raw_verdicts = _verdicts_from_scores(rows, scores, unsmoothed_settings)
            unsmoothed_macro_f1[split] = float(_macro_f1(rows, raw_verdicts))
            unsmoothed_inconclusive[split] = sum(v == "Inconclusive" for v in raw_verdicts) / len(rows)
            unsmoothed_false_accusations[split] = _breakdown(rows, raw_verdicts)
        # Confound baselines are uncalibrated 3-way classifiers; score them under the standard
        # uncalibrated 0.5 rule rather than the main model's calibrated abstention thresholds.
        confound_settings = DecisionSettings()
        baseline_f1 = {
            name: _macro_f1(rows, _verdicts(baseline, rows, confound_settings))
            for name, baseline in (confounds or {}).items()
        }
        best_baseline = max(baseline_f1.values()) if baseline_f1 else None
        if baseline_f1:
            confound_macro_f1[split] = {name: float(value) for name, value in baseline_f1.items()}
            assert best_baseline is not None
            margins[split] = float(model_f1 - best_baseline)
        if ablation_scorers:
            main_summary = ScorerSummary(
                macro_f1=macro_f1[split],
                margin_over_best_confound=margins.get(split),
                inconclusive_rate=inconclusive[split],
                false_accusation_gap=false_accusation_gap(false_accusations[split]),
                false_accusations=false_accusations[split],
            )
            ablations: dict[str, ScorerSummary] = {}
            for name, ablation_scorer in ablation_scorers.items():
                scorer_settings = (ablation_settings or {}).get(name, settings)
                ablation_verdicts = _verdicts(ablation_scorer, rows, scorer_settings)
                ablation_f1 = _macro_f1(rows, ablation_verdicts)
                ablation_fa = _breakdown(rows, ablation_verdicts)
                ablations[name] = ScorerSummary(
                    macro_f1=float(ablation_f1),
                    margin_over_best_confound=(
                        float(ablation_f1 - best_baseline) if best_baseline is not None else None
                    ),
                    inconclusive_rate=sum(v == "Inconclusive" for v in ablation_verdicts) / len(rows),
                    false_accusation_gap=false_accusation_gap(ablation_fa),
                    false_accusations=ablation_fa,
                )
            ablation_comparisons[split] = AblationComparison(main=main_summary, ablations=ablations)
        if gate is not None and gate.evaluation_set == split:
            cohorts = false_accusations[split].get("cohort", {})
            native, l2 = cohorts.get("native-control"), cohorts.get("L2")
            rules = pilot_rules(
                gate, model_f1, baseline_f1, top_features,
                Fraction(native.writer_accused, native.writer_trials) if native else None,
                Fraction(l2.writer_accused, l2.writer_trials) if l2 else None,
            )

    spliced_result: dict[str, SplicedResult] | None = None
    smoothing_comparison: SmoothingComparison | None = None
    if has_smoothing:
        spliced_without: dict[str, SplicedResult] | None = None
        if spliced_documents is not None:
            spliced_comp = evaluate_spliced_comparison(scorer, spliced_documents, settings)
            spliced_without = spliced_comp.without_smoothing
            spliced_result = spliced_comp.with_smoothing
        smoothing_comparison = SmoothingComparison(
            false_accusations_without_smoothing=unsmoothed_false_accusations,
            false_accusations_with_smoothing=false_accusations,
            macro_f1_without_smoothing=unsmoothed_macro_f1,
            macro_f1_with_smoothing=macro_f1,
            inconclusive_rate_without_smoothing=unsmoothed_inconclusive,
            inconclusive_rate_with_smoothing=inconclusive,
            spliced_without_smoothing=spliced_without,
            spliced_with_smoothing=spliced_result,
        )
    elif spliced_documents is not None:
        spliced_result = evaluate_spliced(scorer, spliced_documents, settings)

    release_criterion = (
        _release_criterion(
            frozen_dataset, eval_sets, false_accusations, rows_by_split, verdicts_by_split, release_config,
        )
        if release_config is not None
        else None
    )
    stress_result = evaluate_stress(scorer, stress_items, settings) if stress_items is not None else None

    return EvaluationReport(
        macro_f1, false_accusations, confound_macro_f1, margins, rules, top_features, inconclusive,
        ablation_comparisons=ablation_comparisons,
        spliced=spliced_result,
        smoothing_comparison=smoothing_comparison,
        release_criterion=release_criterion,
        stress=stress_result,
    )


@dataclass(frozen=True)
class SplicedResult:
    documents: int
    paragraphs: int
    paragraph_macro_f1: float
    inconclusive_rate: float
    # Share of AI Paragraphs given an AI Verdict of either family.
    ai_recall: float | None
    # Human Paragraphs given an AI Verdict, and the Documents they make False accusations in.
    paragraph_false_accusations: int
    human_paragraphs: int
    # Documents with at least one AI-flagged Paragraph. At k = 0 this is the Document-level
    # False-accusation rate, with its 95% upper bound.
    documents_flagged: int
    documents_flagged_upper_95: float
    # Among flagged Documents with AI text: the Stage 2 family is the inserted Source.
    document_family_correct: float | None
    # Among AI Paragraphs given an AI Verdict: the family after Stage 2, and each Paragraph's own
    # family before Stage 2, so the effect of pooling is visible.
    paragraph_family_correct: float | None
    own_family_correct: float | None


type SplicedEntry = tuple[SplicedDocument, list[Decision], AISource | None, list[ParagraphScore]]


def _spliced_result(entries: Sequence[SplicedEntry]) -> SplicedResult:
    truths: list[dict] = []
    verdicts: list[Verdict] = []
    family_hits = family_total = own_hits = 0
    paragraph_false = humans = flagged_documents = document_family_hits = document_family_total = 0
    ai_total = ai_flagged = 0
    for document, decisions, family, scores in entries:
        flagged = False
        for block, (verdict, _, _), score in zip(document.paragraphs, decisions, scores, strict=True):
            truths.append({"source": block.truth})
            verdicts.append(verdict)
            is_flagged = verdict in AI_SOURCES
            flagged = flagged or is_flagged
            if block.truth == "Human":
                humans += 1
                paragraph_false += is_flagged
                continue
            ai_total += 1
            if is_flagged:
                ai_flagged += 1
                family_total += 1
                family_hits += verdict == block.truth
                own = "Claude" if score.p_claude_given_ai >= 0.5 else "ChatGPT"
                own_hits += own == block.truth
        flagged_documents += flagged
        if flagged and document.source is not None:
            document_family_total += 1
            document_family_hits += family == document.source
    n = len(entries)
    return SplicedResult(
        documents=n, paragraphs=len(truths),
        paragraph_macro_f1=float(_macro_f1(truths, verdicts)),
        inconclusive_rate=sum(v == "Inconclusive" for v in verdicts) / len(verdicts),
        ai_recall=ai_flagged / ai_total if ai_total else None,
        paragraph_false_accusations=paragraph_false, human_paragraphs=humans,
        documents_flagged=flagged_documents,
        documents_flagged_upper_95=1.0 if flagged_documents == n
        else float(beta.ppf(0.95, flagged_documents + 1, n - flagged_documents)),
        document_family_correct=document_family_hits / document_family_total if document_family_total else None,
        paragraph_family_correct=family_hits / family_total if family_total else None,
        own_family_correct=own_hits / family_total if family_total else None,
    )


def _score_spliced_texts(
    scorer: Scorer, documents: Sequence[SplicedDocument],
) -> dict[str, ParagraphScore]:
    if not documents:
        raise ValueError("Spliced evaluation needs at least one Document.")
    texts = list(dict.fromkeys(block.text for document in documents for block in document.paragraphs))
    scored = scorer.score(texts)
    if len(scored) != len(texts):
        raise ValueError("Scorer must return one score per Paragraph.")
    return dict(zip(texts, scored, strict=True))


def _evaluate_spliced_from_scores(
    documents: Sequence[SplicedDocument],
    by_text: Mapping[str, ParagraphScore],
    settings: DecisionSettings,
) -> dict[str, SplicedResult]:
    entries = []
    for document in documents:
        paragraph_texts = [block.text for block in document.paragraphs]
        scores = [by_text[text] for text in paragraph_texts]
        decisions, family, _ = decide_document(paragraph_texts, scores, settings)
        entries.append((document, decisions, family, scores))

    groups: dict[str, list[SplicedEntry]] = defaultdict(list)
    for entry in entries:
        document = entry[0]
        groups[f"k={document.k}"].append(entry)
        mix = "none" if document.k == 0 else "all" if document.k == document.n else "some"
        groups[mix].append(entry)
    order = sorted((key for key in groups if key.startswith("k=")), key=lambda key: int(key[2:]))
    order += [key for key in ("none", "some", "all") if key in groups]
    return {key: _spliced_result(groups[key]) for key in order}


def evaluate_spliced(
    scorer: Scorer, documents: Sequence[SplicedDocument], settings: DecisionSettings,
) -> dict[str, SplicedResult]:
    """Paragraph- and Document-level results on Spliced documents (ticket 12).

    Keys: "k=<k>" for each k, and the mixes "none" (k = 0), "some" (0 < k < n) and "all" (k = n).
    Each distinct Paragraph text is scored once.
    """
    return _evaluate_spliced_from_scores(documents, _score_spliced_texts(scorer, documents), settings)


def evaluate_spliced_comparison(
    scorer: Scorer, documents: Sequence[SplicedDocument], settings: DecisionSettings,
) -> SplicedSmoothingComparison:
    """Spliced-document results side by side without and with smoothing (ticket 13).

    Each distinct Paragraph text is scored once.
    """
    by_text = _score_spliced_texts(scorer, documents)
    without = _evaluate_spliced_from_scores(documents, by_text, replace(settings, smoothing=None))
    with_smoothing = _evaluate_spliced_from_scores(documents, by_text, settings)
    return SplicedSmoothingComparison(without_smoothing=without, with_smoothing=with_smoothing)


@dataclass(frozen=True)
class StressResult:
    paragraphs: int
    verdicts: dict[str, int]
    # Share of Paragraphs given a Claude or ChatGPT Verdict, and Inconclusive.
    ai_share: float
    inconclusive_share: float


def evaluate_stress(
    scorer: Scorer, items: Sequence[Mapping[str, str]], settings: DecisionSettings,
) -> dict[str, StressResult]:
    """Verdict distributions on Stress-test Paragraphs (ticket 16).

    Each item has "text", "set" (such as "polished", or "original" for the unpolished Paragraph)
    and "cohort". Results are grouped by set and by set and cohort, so polished L2 and polished
    native writing are reported separately. Each distinct text is scored once.
    """
    if not items:
        raise ValueError("Stress evaluation needs at least one Paragraph.")
    texts = list(dict.fromkeys(item["text"] for item in items))
    scored = dict(zip(texts, scorer.score(texts), strict=True))
    groups: dict[str, list[Verdict]] = defaultdict(list)
    for item in items:
        verdict = decide(item["text"], scored[item["text"]], settings)[0]
        groups[item["set"]].append(verdict)
        groups[f"{item['set']} {item['cohort']}"].append(verdict)
    return {
        name: StressResult(
            len(verdicts), dict(Counter(verdicts)),
            sum(v in AI_SOURCES for v in verdicts) / len(verdicts),
            sum(v == "Inconclusive" for v in verdicts) / len(verdicts),
        )
        for name, verdicts in sorted(groups.items())
    }

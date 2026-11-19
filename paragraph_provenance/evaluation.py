from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass

from scipy.stats import beta
from sklearn.metrics import f1_score

from .assessment import DecisionSettings, decide
from .dataset import FrozenDataset, ParagraphRow
from .generation import AI_SOURCES, SOURCES, Source
from .scoring import Scorer
from .splits import Split


@dataclass(frozen=True)
class FalseAccusationRate:
    writer_accused: int
    writer_trials: int
    writer_rate: float
    writer_upper_95: float
    paragraph_accused: int
    paragraph_trials: int
    paragraph_rate: float


type Breakdown = dict[str, dict[str, FalseAccusationRate]]


@dataclass(frozen=True)
class EvaluationReport:
    macro_f1: dict[Split, float]
    false_accusations: dict[Split, Breakdown]


def _breakdown(rows: Sequence[ParagraphRow], verdicts: Sequence[Source]) -> Breakdown:
    trials = defaultdict(list)
    for row, verdict in zip(rows, verdicts, strict=True):
        if row["source"] != "Human":
            continue
        metadata = row["metadata"]
        corpus = metadata["corpus"]
        writer = (corpus, metadata["writer_id"], None if metadata["writer_id"] else metadata["essay_id"])
        cohort = "native-control" if metadata["role"] == "native-control" else "L2"
        length = len(row["text"].split())
        length_bin = "1-49" if length < 50 else "50-99" if length < 100 else "100+"
        groups = [
            ("overall", "all"), ("corpus", corpus), ("cohort", cohort),
            ("length_bin", length_bin),
        ]
        if corpus == "ICNALE":
            groups.append(("icnale_country", metadata["country"] or "unknown"))
        if metadata["native_control_group"]:
            groups.append(("native_control", metadata["native_control_group"]))
        for group in groups:
            trials[group].append((writer, verdict in AI_SOURCES))

    result: Breakdown = {}
    for (dimension, group), paragraphs in sorted(trials.items()):
        writers = {writer for writer, _ in paragraphs}
        accused = {writer for writer, flagged in paragraphs if flagged}
        n, k = len(writers), len(accused)
        paragraph_accused = sum(flagged for _, flagged in paragraphs)
        upper = 1.0 if k == n else float(beta.ppf(0.95, k + 1, n - k))
        result.setdefault(dimension, {})[group] = FalseAccusationRate(
            k, n, k / n, upper, paragraph_accused, len(paragraphs),
            paragraph_accused / len(paragraphs),
        )
    return result


def evaluate(
    scorer: Scorer,
    frozen_dataset: FrozenDataset,
    eval_sets: Sequence[Split],
    settings: DecisionSettings,
) -> EvaluationReport:
    macro_f1: dict[Split, float] = {}
    false_accusations: dict[Split, Breakdown] = {}
    for split in eval_sets:
        rows = frozen_dataset.paragraphs_for(split)
        if not rows:
            raise ValueError(f"Evaluation split {split!r} contains no Paragraphs.")
        scores = scorer.score([row["text"] for row in rows])
        if len(scores) != len(rows):
            raise ValueError("Scorer must return one score per Paragraph.")
        verdicts = [decide(score, settings)[0] for score in scores]
        macro_f1[split] = float(f1_score(
            [row["source"] for row in rows], verdicts, labels=list(SOURCES),
            average="macro", zero_division=0,
        ))
        false_accusations[split] = _breakdown(rows, verdicts)
    return EvaluationReport(macro_f1, false_accusations)

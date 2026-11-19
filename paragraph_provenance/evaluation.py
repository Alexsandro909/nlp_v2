from collections.abc import Sequence
from dataclasses import dataclass

from sklearn.metrics import f1_score

from .assessment import DecisionSettings, decide
from .dataset import FrozenDataset
from .generation import SOURCES
from .scoring import Scorer
from .splits import Split


@dataclass(frozen=True)
class EvaluationReport:
    macro_f1: dict[Split, float]


def evaluate(
    scorer: Scorer,
    frozen_dataset: FrozenDataset,
    eval_sets: Sequence[Split],
    settings: DecisionSettings,
) -> EvaluationReport:
    macro_f1: dict[Split, float] = {}
    for split in eval_sets:
        rows = [
            row for row in frozen_dataset.paragraphs
            if not row["not_assessed"] and frozen_dataset.split_manifest[row["paragraph_id"]] == split
        ]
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
    return EvaluationReport(macro_f1)

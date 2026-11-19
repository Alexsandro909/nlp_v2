from collections.abc import Sequence
from dataclasses import dataclass

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, make_pipeline

from .assessment import DecisionSettings
from .dataset import FrozenDataset
from .evaluation import evaluate
from .generation import SOURCES
from .scoring import ParagraphScore, Scorer


@dataclass(frozen=True)
class _TfidfScorer:
    pipeline: Pipeline

    def score(self, paragraphs: Sequence[str]) -> Sequence[ParagraphScore]:
        if not paragraphs:
            return ()
        classes = list(self.pipeline.classes_)
        claude = classes.index("Claude")
        chatgpt = classes.index("ChatGPT")
        scores = []
        for probabilities in self.pipeline.predict_proba(paragraphs):
            p_claude = float(probabilities[claude])
            p_ai = p_claude + float(probabilities[chatgpt])
            scores.append(ParagraphScore(p_ai, p_claude / p_ai if p_ai else 0.5))
        return scores


def train_tfidf(dataset: FrozenDataset) -> Scorer:
    """Fit on train and select regularization by validation macro-F1."""
    train = [
        row for row in dataset.paragraphs
        if not row["not_assessed"] and dataset.split_manifest[row["paragraph_id"]] == "train"
    ]
    texts = [row["text"] for row in train]
    sources = [row["source"] for row in train]
    if set(sources) != set(SOURCES):
        raise ValueError("Training requires Paragraphs from all three Sources.")

    has_validation = any(
        not row["not_assessed"] and dataset.split_manifest[row["paragraph_id"]] == "validation"
        for row in dataset.paragraphs
    )
    best_scorer = None
    best_f1 = -1.0
    for strength in (1.0, 0.1, 10.0) if has_validation else (1.0,):
        pipeline = make_pipeline(
            TfidfVectorizer(token_pattern=r"(?u)\b\w+\b"),
            LogisticRegression(C=strength, max_iter=1000),
        )
        pipeline.fit(texts, sources)
        scorer = _TfidfScorer(pipeline)
        if not has_validation:
            return scorer
        f1 = evaluate(scorer, dataset, ("validation",), DecisionSettings()).macro_f1["validation"]
        if f1 > best_f1:
            best_scorer, best_f1 = scorer, f1
    assert best_scorer is not None
    return best_scorer

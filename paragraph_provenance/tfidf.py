from collections.abc import Sequence
from dataclasses import dataclass

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, make_pipeline

from .assessment import DecisionSettings
from .dataset import FrozenDataset
from .evaluation import evaluate
from .generation import SOURCES
from .scoring import ParagraphScore, source_scores
from .tfidf_features import TfidfFeature, tokenize


@dataclass(frozen=True)
class TfidfScorer:
    pipeline: Pipeline

    def score(self, paragraphs: Sequence[str]) -> Sequence[ParagraphScore]:
        if not paragraphs:
            return ()
        return source_scores(self.pipeline.classes_, self.pipeline.predict_proba(paragraphs))

    def top_features(self, count: int) -> tuple[TfidfFeature, ...]:
        vectorizer, model = self.pipeline.steps
        terms = vectorizer[1].get_feature_names_out()
        features = []
        for source, coefficients in zip(model[1].classes_, model[1].coef_, strict=True):
            ranked = sorted(zip(terms, coefficients, strict=True), key=lambda item: (-abs(item[1]), item[0]))
            features.extend(TfidfFeature(str(source), token, float(weight)) for token, weight in ranked[:count])
        return tuple(features)


def train_tfidf(dataset: FrozenDataset) -> TfidfScorer:
    """Fit on train and select regularization by validation macro-F1."""
    train = dataset.paragraphs_for("train")
    texts = [row["text"] for row in train]
    sources = [row["source"] for row in train]
    if set(sources) != set(SOURCES):
        raise ValueError("Training requires Paragraphs from all three Sources.")

    has_validation = bool(dataset.paragraphs_for("validation"))
    best_scorer = None
    best_f1 = -1.0
    for strength in (1.0, 0.1, 10.0) if has_validation else (1.0,):
        pipeline = make_pipeline(
            TfidfVectorizer(tokenizer=tokenize, token_pattern=None),
            LogisticRegression(C=strength, max_iter=1000),
        )
        pipeline.fit(texts, sources)
        scorer = TfidfScorer(pipeline)
        if not has_validation:
            return scorer
        f1 = evaluate(scorer, dataset, ("validation",), DecisionSettings()).macro_f1["validation"]
        if f1 > best_f1:
            best_scorer, best_f1 = scorer, f1
    assert best_scorer is not None
    return best_scorer

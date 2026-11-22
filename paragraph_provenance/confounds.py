from collections.abc import Sequence
from dataclasses import dataclass

from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

from .dataset import FrozenDataset, ParagraphRow
from .generation import SOURCES
from .scoring import ParagraphScore, Scorer, source_scores
from .text import register_features


def _length(text: str) -> dict[str, int]:
    return {"words": len(text.split())}


def _topic(row: ParagraphRow) -> dict[str, str]:
    metadata = row["metadata"]
    return {
        key: value for key in ("prompt", "discipline", "genre")
        if (value := metadata[key])
    }


_TEXT_FEATURES = {"length": _length, "register_readability": register_features}
CONFOUND_NAMES = (*_TEXT_FEATURES, "topic")
_TOPIC_DEFAULT = {"intercept": 1}


@dataclass(frozen=True)
class ConfoundScorer:
    name: str
    pipeline: Pipeline

    def score(self, paragraphs: Sequence[str]) -> Sequence[ParagraphScore]:
        if self.name == "topic":
            # Bare text has no known assignment metadata. Use the intercept.
            return self._score_features([_TOPIC_DEFAULT for _ in paragraphs])
        features = _TEXT_FEATURES[self.name]
        return self._score_features([features(text) for text in paragraphs])

    def score_rows(self, rows: Sequence[ParagraphRow]) -> Sequence[ParagraphScore]:
        if self.name == "topic":
            return self._score_features([_topic(row) | _TOPIC_DEFAULT for row in rows])
        return self.score([row["text"] for row in rows])

    def _score_features(self, features: list[dict]) -> Sequence[ParagraphScore]:
        if not features:
            return ()
        return source_scores(self.pipeline.classes_, self.pipeline.predict_proba(features))


def train_confounds(dataset: FrozenDataset) -> dict[str, Scorer]:
    train = dataset.paragraphs_for("train")
    sources = [row["source"] for row in train]
    if set(sources) != set(SOURCES):
        raise ValueError("Training requires Paragraphs from all three Sources.")

    scorers: dict[str, Scorer] = {}
    for name, feature in _TEXT_FEATURES.items():
        pipeline = make_pipeline(
            DictVectorizer(), StandardScaler(with_mean=False), LogisticRegression(max_iter=1000),
        )
        pipeline.fit([feature(row["text"]) for row in train], sources)
        scorers[name] = ConfoundScorer(name, pipeline)
    # Keep one constant column so training also works when all topic metadata is missing.
    pipeline = make_pipeline(DictVectorizer(), LogisticRegression(max_iter=1000))
    pipeline.fit([_topic(row) | _TOPIC_DEFAULT for row in train], sources)
    scorers["topic"] = ConfoundScorer("topic", pipeline)
    return scorers

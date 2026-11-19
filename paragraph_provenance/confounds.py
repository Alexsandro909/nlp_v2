import re
from collections.abc import Sequence
from dataclasses import dataclass

from sklearn.feature_extraction import DictVectorizer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

from .dataset import FrozenDataset, ParagraphRow
from .generation import SOURCES
from .scoring import ParagraphScore, Scorer, source_scores


def _length(text: str) -> dict[str, int]:
    return {"words": len(text.split())}


def _register_readability(text: str) -> dict[str, float]:
    words = re.findall(r"\b\w+\b", text.lower())
    count = max(1, len(words))
    lengths = [len(part.split()) for part in re.split(r"[.!?]+", text) if part.strip()]
    sentence_count = max(1, len(lengths))
    mean = sum(lengths) / sentence_count
    characters_per_word = sum(map(len, words)) / count
    return {
        "mean_sentence_length": mean,
        "sentence_length_variance": sum((length - mean)**2 for length in lengths) / sentence_count,
        "type_token_ratio": len(set(words)) / count,
        "function_word_ratio": sum(word in ENGLISH_STOP_WORDS for word in words) / count,
        "characters_per_word": characters_per_word,
        "automated_readability_index": 4.71 * characters_per_word + 0.5 * mean - 21.43,
    }


def _topic(row: ParagraphRow) -> dict[str, str]:
    metadata = row["metadata"]
    return {
        key: value for key in ("prompt", "discipline", "genre")
        if (value := metadata[key])
    }


_TEXT_FEATURES = {"length": _length, "register_readability": _register_readability}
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

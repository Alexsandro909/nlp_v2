import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

from .scoring import Scorer


# Retain residual artifact tokens during vectorization so the audit can see them.
_ARTIFACT = (
    r"\b(?:generic_\w+|anon_\w+|student_\w+|[a-z]+(?:_[a-z0-9]+)*_name)\b"
    r"|@[a-z]+\d*|\[(?:\*\*[^\]\n]+\*\*|(?:anon|name|place)[^\]\n]*)\]"
    r"|</?[a-z][\w:-]*(?:\s+[^<>\n]*)?\s*/?>|<[?*]>"
    r"|&(?:[a-z]+|#\d+|#x[\da-f]+);"
    r"|!?\[[^\]\n]+\](?:\([^\n)]*\)|\[[^\]\n]*\])"
    r"|(?m:^[ \t]*(?:#{1,6}|[-*+]|\d{1,3}[.)])(?=\s)|^[ \t]*>)"
    r"|[\u2022`]|\*{1,3}|_{2,3}|~~+"
)
_ARTIFACT_TOKEN = re.compile(_ARTIFACT, re.IGNORECASE)
_TOKENS = re.compile(rf"{_ARTIFACT}|\b\w+\b", re.IGNORECASE)


@dataclass(frozen=True)
class TfidfFeature:
    source: str
    token: str
    coefficient: float


@runtime_checkable
class FeatureAuditableScorer(Scorer, Protocol):
    def top_features(self, count: int) -> Sequence[TfidfFeature]: ...


def tokenize(text: str) -> list[str]:
    return [match.strip() for match in _TOKENS.findall(text)]


def is_artifact(token: str) -> bool:
    return bool(_ARTIFACT_TOKEN.fullmatch(token) or re.fullmatch(r"#{1,6}|[-+>]|\d{1,3}[.)]", token))

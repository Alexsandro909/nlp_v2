import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

from .scoring import Scorer


# Require an attribute assignment or a recognized HTML boolean attribute.
# Bare words after a tag name would turn comparisons such as x<y and y>z into tags.
_HTML_ATTRIBUTE = (
    r"""(?:[a-z_:][\w:.-]*[ \t]*=[ \t]*(?:"[^"<>\n]*"|'[^'<>\n]*'|[^\s"'=<>\x60]+)"""
    r"|checked|disabled|hidden|multiple|open|readonly|required|selected)"
)
_HTML_TAG = rf"</?[a-z][a-z0-9:-]*(?:[ \t]+{_HTML_ATTRIBUTE})*[ \t]*/?>"
_ICLE_ID = r"\bicle-[a-z]{2}-[a-z]{3}-\d{4}(?:\.\d+)?\b"

# Retain residual artifact tokens during vectorization so the audit can see them.
_ARTIFACT = (
    r"(?<!\w)_{1,3}[^_\s](?:[^_\n]*?[^_\s])?_{1,3}(?!\w)"
    r"|\b(?:generic_\w+|anon_\w+|student_\w+|[a-z]+(?:_[a-z0-9]+)*_name)\b"
    r"|\[(?:generic|anon)[ \t]+(?:name|person|place)\]"
    rf"|<{_ICLE_ID}>|{_ICLE_ID}"
    r"|@[a-z]+\d*|\[(?:\*\*[^\]\n]+\*\*|(?:anon|name|place)[^\]\n]*)\]"
    rf"|<!--[\s\S]*?-->|<!--|-->|{_HTML_TAG}|<[?*]>"
    r"|&(?:[a-z]+|#\d+|#x[\da-f]+);"
    r"|!?\[[^\]\n]+\](?:\((?:[^()\n]|\([^()\n]*\))*\)|\[[^\]\n]*\])"
    r"|\[[^\[\]\n]+\]:[ \t]*(?:<[^<>\n]+>|[^\s<>]+)"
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

import re
import unicodedata
from dataclasses import dataclass


# Increment whenever segmentation or normalization changes.
PREPROCESSING_VERSION = 2


@dataclass(frozen=True)
class Block:
    text: str
    kind: str = "paragraph"

    @property
    def not_assessed(self) -> bool:
        return self.kind != "paragraph"


def _reference_entry(line: str) -> bool:
    return bool(re.match(
        r"^[A-Z][\w'-]+,\s*(?:[A-Z]\.\s*)+.*\b(?:19|20)\d{2}\b", line
    ) or re.match(r"^[A-Z][\w &.'-]+\.\s*\((?:19|20)\d{2}\)", line))


def _title(line: str) -> bool:
    words = line.split()
    return (1 < len(words) <= 7 and not re.search(r"[.!?:;]$", line)
            and all(word[0].isupper() or word.lower() in
                    {'a', 'an', 'and', 'of', 'the', 'to', 'in', 'for'} for word in words))


def segment(document: str) -> tuple[Block, ...]:
    blocks = []
    for line in document.splitlines():
        line = line.strip()
        if not line:
            continue
        if re.fullmatch(r"(?:#{1,6}\s+)?(?:references|bibliography|works cited)\s*:?", line, re.I):
            kind = "heading"
        elif (re.match(r"^#{1,6}\s+", line)
              or re.fullmatch(r"(?:introduction|conclusion|appendix)\s*:?", line, re.I)
              or _title(line)):
            kind = "heading"
        elif re.match(r"^>\s*", line):
            kind = "block quote"
        elif _reference_entry(line):
            kind = "reference entry"
        elif re.match(r"^(?:[-*+•–—]\s+|\d{1,3}[.)]\s+)", line):
            kind = "bullet item"
        else:
            kind = "paragraph"
        blocks.append(Block(line, kind))
    return tuple(blocks)


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)
    text = re.sub(r"!?\[([^]]+)\]\((?:[^()]|\([^()]*\))*\)", r"\1", text)
    text = re.sub(
        r"\b(?:(?i:Generic_\w+|ANON_\w+|STUDENT_\w+)|[A-Z]+(?:_[A-Z0-9]+)*_NAME)\b"
        r"|@[A-Za-z]+\d*|</?[A-Za-z?][^>]*>|\[(?:\*\*[^]]+\*\*|(?i:anon|name|place)[^]]*)\]",
        "", text,
    )
    text = text.translate(str.maketrans({"‘": "'", "’": "'", "“": '"', "”": '"',
                                         "‐": "-", "‑": "-", "‒": "-", "–": "-",
                                         "—": "-", "―": "-", "−": "-"}))
    text = "".join("-" if unicodedata.category(char) == "Pd" else char for char in text)
    text = re.sub(r"(?m)^\s*(?:#{1,6}\s+|>\s*|[-*+•–—]\s+|\d{1,3}[.)]\s+)", "", text)
    text = re.sub(r"[*_~`]", "", text)
    return " ".join(text.split())

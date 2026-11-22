import re
import unicodedata
from dataclasses import dataclass

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS


# Increment whenever segmentation or normalization changes.
PREPROCESSING_VERSION = 6

_CORPUS_MARKER = re.compile(r"<(?:/?quote|R|\?|\*|blank)>")
_LINK_DEFINITION = re.compile(
    r"""\[[^\[\]]+\]:[ \t]*(?:<[^<>\n]*>|[^\s<>]+)"""
    r"""(?:[ \t]+(?:"[^"]*"|'[^']*'|\([^)]*\)))?"""
)


@dataclass(frozen=True)
class Block:
    text: str
    kind: str = "paragraph"

    @property
    def not_assessed(self) -> bool:
        return self.kind != "paragraph"


# Wrapped lines of a reference entry: retrieval notes, sources, volumes and URLs.
_CITATION_LINE = re.compile(
    r"\bRetrieved\b|\bIn:\s|\bvol\.\s*\d|https?://|www\.|\bANON_URL\w*|\.html?\b|\bdoi:|\(n\.d\.\)",
    re.IGNORECASE,
)


def _reference_entry(line: str) -> bool:
    return bool(re.match(
        r"^[A-Z][\w'-]+,\s*(?:[A-Z]\.\s*)+.*(?:\b(?:19|20)\d{2}\b|\(n\.d\.\))", line
    ) or re.match(r"^[A-Z][\w &.'-]+\.\s*\((?:(?:19|20)\d{2}|n\.d\.)\)", line))


def _reference_continuation(line: str) -> bool:
    """Inside a references section: a citation fragment, or a line that does not end a sentence."""
    return bool(_CITATION_LINE.search(line) or not re.search(r"[.!?][\"')]?$", line))


def _title(line: str) -> bool:
    words = line.split()
    return (1 < len(words) <= 7 and not re.search(r"[.!?:;]$", line)
            and all(word[0].isupper() or word.lower() in
                    {'a', 'an', 'and', 'of', 'the', 'to', 'in', 'for'} for word in words))


def segment(document: str) -> tuple[Block, ...]:
    blocks = []
    in_references = False
    for line in document.splitlines():
        line = line.strip()
        if not line:
            continue
        if re.fullmatch(r"(?:#{1,6}\s+)?(?:references|bibliography|works cited)\s*:?", line, re.I):
            kind = "heading"
            in_references = True
        elif (re.match(r"^#{1,6}\s+", line)
              or re.fullmatch(r"(?:introduction|conclusion|appendix)\s*:?", line, re.I)
              or (_title(line) and not in_references)):
            kind = "heading"
            in_references = False
        elif re.match(r"^>\s*", line):
            kind = "block quote"
        elif (_LINK_DEFINITION.fullmatch(line) or _reference_entry(line)
              or (in_references and _reference_continuation(line))):
            kind = "reference entry"
        elif re.match(r"^(?:[-*+•–—]\s+|\d{1,3}[.)]\s+)", line):
            kind = "bullet item"
        else:
            kind = "paragraph"
        blocks.append(Block(line, kind))
    return tuple(blocks)


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)
    text = "\n".join(
        line for line in text.splitlines() if not _LINK_DEFINITION.fullmatch(line.strip())
    )
    text = re.sub(
        r"!?\[([^\[\]\n]+)\](?:\((?:[^()\n]|\([^()\n]*\))*\)|\[[^\[\]\n]*\])",
        r"\1", text,
    )
    text = _CORPUS_MARKER.sub("", text)
    text = re.sub(
        r"\b(?:(?i:Generic_\w+|ANON_\w+|STUDENT_\w+)|[A-Z]+(?:_[A-Z0-9]+)*_NAME)\b"
        r"|@[A-Za-z]+\d*|\[(?:\*\*[^]]+\*\*|(?i:anon|name|place)[^]]*)\]",
        "", text,
    )
    text = text.translate(str.maketrans({"‘": "'", "’": "'", "“": '"', "”": '"',
                                         "‐": "-", "‑": "-", "‒": "-", "–": "-",
                                         "—": "-", "―": "-", "−": "-"}))
    text = "".join("-" if unicodedata.category(char) == "Pd" else char for char in text)
    text = re.sub(r"(?m)^\s*(?:#{1,6}\s+|>\s*|[-*+•–—]\s+|\d{1,3}[.)]\s+)+", "", text)
    text = re.sub(r"[*_~`]", "", text)
    return " ".join(text.split())


def sentence_lengths(text: str) -> tuple[int, ...]:
    """Word count of each sentence, splitting at runs of . ! or ?"""
    return tuple(len(part.split()) for part in re.split(r"[.!?]+", text) if part.strip())


def register_features(text: str) -> dict[str, float]:
    """Register/readability features: what the register confound baseline sees, and what
    best-of-n selection matches against the Human Paragraph (ticket 31)."""
    words = re.findall(r"\b\w+\b", text.lower())
    count = max(1, len(words))
    lengths = sentence_lengths(text)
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


def has_word(text: str) -> bool:
    """Require at least one alphanumeric character in normalized prose."""
    return any(char.isalnum() for char in text)


def prepare_blocks(document: str) -> tuple[tuple[Block, str], ...]:
    """Pair blocks with normalized scoring text, retaining the original for display."""
    prepared = []
    for block in segment(document):
        text = block.text if block.not_assessed else normalize(block.text)
        if not block.not_assessed and not has_word(text):
            block = Block(block.text, "empty-after-normalization")
            text = block.text
        prepared.append((block, text))
    return tuple(prepared)

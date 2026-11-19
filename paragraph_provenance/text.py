import re
import unicodedata
from dataclasses import dataclass


@dataclass(frozen=True)
class Block:
    text: str
    kind: str = "paragraph"

    @property
    def not_assessed(self) -> bool:
        return self.kind != "paragraph"


def segment(document: str) -> tuple[Block, ...]:
    blocks = []
    references = False
    for line in document.splitlines():
        line = line.strip()
        if not line:
            continue
        if re.fullmatch(r"(?:#{1,6}\s+)?(?:references|bibliography|works cited)\s*:??", line, re.I):
            kind = "heading"
            references = True
        elif re.match(r"^#{1,6}\s+", line) or re.fullmatch(r"(?:introduction|conclusion|appendix)\s*:??", line, re.I):
            kind = "heading"
            references = False
        elif re.match(r"^>\s*", line):
            kind = "block quote"
        elif re.match(r"^(?:[-*+•]\s+|\d+[.)]\s+)", line):
            kind = "reference entry" if references else "bullet item"
        elif references or re.match(r"^[\w'-]+,\s*(?:[A-Z]\.|[A-Z][\w'-]+).*\b(?:19|20)\d{2}\b", line):
            kind = "reference entry"
        else:
            kind = "paragraph"
        blocks.append(Block(line, kind))
    return tuple(blocks)


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)
    text = re.sub(r"!?\[([^]]+)\]\([^)]+\)", r"\1", text)
    text = re.sub(r"\b(?:Generic_\w+|ANON_\w+|STUDENT_\w+)\b|@[A-Za-z]+\d*|<[^>]*(?:anon|name|place)[^>]*>|\[(?:\*\*[^]]+\*\*|(?:anon|name|place)[^]]*)\]", "", text, flags=re.I)
    text = text.translate(str.maketrans({"‘": "'", "’": "'", "“": '"', "”": '"', "–": "-", "—": "-", "−": "-"}))
    text = re.sub(r"(?m)^\s*(?:#{1,6}\s+|>\s*|[-*+•]\s+|\d+[.)]\s+)", "", text)
    text = re.sub(r"[*_~`]", "", text)
    return " ".join(text.split())

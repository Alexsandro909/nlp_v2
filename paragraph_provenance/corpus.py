from dataclasses import dataclass
from typing import Literal, TypedDict


class DocumentMetadata(TypedDict):
    corpus: str
    writer_id: str
    essay_id: str
    prompt_id: str | None
    prompt: str | None
    discipline: str | None
    genre: str | None
    l1: str | None
    country: str | None
    collection_period: str
    role: Literal["train", "native-control", "eval-only"]


@dataclass(frozen=True)
class KnownHumanDocument:
    text: str
    metadata: DocumentMetadata

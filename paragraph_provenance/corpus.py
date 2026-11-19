from dataclasses import dataclass
from pathlib import Path
from typing import Literal, TypedDict


RAW_CORPORA = Path(__file__).resolve().parents[1] / "corpora" / "raw"
type CorpusRole = Literal["train", "native-control", "eval-only"]


class DocumentMetadata(TypedDict):
    """Corpus-scoped IDs and provenance. None marks unavailable metadata."""

    corpus: str
    writer_id: str | None
    writer_id_is_assumed: bool  # True when an essay ID stands in for a writer ID.
    essay_id: str
    prompt_id: str | None
    prompt: str | None
    discipline: str | None
    genre: str | None
    l1: str | None
    country: str | None
    collection_period: str
    role: CorpusRole
    draft_version: int | None
    native_control_group: str | None  # ICNALE ENS subgroup or PERSUADE non-ELL.
    ell_status: Literal["Yes", "No"] | None


@dataclass(frozen=True)
class KnownHumanDocument:
    text: str
    metadata: DocumentMetadata

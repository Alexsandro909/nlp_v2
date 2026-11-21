from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date, datetime
from hashlib import sha256
from pathlib import Path
from typing import Literal, TypedDict

from .text import normalize, segment


RAW_CORPORA = Path(__file__).resolve().parents[1] / "corpora" / "raw"
type CorpusRole = Literal["train", "native-control", "eval-only"]
# One scale across corpora, mapped from each corpus's own level or score.
type Proficiency = Literal["basic", "intermediate", "advanced"]
_CUTOFF = date(2022, 11, 1)
_DATE_FIELDS = ("collection_date", "written_date", "created_date", "date")


class DocumentMetadata(TypedDict):
    """Corpus-scoped IDs and provenance. None marks unavailable metadata."""

    corpus: str
    writer_id: str | None
    writer_id_is_assumed: bool  # True when an essay ID stands in for a writer ID.
    essay_id: str
    content_hash: str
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
    proficiency: Proficiency | None


@dataclass(frozen=True)
class KnownHumanDocument:
    text: str
    metadata: DocumentMetadata


def document_content_hash(text: str) -> str:
    """Hash the normalized prose that can enter training, ignoring paragraph breaks."""
    canonical = " ".join(
        prose for block in segment(text)
        if not block.not_assessed and (prose := normalize(block.text))
    )
    return sha256(canonical.encode("utf-8")).hexdigest() if canonical else ""


def score_proficiency(value: str | None, basic_max: float, advanced_min: float) -> Proficiency | None:
    """Band a numeric corpus score; None when the score is missing or not a number."""
    try:
        score = float((value or "").strip())
    except ValueError:
        return None
    return "basic" if score <= basic_max else "advanced" if score >= advanced_min else "intermediate"


def row_collection_date(row: Mapping[str, str | None], document_id: str) -> str | None:
    """Validate every supplied ISO writing date and retain the latest."""
    latest: date | None = None
    for field in _DATE_FIELDS:
        value = (row.get(field) or "").strip()
        if not value:
            continue
        try:
            collected = datetime.fromisoformat(value).date()
        except ValueError as error:
            raise ValueError(f"{document_id} has an invalid ISO {field}: {value!r}.") from error
        if collected >= _CUTOFF:
            raise ValueError(
                f"{document_id} has {field} {value!r} on or after {_CUTOFF.isoformat()}."
            )
        latest = max(latest or collected, collected)
    return latest.isoformat() if latest is not None else None

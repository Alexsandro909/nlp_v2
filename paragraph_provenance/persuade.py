import csv
from collections.abc import Generator
from io import TextIOWrapper
from pathlib import Path
from typing import Literal, TextIO
from zipfile import ZipFile

from .corpus import (
    RAW_CORPORA, CorpusRole, DocumentMetadata, KnownHumanDocument, document_content_hash,
    row_collection_date, score_proficiency,
)


def read_persuade(root: Path = RAW_CORPORA / "persuade") -> Generator[KnownHumanDocument, None, None]:
    """Read one Document per essay from the PERSUADE 2.0 train and test files."""
    essays: dict[str, KnownHumanDocument] = {}
    dates: dict[str, str] = {}
    with (root / "persuade_corpus_2.0_train.csv").open(
        encoding="utf-8-sig", newline=""
    ) as file:
        _collect_essays(file, essays, dates)
    # The corpus README publishes the test archive password.
    with ZipFile(root / "persuade_corpus_2.0_test.zip") as archive:
        with TextIOWrapper(
            archive.open("persuade_corpus_2.0_test.csv", pwd=b"persuade_test"),
            encoding="utf-8-sig",
            newline="",
        ) as file:
            _collect_essays(file, essays, dates)

    # Discourse rows for an essay can appear later, so settle dates before yielding.
    for essay_id, document in essays.items():
        if essay_id in dates:
            document.metadata["collection_period"] = dates[essay_id]
        yield document


def _collect_essays(
    file: TextIO, essays: dict[str, KnownHumanDocument], dates: dict[str, str]
) -> None:
    for row in csv.DictReader(file):
        # The competition ID distinguishes essays that share a raw essay_id.
        essay_id = row["essay_id_comp"]
        period = row_collection_date(row, f"PERSUADE essay {essay_id}")
        if period is not None:
            dates[essay_id] = max(dates.get(essay_id, period), period)
        # Preserve the first row's text and non-date metadata.
        if essay_id in essays:
            continue
        content = row["full_text"]
        status = row["ell_status"].strip()
        ell_status: Literal["Yes", "No"] | None
        role: CorpusRole
        match status:
            case "No":
                ell_status, role = "No", "native-control"
            case "Yes":
                ell_status, role = "Yes", "train"
            case "":
                ell_status, role = None, "eval-only"
            case _:
                raise ValueError(f"PERSUADE essay {essay_id} has an unknown ELL status.")
        metadata = DocumentMetadata(
            corpus="PERSUADE",
            writer_id=essay_id,
            writer_id_is_assumed=True,
            essay_id=essay_id,
            content_hash=document_content_hash(content),
            prompt_id=row["prompt_name"].strip() or None,
            prompt=row["assignment"].strip() or None,
            discipline=None,
            genre="persuasive",
            l1=None,
            country="USA",  # Collection context, not writer nationality.
            collection_period="2010–2020",  # 2.0 annotates the 1.0 essays.
            role=role,
            draft_version=None,
            native_control_group="non-ELL" if ell_status == "No" else None,
            ell_status=ell_status,
            # The holistic essay score runs from 1 to 6.
            proficiency=score_proficiency(row.get("holistic_essay_score"), basic_max=2, advanced_min=5),
        )
        essays[essay_id] = KnownHumanDocument(content, metadata)

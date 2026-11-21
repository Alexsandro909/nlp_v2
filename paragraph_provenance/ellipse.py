import csv
from collections.abc import Generator, Iterator
from io import TextIOWrapper
from pathlib import Path
from typing import TextIO
from zipfile import ZipFile

from .corpus import (
    RAW_CORPORA, DocumentMetadata, KnownHumanDocument, document_content_hash, row_collection_date,
    score_proficiency,
)


def read_ellipse(root: Path = RAW_CORPORA / "ellipse") -> Generator[KnownHumanDocument, None, None]:
    """Read the train and test essays distributed for the August 2022 competition."""
    repo = root / "repo"
    with (repo / "ELLIPSE_Final_github_train.csv").open(
        encoding="utf-8-sig", newline=""
    ) as file:
        yield from _read_essays(file)
    # The corpus README publishes the test archive password.
    with ZipFile(repo / "ELLIPSE_Final_github_test.zip") as archive:
        with TextIOWrapper(
            archive.open("ELLIPSE_Final_github_test.csv", pwd=b"ellipse_test"),
            encoding="utf-8-sig",
            newline="",
        ) as file:
            yield from _read_essays(file)


def _read_essays(file: TextIO) -> Iterator[KnownHumanDocument]:
    for row in csv.DictReader(file):
        essay_id = row["text_id_kaggle"]
        content = row["full_text"]
        period = row_collection_date(row, f"ELLIPSE essay {essay_id}")
        prompt = row["prompt"].strip() or None
        metadata = DocumentMetadata(
            corpus="ELLIPSE",
            writer_id=None,
            writer_id_is_assumed=False,
            essay_id=essay_id,
            content_hash=document_content_hash(content),
            prompt_id=prompt,
            prompt=prompt,
            discipline=None,
            genre="persuasive",
            l1=None,
            country="USA",  # Collection context, not writer nationality.
            collection_period=period or "2018–2020 school years",
            role="train",
            draft_version=None,
            native_control_group=None,
            ell_status=None,
            # Overall is the 1-5 analytic rubric mean, in half points.
            proficiency=score_proficiency(row.get("Overall"), basic_max=2.0, advanced_min=4.0),
        )
        yield KnownHumanDocument(content, metadata)

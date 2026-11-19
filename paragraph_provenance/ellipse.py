import csv
from collections.abc import Iterator
from io import TextIOWrapper
from pathlib import Path
from typing import TextIO
from zipfile import ZipFile

from .corpus import RAW_CORPORA, DocumentMetadata, KnownHumanDocument


def read_ellipse(root: Path = RAW_CORPORA / "ellipse") -> Iterator[KnownHumanDocument]:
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
        prompt = row["prompt"].strip() or None
        metadata = DocumentMetadata(
            corpus="ELLIPSE",
            writer_id=None,
            writer_id_is_assumed=False,
            essay_id=row["text_id_kaggle"],
            prompt_id=prompt,
            prompt=prompt,
            discipline=None,
            genre="persuasive",
            l1=None,
            country="USA",  # Collection context, not writer nationality.
            collection_period="2018–2020 school years",
            role="train",
            draft_version=None,
            native_control_group=None,
            ell_status=None,
        )
        yield KnownHumanDocument(row["full_text"], metadata)

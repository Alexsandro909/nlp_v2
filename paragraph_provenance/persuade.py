import csv
from collections.abc import Iterator
from io import TextIOWrapper
from pathlib import Path
from typing import Literal, TextIO
from zipfile import ZipFile

from .corpus import RAW_CORPORA, CorpusRole, DocumentMetadata, KnownHumanDocument


def read_persuade(root: Path = RAW_CORPORA / "persuade") -> Iterator[KnownHumanDocument]:
    """Read one Document per essay from the PERSUADE 2.0 train and test files."""
    seen: set[str] = set()
    with (root / "persuade_corpus_2.0_train.csv").open(
        encoding="utf-8-sig", newline=""
    ) as file:
        yield from _read_essays(file, seen)
    # The corpus README publishes the test archive password.
    with ZipFile(root / "persuade_corpus_2.0_test.zip") as archive:
        with TextIOWrapper(
            archive.open("persuade_corpus_2.0_test.csv", pwd=b"persuade_test"),
            encoding="utf-8-sig",
            newline="",
        ) as file:
            yield from _read_essays(file, seen)


def _read_essays(file: TextIO, seen: set[str]) -> Iterator[KnownHumanDocument]:
    for row in csv.DictReader(file):
        # The competition ID distinguishes essays that share a raw essay_id.
        essay_id = row["essay_id_comp"]
        # Discourse rows repeat essay IDs. Keep the first occurrence in source order.
        if essay_id in seen:
            continue
        seen.add(essay_id)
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
            prompt_id=row["prompt_name"].strip() or None,
            prompt=row["assignment"].strip() or None,
            discipline=None,
            genre="persuasive",
            l1=None,
            country="USA",  # Collection context, not writer nationality.
            collection_period="2010–2020",  # 2.0 adds annotations to the 1.0 essays.
            role=role,
            draft_version=None,
            native_control_group="non-ELL" if ell_status == "No" else None,
            ell_status=ell_status,
        )
        yield KnownHumanDocument(row["full_text"], metadata)

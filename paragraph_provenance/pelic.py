import csv
import re
from collections.abc import Iterator
from pathlib import Path

from .corpus import (
    RAW_CORPORA, DocumentMetadata, KnownHumanDocument, document_content_hash, row_collection_date,
)


# PELIC level_id (README glossary): 2 pre-intermediate (A2/B1), 3 intermediate (B1),
# 4 upper-intermediate (B1+/B2), 5 advanced (B2+/C1).
_LEVELS = {"2": "basic", "3": "intermediate", "4": "intermediate", "5": "advanced"}


def read_pelic(
    compiled_csv: Path | None = None,
    question_csv: Path | None = None,
    *,
    root: Path = RAW_CORPORA / "pelic",
) -> Iterator[KnownHumanDocument]:
    """Read the release under root, or accept explicit CSV paths."""
    if compiled_csv is None:
        compiled_csv = root / "repo" / "PELIC_compiled.csv"
        if question_csv is None:
            question_csv = root / "repo" / "corpus_files" / "question.csv"
    prompts = {}
    if question_csv is not None:
        with question_csv.open(encoding="utf-8-sig", newline="") as file:
            prompts = {row["question_id"]: row["stem"] for row in csv.DictReader(file)}

    with compiled_csv.open(encoding="utf-8-sig", newline="") as file:
        for row in csv.DictReader(file):
            essay_id = row["answer_id"]
            dated = row_collection_date(row, f"PELIC answer {essay_id}")
            period = row.get("semester") or ""
            if dated is None:
                match = re.fullmatch(r"(\d{4})_(spring|summer|fall)", period)
                if match is None or int(match[1]) == 0 or (
                    int(match[1]) >= 2022 and period not in {"2022_spring", "2022_summer"}
                ):
                    raise ValueError(
                        f"PELIC answer {essay_id} lacks a verified pre-November-2022 "
                        f"semester: {period!r}"
                    )
            prompt_id = row["question_id"] or None
            content = row["text"]
            metadata = DocumentMetadata(
                corpus="PELIC",
                writer_id=row["anon_id"] or None,
                writer_id_is_assumed=False,
                essay_id=essay_id,
                content_hash=document_content_hash(content),
                prompt_id=prompt_id,
                prompt=prompts.get(prompt_id or "") or None,
                discipline=None,
                genre=None,
                l1=row["L1"] or None,
                country=None,
                collection_period=dated or period,
                role="train",
                draft_version=int(row["version"]) if row.get("version") else None,
                native_control_group=None,
                ell_status=None,
                proficiency=_LEVELS.get(row.get("level_id") or ""),
            )
            yield KnownHumanDocument(content, metadata)

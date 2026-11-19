import csv
import re
from collections.abc import Iterator
from pathlib import Path

from .corpus import DocumentMetadata, KnownHumanDocument


def read_pelic(
    compiled_csv: Path, question_csv: Path | None = None
) -> Iterator[KnownHumanDocument]:
    """Yield Documents from PELIC_compiled.csv with optional prompt stems."""
    prompts = {}
    if question_csv is not None:
        with question_csv.open(encoding="utf-8-sig", newline="") as file:
            prompts = {row["question_id"]: row["stem"] for row in csv.DictReader(file)}

    with compiled_csv.open(encoding="utf-8-sig", newline="") as file:
        for row in csv.DictReader(file):
            period = row["semester"]
            match = re.fullmatch(r"(\d{4})_(spring|summer|fall)", period)
            if match is None or (
                int(match[1]) >= 2022 and period not in {"2022_spring", "2022_summer"}
            ):
                raise ValueError(f"PELIC answer {row['answer_id']} has an ineligible semester: {period!r}")
            prompt_id = row["question_id"] or None
            metadata = DocumentMetadata(
                corpus="PELIC",
                writer_id=row["anon_id"],
                essay_id=row["answer_id"],
                prompt_id=prompt_id,
                prompt=prompts.get(prompt_id or ""),
                discipline=None,
                genre=None,
                l1=row["L1"] or None,
                country=None,
                collection_period=period,
                role="train",
            )
            yield KnownHumanDocument(row["text"], metadata)

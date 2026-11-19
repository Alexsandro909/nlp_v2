import csv
import re
from collections.abc import Iterator
from pathlib import Path

from .corpus import RAW_CORPORA, DocumentMetadata, KnownHumanDocument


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
            period = row.get("semester") or ""
            match = re.fullmatch(r"(\d{4})_(spring|summer|fall)", period)
            if match is None or int(match[1]) == 0 or (
                int(match[1]) >= 2022 and period not in {"2022_spring", "2022_summer"}
            ):
                raise ValueError(
                    f"PELIC answer {row['answer_id']} lacks a verified pre-November-2022 "
                    f"semester: {period!r}"
                )
            prompt_id = row["question_id"] or None
            metadata = DocumentMetadata(
                corpus="PELIC",
                writer_id=row["anon_id"] or None,
                writer_id_is_assumed=False,
                essay_id=row["answer_id"],
                prompt_id=prompt_id,
                prompt=prompts.get(prompt_id or "") or None,
                discipline=None,
                genre=None,
                l1=row["L1"] or None,
                country=None,
                collection_period=period,
                role="train",
                draft_version=int(row["version"]) if row.get("version") else None,
                native_control_group=None,
                ell_status=None,
            )
            yield KnownHumanDocument(row["text"], metadata)

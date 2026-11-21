import os
import re
from collections.abc import Iterator
from pathlib import Path, PurePosixPath
from zipfile import BadZipFile, ZipFile
from zlib import error as DecompressionError

from .corpus import RAW_CORPORA, DocumentMetadata, KnownHumanDocument, document_content_hash


_RELEASE = "ICNALE_WE_2.6"
_ESSAY_DIR = PurePosixPath(_RELEASE, "WE_0_Unclassified_Unmerged")
_ESSAY_ID = re.compile(
    r"WE_(CHN|HKG|IDN|JPN|KOR|PAK|PHL|SIN|THA|TWN|ENS)_(PTJ|SMK)0_(\d{3})_"
    r"(A2_0|B1_1|B1_2|B2_0|XX_[123])"
)
# CEFR band from the essay ID. ENS writers (XX) are native speakers with no band, so they get
# no level: "advanced" produced academic prose for their casual timed essays (ticket 25).
_LEVELS = {"A2": "basic", "B1": "intermediate", "B2": "advanced", "XX": None}
_PROMPTS = {
    "PTJ": "It is important for college students to have a part-time job.",
    "SMK": "Smoking should be completely banned at all the restaurants in the country.",
}


def read_icnale(root: Path = RAW_CORPORA / "icnale") -> Iterator[KnownHumanDocument]:
    """Read the original ICNALE Written Essays v2.6 for evaluation."""
    path = root / f"{_RELEASE}.zip"
    if not path.is_file():
        raise FileNotFoundError(f"Expected the verified pre-November-2022 ICNALE release at {path}.")
    with ZipFile(path) as archive:
        members = sorted(
            name for name in archive.namelist()
            if PurePosixPath(name).parent == _ESSAY_DIR and name.endswith(".txt")
        )
        if not members:
            raise ValueError("ICNALE archive has no verified pre-November-2022 Written Essays.")
        password = os.environ.get("ICNALE_ZIP_PASSWORD")
        if not password:
            raise ValueError("Set ICNALE_ZIP_PASSWORD to read the ICNALE Written Essays archive.")
        secret = password.encode()
        for member in members:
            essay_id = PurePosixPath(member).stem
            match = _ESSAY_ID.fullmatch(essay_id)
            if match is None:
                raise ValueError(f"ICNALE member {member!r} lacks a verified pre-November-2022 essay ID.")
            group, prompt_id, writer_number, classification = match.groups()
            native = group == "ENS"
            if native != classification.startswith("XX_"):
                raise ValueError(f"ICNALE member {member!r} has an inconsistent native-control group.")
            try:
                text = archive.read(member, pwd=secret).decode("utf-8-sig")
            except (RuntimeError, BadZipFile, DecompressionError) as error:
                raise ValueError(
                    "ICNALE_ZIP_PASSWORD could not decrypt the Written Essays archive. "
                    "Check the password and archive integrity."
                ) from error
            metadata = DocumentMetadata(
                corpus="ICNALE",
                writer_id=f"{group}_{writer_number}",
                writer_id_is_assumed=False,
                essay_id=essay_id,
                content_hash=document_content_hash(text),
                prompt_id=prompt_id,
                prompt=_PROMPTS[prompt_id],
                discipline=None,
                genre="argumentative",
                l1="English" if native else None,
                country=None if native else group,
                collection_period="2007–2013",  # Original WE collection, before v2.6 corrections.
                role="eval-only",
                draft_version=None,
                native_control_group=classification if native else None,
                ell_status=None,
                proficiency=_LEVELS[classification[:2]],
            )
            yield KnownHumanDocument(text, metadata)

"""Document loading for pasted text, .txt, and .docx submissions."""
import os
from pathlib import Path

from docx import Document as DocxDocument

from .text import Block, prepare_blocks


class DocumentError(ValueError):
    """Raised when a Document cannot be loaded, is unsupported, or has no prose."""


def _read_txt(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8-sig")
    except (OSError, UnicodeDecodeError) as exc:
        raise DocumentError(f"Could not read '{path.name}' as UTF-8 text.") from exc


def _docx_style_kind(paragraph) -> str | None:
    style_name = (paragraph.style.name or "").strip().lower() if paragraph.style is not None else ""
    if style_name.startswith("heading") or style_name in {"title", "subtitle"}:
        return "heading"
    if "quote" in style_name or style_name == "block text":
        return "block quote"
    if style_name.startswith("list"):
        return "bullet item"
    p_pr = paragraph._p.pPr
    if p_pr is not None and p_pr.numPr is not None:
        return "bullet item"
    return None


def _read_docx_lines(path: Path) -> list[tuple[str, str | None]]:
    try:
        with path.open("rb") as stream:
            doc = DocxDocument(stream)
    except Exception as exc:
        raise DocumentError(f"Could not read '{path.name}' as a .docx Document.") from exc
    lines: list[tuple[str, str | None]] = []
    for paragraph in doc.paragraphs:
        style_kind = _docx_style_kind(paragraph)
        for line in paragraph.text.splitlines():
            stripped = line.strip()
            if stripped:
                lines.append((stripped, style_kind))
    return lines


def load_document(source: str | os.PathLike[str]) -> str:
    """Return raw text from pasted str input or a .txt / .docx Path."""
    if isinstance(source, str):
        return source
    if not isinstance(source, os.PathLike):
        raise TypeError("Document must be pasted text (str) or a file path (Path).")
    path = Path(source)
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        raise DocumentError(
            "PDF files are not supported because PDF extraction breaks paragraph boundaries. "
            "Paste the text or upload a .txt or .docx file instead."
        )
    if suffix == ".txt":
        return _read_txt(path)
    if suffix == ".docx":
        return "\n".join(line for line, _ in _read_docx_lines(path))
    raise DocumentError(
        f"Unsupported file type '{path.suffix or '(none)'}'. "
        "Upload a .txt or .docx file, or paste text directly."
    )


def prepare_document(source: str | os.PathLike[str]) -> tuple[tuple[Block, str], ...]:
    """Load and segment a Document into display blocks paired with normalized text."""
    if isinstance(source, os.PathLike) and Path(source).suffix.lower() == ".docx":
        lines = _read_docx_lines(Path(source))
        prepared = prepare_blocks("\n".join(line for line, _ in lines))
        resolved: list[tuple[Block, str]] = []
        for (block, normalized), (_, style_kind) in zip(prepared, lines, strict=True):
            if not block.not_assessed and style_kind is not None:
                block = Block(block.text, style_kind)
                normalized = block.text
            resolved.append((block, normalized))
        return tuple(resolved)
    return prepare_blocks(load_document(source))

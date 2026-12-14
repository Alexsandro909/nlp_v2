"""Launch the local Paragraph Provenance reviewer app (ticket 11).

    uv run python scripts/reviewer_app.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from paragraph_provenance.app import main  # noqa: E402


if __name__ == "__main__":
    main()

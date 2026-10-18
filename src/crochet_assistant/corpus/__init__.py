"""The document corpus: hand-curated Markdown files in data/corpus/, one per source."""

import re
from pathlib import Path

HEADING = re.compile(r"^#{1,6} (.+)$", re.MULTILINE)


def slug(heading: str) -> str:
    """'BLO — back loop only' -> 'blo-back-loop-only'."""
    return re.sub(r"[^a-z0-9]+", "-", heading.lower()).strip("-")


def section_anchors(path: Path) -> list[str]:
    """'<doc id>#<heading slug>' for every heading; the doc id is the file name."""
    return [f"{path.stem}#{slug(h)}" for h in HEADING.findall(path.read_text())]

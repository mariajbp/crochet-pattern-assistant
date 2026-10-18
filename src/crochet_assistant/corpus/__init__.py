"""The document corpus: hand-curated Markdown files in data/corpus/, one per source."""

import re
import unicodedata


def slug(heading: str) -> str:
    """'BLO — back loop only' -> 'blo-back-loop-only'; accents fold: 'Macramé' -> 'macrame'."""
    plain = "".join(
        c for c in unicodedata.normalize("NFKD", heading) if not unicodedata.combining(c)
    )
    return re.sub(r"[^a-z0-9]+", "-", plain.lower()).strip("-")

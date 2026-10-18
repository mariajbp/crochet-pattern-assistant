"""Turn downloaded HTML pages into clean, structured records for the RAG corpus.

Each page becomes a list of records (one JSON object per line in data/processed/<id>.jsonl):

- kind "section":   the paragraphs and list items under one heading, merged into one text
- kind "table_row": one row of a table, e.g. {"Abbreviation": "sc", "Description": "..."}

Every record keeps its heading path ("Crochet Glossary > Technique terms > Magic ring")
and source metadata, so later steps can chunk by structure and cite the source.

Run:  uv run python -m crochet_assistant.corpus.parse [--show 3]
"""

import argparse
import json
import re
from pathlib import Path

import yaml
from bs4 import BeautifulSoup, Tag

from crochet_assistant.config import DATA_DIR, PROCESSED_DIR, RAW_DIR

SOURCES_FILE = DATA_DIR / "sources.yaml"

HEADINGS = ["h1", "h2", "h3", "h4"]
BLOCKS = ["p", "li", "blockquote", "dt", "dd"]
# Removed before parsing: navigation, menus, forms, scripts...
NOISE = ["nav", "footer", "form", "aside", "script", "style", "noscript", "button", "svg"]


def load_sources(path: Path = SOURCES_FILE) -> list[dict]:
    return yaml.safe_load(path.read_text(encoding="utf-8"))["sources"]


def clean_text(text: str) -> str:
    text = re.sub(r"\s+", " ", text).strip()
    text = re.sub(r"\s+([,.;:!?)\]])", r"\1", text)  # "sc ," -> "sc,"
    text = re.sub(r"([(\[])\s+", r"\1", text)  # "( 18" -> "(18"
    return text


def _text(el: Tag) -> str:
    return clean_text(el.get_text(" "))


def _find_heading(soup: BeautifulSoup, needle: str) -> Tag | None:
    """First heading containing `needle`, preferring h1, then h2, ..."""
    needle = needle.lower()
    for tag in HEADINGS:
        for h in soup.find_all(tag):
            if needle in _text(h).lower():
                return h
    return None


def _table_rows(table: Tag) -> list[dict]:
    """One dict per row; keys come from the header row (or col1, col2...)."""
    rows = table.find_all("tr")
    if not rows:
        return []
    header: list[str] = []
    first = rows[0].find_all(["th", "td"])
    if rows[0].find_parent("thead") or all(c.name == "th" for c in first):
        header = [_text(c) for c in first]
        rows = rows[1:]
    out = []
    for row in rows:
        cells = [_text(c) for c in row.find_all(["th", "td"])]
        if not any(cells):
            continue
        names = header if len(header) == len(cells) else [f"col{i + 1}" for i in range(len(cells))]
        out.append(dict(zip(names, cells, strict=True)))
    return out


def parse_html(html: str, source: dict) -> list[dict]:
    soup = BeautifulSoup(html, "html.parser")
    for el in soup.find_all(NOISE):
        el.decompose()

    start = _find_heading(soup, source["start_heading"])
    if start is None:
        raise ValueError(f"{source['id']}: start heading {source['start_heading']!r} not found")
    stops = [s.lower() for s in source.get("stop_headings", [])]
    drops = [re.compile(p, re.IGNORECASE) for p in source.get("drop_patterns", [])]

    base = {k: source[k] for k in ("url", "publisher", "terminology")}
    base["source_id"] = source["id"]

    records: list[dict] = []
    path: list[tuple[int, str]] = [(int(start.name[1]), _text(start))]
    buffer: list[str] = []

    def headings() -> list[str]:
        return [title for _, title in path]

    def flush() -> None:
        if buffer:
            records.append(
                {**base, "kind": "section", "headings": headings(), "text": "\n".join(buffer)}
            )
            buffer.clear()

    for el in start.find_all_next(HEADINGS + BLOCKS + ["table"]):
        if el.name in HEADINGS:
            title = _text(el)
            if any(title.lower().startswith(s) for s in stops):
                break
            flush()
            level = int(el.name[1])
            path = [(lvl, t) for lvl, t in path if lvl < level] + [(level, title)]
            continue

        if el.name == "table":
            flush()
            for fields in _table_rows(el):
                text = "; ".join(f"{k}: {v}" for k, v in fields.items())
                records.append(
                    {
                        **base,
                        "kind": "table_row",
                        "headings": headings(),
                        "fields": fields,
                        "text": text,
                    }
                )
            continue

        # Blocks inside a table, list item or quote are already covered by their parent.
        if el.find_parent(["table", "li", "blockquote"]):
            continue
        text = _text(el)
        if not text or any(p.search(text) for p in drops):
            continue
        buffer.append(f"- {text}" if el.name == "li" else text)

    flush()
    for i, rec in enumerate(records):
        rec["id"] = f"{source['id']}-{i:04d}"
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--show", type=int, default=0, help="print N sample records per source")
    args = parser.parse_args()

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    for source in load_sources():
        raw = RAW_DIR / f"{source['id']}.html"
        if not raw.exists():
            print(f"{source['id']:30} not downloaded yet, skipped")
            continue
        records = parse_html(raw.read_text(encoding="utf-8"), source)
        out = PROCESSED_DIR / f"{source['id']}.jsonl"
        with out.open("w", encoding="utf-8") as f:
            for rec in records:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")

        sections = sum(r["kind"] == "section" for r in records)
        rows = sum(r["kind"] == "table_row" for r in records)
        chars = sum(len(r["text"]) for r in records)
        print(f"{source['id']:30} {sections:4} sections {rows:4} table rows {chars:7} chars")
        for rec in records[: args.show]:
            print("   ", " > ".join(rec["headings"]), "|", rec["text"][:120].replace("\n", " "))


if __name__ == "__main__":
    main()

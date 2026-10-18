"""Load the corpus: front matter + heading sections, with character spans into the body.

Fixed-size and recursive chunkers cut the full body anywhere; the spans let any chunk be
mapped back to the section anchors it overlaps, which the retrieval benchmark scores.
"""

import re
from dataclasses import dataclass
from pathlib import Path

import yaml

from crochet_assistant.config import CORPUS_DIR
from crochet_assistant.corpus import slug

FRONT_MATTER = re.compile(r"\A---\n(.*?)\n---\n", re.S)
# shortcut: a '#' line inside a code fence would count as a heading; the corpus has no
# fences (checked), handle them if code blocks are ever added.
HEADING = re.compile(r"^(#{1,6}) (.+?)\s*$", re.M)
# bold markup comes in pairs around text; a lone '**' is crochet notation ("ending last rep at **")
BOLD = re.compile(r"\*\*(\S(?:.*?\S)?)\*\*")


def unbold(heading: str) -> str:
    return BOLD.sub(r"\1", heading).strip()


@dataclass(frozen=True)
class Section:
    anchor: str  # "<doc id>#<heading slug>", the form eval `source` uses
    path: tuple[str, ...]  # headings from the top down to this one
    start: int  # span in Document.text: heading line up to the next heading
    end: int
    text: str  # body under the heading, without the heading line


@dataclass(frozen=True)
class Document:
    id: str
    meta: dict
    text: str  # body without front matter
    sections: tuple[Section, ...]


def parse_document(raw: str) -> Document:
    m = FRONT_MATTER.match(raw)
    if not m:
        raise ValueError("missing front matter")
    meta = yaml.safe_load(m[1])
    doc_id, text = meta["id"], raw[m.end() :]

    headings = list(HEADING.finditer(text))
    sections, stack = [], []
    if headings and text[: headings[0].start()].strip():
        # text before the first heading gets a section of its own, anchored at the document
        sections.append(
            Section(doc_id, (), 0, headings[0].start(), text[: headings[0].start()].strip())
        )
    for i, h in enumerate(headings):
        level, title = len(h[1]), unbold(h[2])
        while stack and stack[-1][0] >= level:
            stack.pop()
        stack.append((level, title))
        end = headings[i + 1].start() if i + 1 < len(headings) else len(text)
        sections.append(
            Section(
                anchor=f"{doc_id}#{slug(title)}",
                path=tuple(t for _, t in stack),
                start=h.start(),
                end=end,
                text=text[h.end() : end].strip(),
            )
        )

    anchors = [s.anchor for s in sections]
    if dupes := sorted({a for a in anchors if anchors.count(a) > 1}):
        raise ValueError(f"{doc_id}: duplicate headings make anchors ambiguous: {dupes}")
    return Document(doc_id, meta, text, tuple(sections))


def load_corpus(corpus_dir: Path = CORPUS_DIR) -> list[Document]:
    # explicit UTF-8: the default is locale-dependent (cp1252 on Windows breaks on emoji)
    return [parse_document(p.read_text(encoding="utf-8")) for p in sorted(corpus_dir.glob("*.md"))]

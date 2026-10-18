"""Three chunking strategies over loaded documents: fixed tokens, recursive, structure-aware.

Every chunk keeps its exact character span in Document.text, so it can be mapped to the
section anchors it covers; that mapping is what the retrieval benchmark scores.

Run `uv run python -m crochet_assistant.chunking` for chunk statistics per strategy.
"""

import re
from bisect import bisect_left
from dataclasses import dataclass, field
from functools import cache
from typing import Protocol

from crochet_assistant.corpus.load import Document, Section

META_KEYS = ("title", "url", "licence", "terminology", "doc_type")
# BERT-family embedding models read at most 512 tokens (incl. 2 special tokens) and silently
# drop the rest. Heading paths cost up to ~50 tokens, so chunk text is capped to leave room.
MODEL_MAX_TOKENS = 512
PATH_RESERVE = 64
SIZES = (256, MODEL_MAX_TOKENS - PATH_RESERVE)  # 256 and 448
# strongest boundary first: headings, paragraphs, lines (table rows), sentences, words
SEPARATORS = (r"\n(?=#{1,6} )", r"\n\s*\n", r"\n", r"(?<=[.;:])\s+", r"\s+")


class Tokenizer(Protocol):
    def offsets(self, text: str) -> list[tuple[int, int]]:
        """Character span of every token in text."""
        ...


class WhitespaceTokenizer:
    """One token per run of non-space characters. Used in tests: offline and predictable."""

    def offsets(self, text: str) -> list[tuple[int, int]]:
        return [m.span() for m in re.finditer(r"\S+", text)]


class HFTokenizer:
    """A Hugging Face tokenizer (downloaded once, then cached)."""

    def __init__(self, name: str):
        from tokenizers import Tokenizer as _Tokenizer

        self._tok = _Tokenizer.from_pretrained(name)
        self._tok.no_truncation()
        self._tok.no_padding()

    def offsets(self, text: str) -> list[tuple[int, int]]:
        return self._tok.encode(text, add_special_tokens=False).offsets


@cache
def default_tokenizer() -> HFTokenizer:
    from crochet_assistant.config import settings

    return HFTokenizer(settings.tokenizer)


@dataclass(frozen=True)
class Chunk:
    id: str  # "<doc id>:<start>-<end>", stable across runs
    doc_id: str
    strategy: str
    start: int  # span in Document.text; text == doc.text[start:end]
    end: int
    text: str
    anchors: tuple[str, ...]  # sections this chunk covers (see covered_anchors)
    path: tuple[str, ...]  # heading path of the section it overlaps most
    prefix: str = ""  # context that isn't in the span, e.g. a repeated table header
    meta: dict = field(default_factory=dict)

    def embed_text(self, with_path: bool = True) -> str:
        """Text to embed: optional heading path, then prefix, then the span text."""
        head = " > ".join(self.path) + "\n\n" if with_path and self.path else ""
        return head + (self.prefix + "\n" if self.prefix else "") + self.text


class _Tokens:
    """Token positions of one document, so token counts of any span are O(log n)."""

    def __init__(self, text: str, tokenizer: Tokenizer):
        self.spans = tokenizer.offsets(text)
        self.starts = [a for a, _ in self.spans]

    def count(self, start: int, end: int) -> int:
        return bisect_left(self.starts, end) - bisect_left(self.starts, start)


def _content(sec: Section, text: str) -> tuple[int, int]:
    """Span of a section's text without its heading line."""
    if not sec.text:
        return sec.end, sec.end
    # search after the heading line, so a tiny text that repeats its heading isn't found in it
    after = sec.start if not sec.path else text.find("\n", sec.start)
    start = text.index(sec.text, after)
    return start, start + len(sec.text)


def covered_anchors(doc: Document, start: int, end: int) -> tuple[str, ...]:
    """Sections a span covers: overlap >= 50% of the section's text or >= 25% of the span.

    The thresholds stop a chunk that clips a few characters of a neighbour from counting as
    retrieving it (like an IoU threshold for detection boxes).
    """
    out = []
    for sec in doc.sections:
        a, b = _content(sec, doc.text)
        overlap = min(b, end) - max(a, start)
        if b > a and overlap > 0 and (overlap >= 0.5 * (b - a) or overlap >= 0.25 * (end - start)):
            out.append(sec.anchor)
    return tuple(out)


def _main_path(doc: Document, start: int, end: int) -> tuple[str, ...]:
    best = max(doc.sections, key=lambda s: min(s.end, end) - max(s.start, start), default=None)
    return best.path if best else ()


def _trim(text: str, start: int, end: int) -> tuple[int, int]:
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    return start, end


def _make(doc: Document, strategy: str, start: int, end: int, prefix: str = "") -> Chunk | None:
    start, end = _trim(doc.text, start, end)
    if start == end:
        return None
    return Chunk(
        id=f"{doc.id}:{start}-{end}",
        doc_id=doc.id,
        strategy=strategy,
        start=start,
        end=end,
        text=doc.text[start:end],
        anchors=covered_anchors(doc, start, end),
        path=_main_path(doc, start, end),
        prefix=prefix,
        meta={k: doc.meta.get(k) for k in META_KEYS},
    )


# --- 1. fixed tokens -------------------------------------------------------------------


def _word_starts(text: str, spans: list[tuple[int, int]]) -> list[bool]:
    """False for subword pieces glued to the previous token (BERT's '##' continuations)."""
    return [
        k == 0 or not (a == spans[k - 1][1] and text[a].isalnum() and text[a - 1].isalnum())
        for k, (a, _) in enumerate(spans)
    ]


def fixed_spans(text: str, tokens: _Tokens, max_tokens: int, overlap: int) -> list[tuple[int, int]]:
    """Windows of max_tokens with overlap, snapped to word boundaries so a chunk never starts
    or ends mid-word (a cut subword re-tokenizes differently and can exceed the budget)."""
    if not 0 <= overlap < max_tokens:
        raise ValueError("overlap must be >= 0 and smaller than max_tokens")
    starts, n, spans, i = _word_starts(text, tokens.spans), len(tokens.spans), [], 0
    while i < n:
        j = min(i + max_tokens, n)
        while j < n and not starts[j] and j > i + 1:  # don't end inside a word
            j -= 1
        spans.append((tokens.spans[i][0], tokens.spans[j - 1][1]))
        if j >= n:
            break
        i = max(j - overlap, i + 1)
        while i < n and not starts[i]:  # start on a word
            i += 1
    return spans


def chunk_fixed(
    doc: Document, tokenizer: Tokenizer, max_tokens: int = 256, overlap: int | None = None
):
    overlap = max_tokens // 8 if overlap is None else overlap  # 32 for 256, 64 for 512
    tokens = _Tokens(doc.text, tokenizer)
    spans = fixed_spans(doc.text, tokens, max_tokens, overlap)
    return [c for a, b in spans if (c := _make(doc, "fixed", a, b))]


# --- 2. recursive ----------------------------------------------------------------------


def _split(
    text: str, start: int, end: int, seps: tuple[str, ...]
) -> tuple[list[tuple[int, int]], tuple[str, ...]]:
    """Cut [start, end) at every match of the first separator that occurs in it."""
    for i, sep in enumerate(seps):
        cuts = [m.start() for m in re.finditer(sep, text[start:end]) if m.start() > 0]
        if cuts:
            bounds = [start] + [start + c for c in cuts] + [end]
            return [(a, b) for a, b in zip(bounds, bounds[1:], strict=False) if a < b], seps[
                i + 1 :
            ]
    return [(start, end)], ()


def recursive_spans(
    text: str, tokens: _Tokens, start: int, end: int, max_tokens: int, seps=SEPARATORS
) -> list[tuple[int, int]]:
    if tokens.count(start, end) <= max_tokens:
        return [(start, end)]
    pieces, rest = _split(text, start, end, seps)
    if len(pieces) == 1:  # no separator left: fall back to fixed windows inside the span
        sub = [s for s in tokens.spans if s[0] >= start and s[1] <= end]
        return [
            (w[0][0], w[-1][1])
            for i in range(0, len(sub), max_tokens)
            if (w := sub[i : i + max_tokens])
        ]
    small = [p for a, b in pieces for p in recursive_spans(text, tokens, a, b, max_tokens, rest)]
    if not small:  # whitespace only
        return []
    merged = [small[0]]  # merge neighbours back up to the budget
    for a, b in small[1:]:
        if tokens.count(merged[-1][0], b) <= max_tokens:
            merged[-1] = (merged[-1][0], b)
        else:
            merged.append((a, b))
    return merged


def chunk_recursive(doc: Document, tokenizer: Tokenizer, max_tokens: int = 256):
    tokens = _Tokens(doc.text, tokenizer)
    spans = recursive_spans(doc.text, tokens, 0, len(doc.text), max_tokens)
    return [c for a, b in spans if (c := _make(doc, "recursive", a, b))]


# --- 3. structure-aware ----------------------------------------------------------------


TABLE_RULE = re.compile(r"^\|[-:| ]+\|$")


def _table_header(text: str, start: int) -> str:
    """If start is inside a Markdown table but past its header, return the header rows."""
    rows = []
    for line in reversed(text[:start].split("\n")[:-1]):  # complete lines before start
        if not line.startswith("|"):
            break
        rows.append(line)
    rows.reverse()
    return "\n".join(rows[:2]) if len(rows) >= 2 and TABLE_RULE.match(rows[1]) else ""


def _first_table_header(text: str) -> str:
    lines = text.split("\n")
    for i in range(len(lines) - 1):
        if lines[i].startswith("|") and TABLE_RULE.match(lines[i + 1]):
            return lines[i] + "\n" + lines[i + 1]
    return ""


def chunk_structure(doc: Document, tokenizer: Tokenizer, max_tokens: int = 256):
    tokens = _Tokens(doc.text, tokenizer)
    chunks = []
    for sec in doc.sections:
        a, b = _content(sec, doc.text)
        if a == b:
            continue  # empty section: its title lives on in its children's paths
        # reserve room for a repeated table header, so header + rows stay within max_tokens;
        # a header that would take over half the budget isn't repeated
        header = _first_table_header(doc.text[a:b])
        header_tokens = len(tokenizer.offsets(header)) if header else 0
        repeat = 0 < header_tokens <= max_tokens // 2
        budget = max_tokens - header_tokens if repeat else max_tokens
        for x, y in recursive_spans(doc.text, tokens, a, b, budget):
            x, y = _trim(doc.text, x, y)
            if repeat and doc.text[x:y] == header:
                continue  # header alone is useless to retrieve; every row chunk carries it
            prefix = _table_header(doc.text, x) if repeat else ""
            if c := _make(doc, "structure", x, y, prefix=prefix):
                chunks.append(c)
    return chunks


STRATEGIES = {"fixed": chunk_fixed, "recursive": chunk_recursive, "structure": chunk_structure}


def chunk_corpus(docs, strategy: str, max_tokens: int = 256, tokenizer: Tokenizer | None = None):
    fn, tok = STRATEGIES[strategy], tokenizer or default_tokenizer()
    return [c for d in docs for c in fn(d, tok, max_tokens=max_tokens)]


def main() -> None:
    from statistics import median

    from crochet_assistant.corpus.load import load_corpus

    docs, tok = load_corpus(), default_tokenizer()
    cols = ("strategy", "size", "chunks", "median", "p90", "max", "1 anchor")
    print(f"{cols[0]:10}", *(f"{c:>8}" for c in cols[1:]))
    for size in SIZES:
        for name in STRATEGIES:
            chunks = chunk_corpus(docs, name, size, tok)
            n = sorted(len(tok.offsets(c.text)) for c in chunks)
            one = sum(len(c.anchors) == 1 for c in chunks) / len(chunks)
            row = (size, len(chunks), f"{median(n):.0f}", n[int(0.9 * len(n))], n[-1], f"{one:.0%}")
            print(f"{name:10}", *(f"{v:>8}" for v in row))


if __name__ == "__main__":
    main()

import re

import pytest

from crochet_assistant.chunking import (
    MODEL_MAX_TOKENS,
    SIZES,
    STRATEGIES,
    WhitespaceTokenizer,
    chunk_fixed,
    chunk_structure,
    covered_anchors,
)
from crochet_assistant.config import CORPUS_DIR
from crochet_assistant.corpus.load import parse_document

TOK = WhitespaceTokenizer()
WORDS = " ".join(f"w{i}" for i in range(60))  # a 60-token paragraph
RAW = f"""---
id: demo
title: Demo
terminology: UK
doc_type: pattern
licence: test
---

# Demo

## Tiny
One chain stitch.

## Long
{WORDS}.

Second paragraph of the long section.

## Table
| Abbreviation | Description |
| --- | --- |
| sc | single crochet |
| hdc | half double crochet |
| dc | double crochet |
| tr | treble crochet |

## Empty

### Child
Text under a heading whose parent has none.
"""
DOC = parse_document(RAW)
HEADING_LINE = re.compile(r"^#{1,6} .*$", re.M)


def ntok(text):
    return len(TOK.offsets(text))


@pytest.mark.parametrize("name", STRATEGIES)
def test_spans_are_honest(name):
    for c in STRATEGIES[name](DOC, TOK, max_tokens=20):
        assert c.text == DOC.text[c.start : c.end]
        assert c.text == c.text.strip()


@pytest.mark.parametrize("name", STRATEGIES)
def test_no_text_is_lost(name):
    covered = [False] * len(DOC.text)
    chunks = STRATEGIES[name](DOC, TOK, max_tokens=20)
    spans = [(c.start, c.end) for c in chunks]
    if name == "structure":  # heading lines live in each chunk's path, table headers in its prefix
        spans += [m.span() for m in HEADING_LINE.finditer(DOC.text)]
        for p in {c.prefix for c in chunks if c.prefix}:
            spans.append((DOC.text.index(p), DOC.text.index(p) + len(p)))
    for a, b in spans:
        covered[a:b] = [True] * (b - a)
    lost = "".join(
        ch for ch, ok in zip(DOC.text, covered, strict=True) if not ok and not ch.isspace()
    )
    assert lost == ""


@pytest.mark.parametrize("name", STRATEGIES)
@pytest.mark.parametrize("size", [10, 20, 50])
def test_chunks_respect_the_token_budget(name, size):
    for c in STRATEGIES[name](DOC, TOK, max_tokens=size):
        assert ntok(c.prefix) + ntok(c.text) <= size, c.id


def test_structure_chunks_stay_inside_one_section():
    chunks = chunk_structure(DOC, TOK, max_tokens=20)
    assert chunks
    for c in chunks:
        assert len(c.anchors) == 1, (c.id, c.anchors)
        assert not HEADING_LINE.search(c.text)


def test_structure_skips_empty_sections_but_keeps_parent_in_path():
    chunks = chunk_structure(DOC, TOK, max_tokens=50)
    assert "demo#empty" not in {a for c in chunks for a in c.anchors}
    child = next(c for c in chunks if c.anchors == ("demo#child",))
    assert child.path == ("Demo", "Empty", "Child")


def test_table_rows_split_mid_table_repeat_the_header():
    # header = 10 tokens; at 20 it takes half the budget, so it is repeated
    chunks = [c for c in chunk_structure(DOC, TOK, max_tokens=20) if c.anchors == ("demo#table",)]
    assert len(chunks) > 1
    for c in chunks:  # no header-only chunk; every row chunk carries the header
        assert c.prefix == "| Abbreviation | Description |\n| --- | --- |"
        assert not c.text.startswith("| Abbreviation")
        assert "| Abbreviation |" in c.embed_text()


def test_fixed_windows_overlap_by_the_requested_tokens():
    chunks = chunk_fixed(DOC, TOK, max_tokens=20, overlap=5)
    words = lambda c: [c.text[s:e] for s, e in TOK.offsets(c.text)]  # noqa: E731
    assert len(chunks) > 1
    for a, b in zip(chunks, chunks[1:], strict=False):
        assert words(a)[-5:] == words(b)[:5]


def test_fixed_rejects_overlap_not_smaller_than_size():
    with pytest.raises(ValueError):
        chunk_fixed(DOC, TOK, max_tokens=10, overlap=10)


@pytest.mark.parametrize("name", STRATEGIES)
def test_chunking_is_deterministic(name):
    run = lambda: [(c.id, c.anchors) for c in STRATEGIES[name](DOC, TOK, max_tokens=20)]  # noqa: E731
    assert run() == run()


def test_coverage_rule():
    tiny = DOC.text.index("One chain stitch.")
    # the whole tiny section inside a big span: >= 50% of the section -> covered
    assert "demo#tiny" in covered_anchors(DOC, 0, len(DOC.text))
    # clipping 3 characters of a long section from a long span -> not covered
    long_start = DOC.text.index("w0")
    assert "demo#long" not in covered_anchors(DOC, tiny, long_start + 3)


def test_embed_text_path_is_optional():
    c = next(c for c in chunk_structure(DOC, TOK, max_tokens=50) if c.anchors == ("demo#tiny",))
    assert c.embed_text() == "Demo > Tiny\n\nOne chain stitch."
    assert c.embed_text(with_path=False) == "One chain stitch."
    assert c.meta["terminology"] == "UK"


@pytest.mark.skipif(not CORPUS_DIR.exists(), reason="data/corpus/ is local only")
@pytest.mark.parametrize("name", STRATEGIES)
def test_real_corpus_with_real_tokenizer(name):
    from crochet_assistant.chunking import default_tokenizer
    from crochet_assistant.corpus.load import load_corpus

    try:
        tok = default_tokenizer()
    except Exception as e:  # offline and not cached yet
        pytest.skip(f"tokenizer unavailable: {e}")
    docs = load_corpus()
    non_empty = {s.anchor for d in docs for s in d.sections if s.text}
    for size in SIZES:
        seen = set()
        for d in docs:
            for c in STRATEGIES[name](d, tok, max_tokens=size):
                assert c.text == d.text[c.start : c.end]
                assert len(tok.offsets(c.prefix)) + len(tok.offsets(c.text)) <= size
                # with its heading path and the 2 special tokens, it still fits the model
                assert len(tok.offsets(c.embed_text())) + 2 <= MODEL_MAX_TOKENS, c.id
                seen.update(c.anchors)
        # every non-empty section is covered by some chunk, so every eval anchor is reachable
        assert non_empty <= seen, sorted(non_empty - seen)[:5]

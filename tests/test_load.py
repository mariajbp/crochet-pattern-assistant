import pytest

from crochet_assistant.corpus.load import parse_document, unbold

RAW = """---
id: demo
title: "Demo: a pattern"
terminology: UK
---

Intro before any heading.

# Demo pattern

Short intro.

## Materials

## **Round 1**
6 dc into a magic ring (6)
"""


def test_front_matter_and_body():
    doc = parse_document(RAW)
    assert doc.id == "demo"
    assert doc.meta["title"] == "Demo: a pattern"
    assert not doc.text.startswith("---")


def test_sections_paths_and_anchors():
    s = parse_document(RAW).sections
    assert [x.anchor for x in s] == ["demo", "demo#demo-pattern", "demo#materials", "demo#round-1"]
    assert s[0].text == "Intro before any heading."
    assert s[3].path == ("Demo pattern", "Round 1")  # bold markers dropped, parent kept
    assert s[3].text == "6 dc into a magic ring (6)"


@pytest.mark.parametrize(
    "heading, expected",
    [
        ("**Round 1**", "Round 1"),
        ("**Bee** **Appliqué** 1", "Bee Appliqué 1"),
        ("**Pattern:** (2)", "Pattern: (2)"),
        ("Double asterisks (ending last rep at **)", "Double asterisks (ending last rep at **)"),
        ("Single asterisk (rep from *)", "Single asterisk (rep from *)"),
    ],
)
def test_unbold_strips_markup_pairs_but_keeps_notation(heading, expected):
    assert unbold(heading) == expected


def test_empty_section_is_kept_with_empty_text():
    materials = parse_document(RAW).sections[2]
    assert materials.text == ""
    assert materials.path == ("Demo pattern", "Materials")


def test_spans_tile_the_body_and_contain_each_section():
    doc = parse_document(RAW)
    assert doc.sections[0].start == 0 and doc.sections[-1].end == len(doc.text)
    for a, b in zip(doc.sections, doc.sections[1:], strict=False):
        assert a.end == b.start  # no gaps, no overlap
    for s in doc.sections:
        assert s.text in doc.text[s.start : s.end]


def test_duplicate_headings_are_rejected():
    with pytest.raises(ValueError, match="duplicate"):
        parse_document(RAW + "\n## Materials\nagain\n")


def test_missing_front_matter_is_rejected():
    with pytest.raises(ValueError, match="front matter"):
        parse_document("# No front matter\n")

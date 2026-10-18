from crochet_assistant.corpus.parse import clean_text, load_sources, parse_html

HTML = """
<html><body>
  <nav><h2>Menu</h2><p>Shop patterns</p></nav>
  <h1>Crochet Glossary — 50+ Terms</h1>
  <p>Intro paragraph.</p>
  <h2>Stitches</h2>
  <p>First <strong>sc</strong> , explained.</p>
  <p>Second paragraph.</p>
  <ul><li><p>US sc = UK dc</p></li></ul>
  <p>Return to top</p>
  <table>
    <thead><tr><th>Abbreviation</th><th>Description</th></tr></thead>
    <tbody>
      <tr><td>sc</td><td>single crochet</td></tr>
      <tr><td>dc</td><td>double crochet</td></tr>
    </tbody>
  </table>
  <h3>Details</h3>
  <p>Nested heading text.</p>
  <h2>Ready to put this crochet glossary to work?</h2>
  <p>Buy now!</p>
</body></html>
"""

SOURCE = {
    "id": "test",
    "url": "https://example.com/glossary",
    "publisher": "Test",
    "terminology": "US",
    "start_heading": "Crochet Glossary",
    "stop_headings": ["Ready to put this crochet glossary to work"],
    "drop_patterns": ["^Return to top$"],
}


def records():
    return parse_html(HTML, SOURCE)


def test_navigation_marketing_and_dropped_text_are_removed():
    all_text = " ".join(r["text"] for r in records())
    for unwanted in ("Shop patterns", "Buy now", "Return to top", "Menu"):
        assert unwanted not in all_text


def test_paragraphs_under_one_heading_are_merged_without_duplicates():
    section = next(
        r for r in records() if r["headings"][-1] == "Stitches" and r["kind"] == "section"
    )
    assert section["text"] == "First sc, explained.\nSecond paragraph.\n- US sc = UK dc"


def test_table_rows_become_records_with_fields():
    rows = [r for r in records() if r["kind"] == "table_row"]
    assert [r["fields"] for r in rows] == [
        {"Abbreviation": "sc", "Description": "single crochet"},
        {"Abbreviation": "dc", "Description": "double crochet"},
    ]
    assert rows[0]["text"] == "Abbreviation: sc; Description: single crochet"


def test_heading_path_follows_heading_levels():
    last = records()[-1]
    assert last["headings"] == ["Crochet Glossary — 50+ Terms", "Stitches", "Details"]
    assert last["text"] == "Nested heading text."


def test_records_carry_source_metadata_and_unique_ids():
    recs = records()
    assert [r["id"] for r in recs] == [f"test-{i:04d}" for i in range(len(recs))]
    assert all(r["url"] == SOURCE["url"] and r["terminology"] == "US" for r in recs)


def test_clean_text_fixes_spacing_around_punctuation():
    assert clean_text("  2 sc ( 18 )  ,  done ") == "2 sc (18), done"


def test_sources_file_is_valid():
    sources = load_sources()
    assert {s["id"] for s in sources} >= {"cyc-crochet-abbreviations", "mcw-crochet-glossary"}
    for s in sources:
        assert s["url"].startswith("https://") and s["start_heading"]

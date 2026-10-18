import pytest
import yaml

from crochet_assistant.config import CORPUS_DIR

DOCS = sorted(CORPUS_DIR.glob("*.md")) if CORPUS_DIR.exists() else []
REQUIRED = {"id", "title", "publisher", "url", "licence", "retrieved", "terminology", "doc_type"}


@pytest.mark.skipif(not DOCS, reason="data/corpus/ is local only")
@pytest.mark.parametrize("path", DOCS, ids=lambda p: p.stem)
def test_front_matter_parses_and_matches_file_name(path):
    front = yaml.safe_load(path.read_text().split("---\n")[1])
    assert REQUIRED <= front.keys(), REQUIRED - front.keys()
    assert front["id"] == path.stem

import pytest
import yaml

from crochet_assistant.config import CORPUS_DIR, EVAL_DIR
from crochet_assistant.corpus import section_anchors, slug

QUESTIONS = yaml.safe_load((EVAL_DIR / "questions.yaml").read_text())


def test_slug():
    assert slug("BLO — back loop only") == "blo-back-loop-only"
    assert slug("Gauge (US) / tension (UK)") == "gauge-us-tension-uk"


def test_out_of_scope_questions_have_no_source_and_others_do():
    for q in QUESTIONS:
        assert (q["source"] is None) == (q["category"] == "out_of_scope"), q["id"]


@pytest.mark.skipif(not CORPUS_DIR.exists(), reason="data/corpus/ is local only")
def test_every_source_is_a_unique_corpus_section():
    anchors = [a for p in CORPUS_DIR.glob("*.md") for a in section_anchors(p)]
    assert len(anchors) == len(set(anchors)), "duplicate headings make anchors ambiguous"
    for q in QUESTIONS:
        for s in q["source"] or []:
            assert s in anchors, f"{q['id']}: {s}"

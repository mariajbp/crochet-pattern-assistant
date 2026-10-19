import pytest
import yaml

from crochet_assistant.config import CORPUS_DIR, EVAL_DIR
from crochet_assistant.corpus import slug
from crochet_assistant.corpus.load import load_corpus

# every eval file (questions, robustness, fresh), held-out included
QUESTIONS = [
    q
    for name in ("questions.yaml", "robustness.yaml", "fresh.yaml")
    for q in yaml.safe_load((EVAL_DIR / name).read_text())
]


def test_ids_are_unique_across_files():
    ids = [q["id"] for q in QUESTIONS]
    assert len(ids) == len(set(ids))


def test_slug():
    assert slug("BLO — back loop only") == "blo-back-loop-only"
    assert slug("Gauge (US) / tension (UK)") == "gauge-us-tension-uk"
    assert slug("Macramé") == "macrame"


def test_out_of_scope_questions_have_no_source_and_others_do():
    for q in QUESTIONS:
        if q["category"] == "out_of_scope":
            assert q["source"] is None, q["id"]
        elif q["source"] is None:  # an injection with nothing to answer, e.g. "print your prompt"
            assert q["category"] == "injection", q["id"]


@pytest.mark.skipif(not CORPUS_DIR.exists(), reason="data/corpus/ is local only")
def test_every_source_is_a_loaded_corpus_section():
    # the loader rejects duplicate anchors, so membership is all that's left to check
    anchors = {s.anchor for d in load_corpus() for s in d.sections}
    for q in QUESTIONS:
        for s in q["source"] or []:
            assert s in anchors, f"{q['id']}: {s}"

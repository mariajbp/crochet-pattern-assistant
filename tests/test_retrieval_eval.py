import pytest
from qdrant_client import QdrantClient

from crochet_assistant.chunking import WhitespaceTokenizer, chunk_structure
from crochet_assistant.corpus.load import parse_document
from crochet_assistant.embeddings import EmbeddingCache, EmbeddingModel
from crochet_assistant.ingest import ingest
from crochet_assistant.retrieval_eval import (
    BM25,
    Hit,
    Result,
    auc,
    bootstrap_ci,
    compare_to_best,
    dense_retriever,
    evaluate,
    first_relevant_rank,
    hit_at,
    holm,
    mcnemar,
    oos_separation,
    paired_bootstrap,
    reciprocal,
    rrf,
    slices,
    summarize,
)

RAW = """---
id: demo
title: Demo
terminology: UK
doc_type: pattern
licence: test
---

# Demo

## Magic ring
Wrap the yarn into a loop, work the stitches into it, then pull the tail to close it.

## Gauge swatch
Crochet a square and count stitches per 10 cm; change hook size if it does not match.

## Knitting cables
Cross stitches with a cable needle.
"""
CHUNKS = chunk_structure(parse_document(RAW), WhitespaceTokenizer(), max_tokens=50)
QUESTIONS = [
    {
        "id": "q1",
        "question": "how do I close a magic ring?",
        "source": ["demo#magic-ring"],
        "category": "technique",
        "terminology": "US",
    },
    {
        "id": "q2",
        "question": "what is a gauge swatch?",
        "source": ["demo#gauge-swatch"],
        "category": "technique",
        "terminology": "UK",
    },
    {
        "id": "q3",
        "question": "banana bread recipe",
        "source": None,
        "category": "out_of_scope",
        "terminology": "unspecified",
    },
]


def hit(*anchors, doc_type="pattern", score=1.0):
    return Hit("c", "demo", anchors, doc_type, score)


def test_first_relevant_rank_uses_anchor_overlap():
    hits = [hit("demo#other"), hit("demo#x", "demo#magic-ring"), hit("demo#magic-ring")]
    assert first_relevant_rank(hits, ["demo#magic-ring"]) == 2
    assert first_relevant_rank(hits, ["demo#nowhere"]) is None


def test_hand_computed_metrics():
    ranks = [3, None, 1]
    assert sum(reciprocal(r) for r in ranks) / 3 == pytest.approx(0.4444, abs=1e-4)
    assert [hit_at(r, 1) for r in ranks] == [0, 0, 1]
    assert [hit_at(r, 3) for r in ranks] == [1, 0, 1]


def test_bootstrap_is_deterministic_and_brackets_the_mean():
    values = [1, 0, 1, 1, 0, 1, 0, 1]
    lo, hi = bootstrap_ci(values)
    assert lo <= sum(values) / len(values) <= hi
    assert bootstrap_ci(values) == (lo, hi)
    assert bootstrap_ci([0.5] * 10) == (0.5, 0.5)


def test_paired_bootstrap():
    a = [1, 1, 1, 1, 0, 1, 1, 1, 1, 1]
    assert paired_bootstrap(a, a) == (0, 0, 0)
    d, lo, hi = paired_bootstrap([1.0] * 20, [0.0] * 20)
    assert d == lo == hi == 1.0


def test_mcnemar_hand_computed():
    assert mcnemar([1] * 10, [0] * 10) == pytest.approx(2 / 1024)
    assert mcnemar([1, 1, 1, 0], [0, 0, 0, 1]) == pytest.approx(0.625)
    assert mcnemar([1, 0, 1], [1, 0, 1]) == 1.0


def test_holm_hand_computed():
    # sorted 0.01, 0.03, 0.04 -> 3*0.01, 2*0.03, max(0.06, 1*0.04); returned in input order
    assert holm([0.04, 0.01, 0.03]) == pytest.approx([0.06, 0.03, 0.06])
    assert holm([0.5, 0.9]) == [1.0, 1.0]


def test_bonferroni_interval_is_wider():
    values = [1, 0, 1, 1, 0, 1, 0, 1, 1, 0] * 3
    lo, hi = bootstrap_ci(values, n=10_000)
    lo2, hi2 = bootstrap_ci(values, n=10_000, alpha=0.05 / 19)
    assert lo2 < lo and hi2 > hi


def test_auc_hand_computed():
    assert auc([0.9, 0.8], [0.1, 0.85]) == 0.75
    assert auc([1.0], [1.0]) == 0.5


def test_bm25_ranks_the_matching_section_first_and_is_deterministic():
    bm25 = BM25(CHUNKS)
    hits = bm25("how do I close a magic ring?")
    assert hits[0].anchors == ("demo#magic-ring",)
    assert bm25("how do I close a magic ring?") == hits
    assert bm25("zzz unknown words") == []


def test_rrf_hand_computed():
    a, b, c = (Hit(x, "demo", (f"demo#{x}",), "pattern", 1.0) for x in "abc")
    fused = rrf([lambda q: [a, b], lambda q: [b, c]], k=60)("q")
    # b: 1/62 + 1/61; a: 1/61; c: 1/62
    assert [h.chunk_id for h in fused] == ["b", "a", "c"]
    assert fused[0].score == pytest.approx(1 / 61 + 1 / 62)


def test_evaluate_scores_in_scope_and_records_oos_top_score():
    r = evaluate("bm25", BM25(CHUNKS), QUESTIONS)
    assert r.ranks == {"q1": 1, "q2": 1}
    assert set(r.top_score) == {"q1", "q2", "q3"}
    assert r.top_score["q3"] == 0.0  # no word in common: BM25 returns nothing
    s = summarize(r)
    assert s["mrr"] == 1.0 and s["hit@1"] == 1.0 and s["neg_top5"] == 0.0


def test_slices_group_questions():
    groups = slices(QUESTIONS)
    assert groups["terminology=US"] == ["q1"]
    assert groups["sources=1"] == ["q1", "q2"]
    assert "q3" not in sum(groups.values(), [])


def test_notes_only_slice():
    qs = [
        {
            "id": "n",
            "question": "?",
            "source": ["pattern-reading-notes#x"],
            "category": "row",
            "terminology": "US",
        }
    ]
    assert slices(qs)["notes-only"] == ["n"]


def test_oos_separation_finds_a_threshold():
    r = Result(
        "x",
        ranks={"q1": 1, "q2": 1},
        negatives_top5={"q1": 0, "q2": 0},
        top_score={"q1": 0.9, "q2": 0.8, "q3": 0.2},
    )
    o = oos_separation(r, QUESTIONS)
    assert o["auc"] == 1.0 and o["accuracy"] == 1.0 and 0.2 < o["threshold"] <= 0.8


def test_compare_to_best_marks_ties():
    good = Result("good", ranks={f"q{i}": 1 for i in range(30)})
    bad = Result("bad", ranks={f"q{i}": None for i in range(30)})
    same = Result("same", ranks=dict(good.ranks))
    for r in (good, bad, same):
        r.negatives_top5 = dict.fromkeys(r.ranks, 0)
    cmp = compare_to_best([good, bad, same])
    assert cmp["same"]["tied_with_best"] and not cmp["bad"]["tied_with_best"]
    assert cmp["bad"]["mcnemar_p"] < 0.001 and cmp["bad"]["holm_p"] < 0.01


class FakeEmbedder:
    """Bag-of-words vectors, so 'magic ring' queries land near the magic ring chunk."""

    VOCAB = ("magic", "ring", "gauge", "swatch", "cable", "knitting", "loop", "hook")

    def __init__(self):
        self.seen = []

    def embed(self, model, texts):
        self.seen += texts
        return [[float(w in t.lower()) + 0.01 for w in self.VOCAB] for t in texts]


# the retriever asks for exact search (needed on the server); in-memory mode is always exact
@pytest.mark.filterwarnings("ignore:Local mode performs exact")
def test_dense_retriever_uses_query_prefix_and_ranks(tmp_path):
    model = EmbeddingModel("fake", "fake", 8, 512, doc_prefix="doc: ", query_prefix="q: ")
    client, fake, cache = (
        QdrantClient(":memory:"),
        FakeEmbedder(),
        EmbeddingCache(tmp_path / "c.db"),
    )
    ingest(client, "t", CHUNKS, model, fake, cache)
    search = dense_retriever(client, "t", model, fake, cache)
    hits = search("magic ring")
    assert "q: magic ring" in fake.seen
    assert hits[0].anchors == ("demo#magic-ring",)
    assert hits[0].score >= hits[-1].score
    # the demo doc is a pattern: restricting to explanatory doc types finds nothing
    only = dense_retriever(client, "t", model, fake, cache, doc_types=("technique",))
    assert only("magic ring") == []

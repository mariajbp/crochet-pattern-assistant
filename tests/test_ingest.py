import hashlib

import pytest
from qdrant_client import QdrantClient

from crochet_assistant.chunking import WhitespaceTokenizer, chunk_structure
from crochet_assistant.corpus.load import parse_document
from crochet_assistant.embeddings import MODELS, EmbeddingCache, EmbeddingModel, embed_texts
from crochet_assistant.ingest import collection_name, corpus_hash, ingest, point_id

MODEL = EmbeddingModel("fake", "fake-embed", 8, 512, doc_prefix="doc: ", query_prefix="q: ")
RAW = """---
id: demo
title: Demo
terminology: UK
doc_type: pattern
licence: test
---

# Demo

## Tiny
One chain stitch.

## Other
Two chain stitches.

## Same as tiny
One chain stitch.
"""
CHUNKS = chunk_structure(parse_document(RAW), WhitespaceTokenizer(), max_tokens=50)


class FakeEmbedder:
    """Deterministic vectors from a hash of the text; records every text it was asked for."""

    def __init__(self, dim=8):
        self.dim, self.seen = dim, []

    def embed(self, model, texts):
        self.seen += texts
        return [[b / 255 for b in hashlib.sha256(t.encode()).digest()[: self.dim]] for t in texts]


@pytest.fixture
def cache(tmp_path):
    return EmbeddingCache(tmp_path / "cache.sqlite")


def test_cache_prevents_re_embedding_and_duplicates(cache):
    fake = FakeEmbedder()
    texts = ["a", "b", "a"]
    first = embed_texts(MODEL, texts, fake, cache)
    assert fake.seen == ["a", "b"]  # the duplicate "a" was embedded once
    assert first[0] == first[2]
    again = embed_texts(MODEL, texts, fake, cache)
    assert fake.seen == ["a", "b"]  # nothing new: all from the cache
    assert [round(x, 5) for x in again[1]] == [round(x, 5) for x in first[1]]


def test_cache_key_includes_the_model(cache):
    fake = FakeEmbedder()
    other = EmbeddingModel("other", "other-embed", 8, 512)
    embed_texts(MODEL, ["a"], fake, cache)
    embed_texts(other, ["a"], fake, cache)
    assert fake.seen == ["a", "a"]


def test_wrong_dimension_is_rejected(cache):
    with pytest.raises(ValueError, match="8-dim"):
        embed_texts(MODEL, ["a"], FakeEmbedder(dim=4), cache)


def test_ingest_applies_doc_prefix_and_builds_payload(cache):
    client, fake = QdrantClient(":memory:"), FakeEmbedder()
    n = ingest(client, "t", CHUNKS, MODEL, fake, cache)
    assert n == len(CHUNKS) == 3
    assert all(t.startswith("doc: Demo > ") for t in fake.seen)
    point = client.retrieve("t", [point_id(CHUNKS[0])], with_payload=True)[0]
    assert point.payload["anchors"] == ["demo#tiny"]
    assert point.payload["text"] == "One chain stitch."
    assert point.payload["terminology"] == "UK"
    assert point.payload["path"] == ["Demo", "Tiny"]


def test_reingest_replaces_instead_of_duplicating(cache):
    client = QdrantClient(":memory:")
    ingest(client, "t", CHUNKS, MODEL, FakeEmbedder(), cache)
    assert ingest(client, "t", CHUNKS[:2], MODEL, FakeEmbedder(), cache) == 2


def test_point_ids_are_stable_and_unique():
    assert point_id(CHUNKS[0]) == point_id(CHUNKS[0])
    assert len({point_id(c) for c in CHUNKS}) == len(CHUNKS)


def test_own_text_is_its_nearest_neighbour(cache):
    client, fake = QdrantClient(":memory:"), FakeEmbedder()
    ingest(client, "t", CHUNKS, MODEL, fake, cache)
    query = fake.embed(MODEL.name, ["doc: " + CHUNKS[1].embed_text()])[0]
    hits = client.query_points("t", query=query, limit=1)  # in-memory mode is always exact
    assert hits.points[0].payload["chunk_id"] == CHUNKS[1].id


def test_collection_names():
    assert collection_name("structure", 256, "nomic") == "structure-256-nomic"
    assert collection_name("fixed", 448, "mxbai", with_path=False) == "fixed-448-mxbai-nopath"


def test_corpus_hash_changes_with_content(tmp_path):
    (tmp_path / "a.md").write_text("one")
    before = corpus_hash(tmp_path)
    (tmp_path / "a.md").write_text("two")
    assert corpus_hash(tmp_path) != before


def test_model_registry_matches_model_cards():
    assert MODELS["nomic"].doc_prefix == "search_document: "
    assert MODELS["nomic"].query_prefix == "search_query: "
    for key in ("mxbai", "arctic"):
        assert MODELS[key].doc_prefix == ""
        assert MODELS[key].query_prefix.startswith("Represent this sentence")
    assert all(m.max_tokens >= 512 for m in MODELS.values())


@pytest.mark.services
def test_real_round_trip_with_ollama_and_qdrant(cache):
    from crochet_assistant.config import settings
    from crochet_assistant.embeddings import OllamaEmbedder

    client, model = QdrantClient(url=settings.qdrant_url), MODELS["nomic"]
    name = "test-roundtrip"
    try:
        assert ingest(client, name, CHUNKS, model, OllamaEmbedder(), cache) == 3
        q = embed_texts(
            model, ["what is a chain stitch"], OllamaEmbedder(), cache, model.query_prefix
        )
        hits = client.query_points(name, query=q[0], limit=1).points
        assert hits[0].payload["doc_id"] == "demo"
    finally:
        client.delete_collection(name)

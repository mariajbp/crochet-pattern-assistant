"""Smoke tests for the local services. Run with: uv run pytest -m services"""

import pytest
from openai import OpenAI
from qdrant_client import QdrantClient

from crochet_assistant.config import settings

pytestmark = pytest.mark.services


@pytest.fixture
def ollama():
    return OpenAI(base_url=settings.ollama_base_url, api_key="ollama")  # key is ignored


def test_ollama_embeds_text(ollama):
    resp = ollama.embeddings.create(model=settings.embedding_model, input="sc2tog")
    vector = resp.data[0].embedding
    assert len(vector) > 100  # nomic-embed-text gives 768 dimensions


def test_ollama_generates_text(ollama):
    resp = ollama.chat.completions.create(
        model=settings.llm_model,
        messages=[{"role": "user", "content": "Reply with the single word: ok"}],
        max_tokens=5,
    )
    assert resp.choices[0].message.content


def test_qdrant_is_reachable():
    QdrantClient(url=settings.qdrant_url).get_collections()

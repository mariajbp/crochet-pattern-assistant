"""Embedding models, an on-disk cache of vectors, and the Ollama embedder.

Embedding on a CPU is the slow part of the project (~2.5 chunks/s for nomic-embed-text), so
every vector is cached by (model, exact text): nothing is ever embedded twice, and an
interrupted run resumes where it stopped.
"""

import hashlib
import sqlite3
from array import array
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from crochet_assistant.config import PROCESSED_DIR

QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "


@dataclass(frozen=True)
class EmbeddingModel:
    key: str  # short name used in collection names
    name: str  # Ollama model name
    dim: int
    max_tokens: int
    # Prefixes from each model card. Missing or wrong prefixes lower retrieval silently.
    doc_prefix: str = ""
    query_prefix: str = ""


MODELS = {
    m.key: m
    for m in (
        EmbeddingModel(
            "nomic", "nomic-embed-text", 768, 8192, "search_document: ", "search_query: "
        ),
        EmbeddingModel("mxbai", "mxbai-embed-large", 1024, 512, "", QUERY_INSTRUCTION),
        EmbeddingModel("arctic", "snowflake-arctic-embed:m", 768, 512, "", QUERY_INSTRUCTION),
    )
}


class Embedder(Protocol):
    def embed(self, model: str, texts: list[str]) -> list[list[float]]: ...


class OllamaEmbedder:
    """Embeds through the OpenAI-compatible API that Ollama (and vLLM) serve."""

    def __init__(self, base_url: str | None = None):
        from openai import OpenAI

        from crochet_assistant.config import settings

        self._client = OpenAI(base_url=base_url or settings.ollama_base_url, api_key="ollama")

    def embed(self, model: str, texts: list[str]) -> list[list[float]]:
        resp = self._client.embeddings.create(model=model, input=texts)
        return [d.embedding for d in sorted(resp.data, key=lambda d: d.index)]


class EmbeddingCache:
    """SQLite table: sha256(model + text) -> float32 vector. Safe to interrupt."""

    def __init__(self, path: Path = PROCESSED_DIR / "embeddings.sqlite"):
        path.parent.mkdir(parents=True, exist_ok=True)
        # used sequentially, but the Langfuse experiment runner may call it from another thread
        self._db = sqlite3.connect(path, check_same_thread=False)
        self._db.execute("CREATE TABLE IF NOT EXISTS vec (key TEXT PRIMARY KEY, v BLOB)")

    @staticmethod
    def key(model: str, text: str) -> str:
        return hashlib.sha256(f"{model}\0{text}".encode()).hexdigest()

    def get_many(self, keys: Iterable[str]) -> dict[str, list[float]]:
        keys, found = list(keys), {}
        for i in range(0, len(keys), 500):  # stay under SQLite's parameter limit
            part = keys[i : i + 500]
            rows = self._db.execute(
                f"SELECT key, v FROM vec WHERE key IN ({','.join('?' * len(part))})", part
            )
            found.update((k, array("f", v).tolist()) for k, v in rows)
        return found

    def put_many(self, items: dict[str, list[float]]) -> None:
        with self._db:  # one transaction per batch: a crash loses at most one batch
            self._db.executemany(
                "INSERT OR REPLACE INTO vec VALUES (?, ?)",
                ((k, array("f", v).tobytes()) for k, v in items.items()),
            )


def embed_texts(
    model: EmbeddingModel,
    texts: list[str],
    embedder: Embedder,
    cache: EmbeddingCache,
    prefix: str = "",
    batch_size: int = 32,
    progress=None,
) -> list[list[float]]:
    """Vectors for prefix + text, from the cache where possible. Order matches texts."""
    full = [prefix + t for t in texts]
    keys = [cache.key(model.name, t) for t in full]
    have = cache.get_many(set(keys))
    todo = list(dict.fromkeys(t for t, k in zip(full, keys, strict=True) if k not in have))
    for i in range(0, len(todo), batch_size):
        batch = todo[i : i + batch_size]
        vectors = embedder.embed(model.name, batch)
        if any(len(v) != model.dim for v in vectors):
            raise ValueError(f"{model.name}: expected {model.dim}-dim vectors")
        new = {cache.key(model.name, t): v for t, v in zip(batch, vectors, strict=True)}
        cache.put_many(new)
        have.update(new)
        if progress:
            progress(min(i + batch_size, len(todo)), len(todo))
    return [have[k] for k in keys]

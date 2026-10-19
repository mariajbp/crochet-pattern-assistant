"""Embed chunks and load them into Qdrant: one collection per chunking x embedding config.

Run `uv run python -m crochet_assistant.ingest` (resumable: vectors come from the cache).
A manifest records, per collection, the settings and a hash of the corpus, so benchmark
results are never compared across different corpus versions by mistake.
"""

import argparse
import hashlib
import json
import time
import uuid
from datetime import UTC, datetime
from pathlib import Path

from qdrant_client import QdrantClient, models

from crochet_assistant.chunking import SIZES, STRATEGIES, Chunk, chunk_corpus
from crochet_assistant.config import CORPUS_DIR, PROCESSED_DIR
from crochet_assistant.embeddings import (
    MODELS,
    Embedder,
    EmbeddingCache,
    EmbeddingModel,
    embed_texts,
)

MANIFEST = PROCESSED_DIR / "manifest.json"
ID_NAMESPACE = uuid.UUID("6f1c2b1e-6a3d-4c43-9b0e-2c6a7c1f0a11")  # fixed: ids stay stable


def collection_name(strategy: str, size: int, model: str, with_path: bool = True) -> str:
    return f"{strategy}-{size}-{model}" + ("" if with_path else "-nopath")


def point_id(chunk: Chunk) -> str:
    """Qdrant needs an int or UUID; derive a UUID from the stable chunk id."""
    return str(uuid.uuid5(ID_NAMESPACE, chunk.id))


def corpus_hash(corpus_dir: Path = CORPUS_DIR) -> str:
    h = hashlib.sha256()
    for p in sorted(corpus_dir.glob("*.md")):
        h.update(p.name.encode() + b"\0" + p.read_bytes() + b"\0")
    return h.hexdigest()[:16]


def ingest(
    client: QdrantClient,
    name: str,
    chunks: list[Chunk],
    model: EmbeddingModel,
    embedder: Embedder,
    cache: EmbeddingCache,
    with_path: bool = True,
    progress=None,
) -> int:
    """(Re)create collection `name` with one point per chunk. Recreating, not upserting,
    means chunks that no longer exist (after a corpus change) can't linger."""
    texts = [c.embed_text(with_path=with_path) for c in chunks]
    vectors = embed_texts(model, texts, embedder, cache, model.doc_prefix, progress=progress)
    if client.collection_exists(name):
        client.delete_collection(name)
    client.create_collection(
        name, vectors_config=models.VectorParams(size=model.dim, distance=models.Distance.COSINE)
    )
    points = [
        models.PointStruct(
            id=point_id(c),
            vector=v,
            payload={
                "chunk_id": c.id,
                "doc_id": c.doc_id,
                "text": c.text,
                "prefix": c.prefix,
                "path": list(c.path),
                "anchors": list(c.anchors),
                **c.meta,
            },
        )
        for c, v in zip(chunks, vectors, strict=True)
    ]
    client.upload_points(name, points, batch_size=256, wait=True)
    return client.count(name, exact=True).count


def write_manifest(entry: dict, path: Path = MANIFEST) -> None:
    data = json.loads(path.read_text()) if path.exists() else {}
    data[entry["collection"]] = entry
    path.write_text(json.dumps(data, indent=2, sort_keys=True))


def main() -> None:
    from crochet_assistant.chunking import default_tokenizer
    from crochet_assistant.config import settings
    from crochet_assistant.corpus.load import load_corpus
    from crochet_assistant.embeddings import OllamaEmbedder

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--models", nargs="+", default=list(MODELS), choices=list(MODELS))
    ap.add_argument("--strategies", nargs="+", default=list(STRATEGIES), choices=list(STRATEGIES))
    ap.add_argument("--sizes", nargs="+", type=int, default=list(SIZES))
    ap.add_argument("--no-path", action="store_true", help="embed chunks without heading path")
    args = ap.parse_args()

    docs, tok, cache = load_corpus(), default_tokenizer(), EmbeddingCache()
    client, embedder, chash = QdrantClient(url=settings.qdrant_url), OllamaEmbedder(), corpus_hash()
    for model_key in args.models:
        model = MODELS[model_key]
        for strategy in args.strategies:
            for size in args.sizes:
                name = collection_name(strategy, size, model_key, not args.no_path)
                chunks = chunk_corpus(docs, strategy, size, tok)
                t0 = time.perf_counter()

                def progress(done, total, name=name, t0=t0):
                    rate = done / max(time.perf_counter() - t0, 1e-9)
                    eta = (total - done) / rate / 60 if rate else 0
                    msg = f"embedded {done}/{total} new ({rate:.1f}/s, ~{eta:.0f} min left)"
                    print(f"\r  {name}: {msg}", end="", flush=True)

                n = ingest(client, name, chunks, model, embedder, cache, not args.no_path, progress)
                print(f"\r{name}: {n} points in {time.perf_counter() - t0:.0f}s" + " " * 30)
                write_manifest(
                    {
                        "collection": name,
                        "model": model.name,
                        "strategy": strategy,
                        "max_tokens": size,
                        "with_path": not args.no_path,
                        "points": n,
                        "corpus_hash": chash,
                        "documents": len(docs),
                        "created": datetime.now(UTC).isoformat(timespec="seconds"),
                    }
                )


if __name__ == "__main__":
    main()

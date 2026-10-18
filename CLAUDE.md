# Crochet Pattern Assistant — project context for Claude Code

## What this is

A RAG assistant that explains crochet pattern notation (abbreviations, US vs UK terms,
repeats like `*...*` and `[ ] x times`, full rows/rounds). Documents are chunked, embedded
and stored in Qdrant; open-weight LLMs are served with Ollama (dev) and vLLM (GPU). A
Langfuse evaluation set benchmarks chunking strategies × embedding models × LLMs.
Portfolio/CV project.

## How to work with me

- My background is traditional ML (YOLOv7/v8, NLP feature engineering, clustering,
  recommendation systems) and software engineering. Explain each step and relate new
  concepts to traditional ML (embeddings ≈ dense learned features, Qdrant ≈ fast KNN index,
  eval set ≈ test set, benchmark ≈ grid search, Langfuse ≈ MLflow).
- Go one roadmap step at a time. Explain what and why before running commands, and stop
  at the end of each step so I can review.
- Ask before installing anything system-wide.

## Environment

- macOS (Intel, no NVIDIA GPU), zsh. Homebrew available.
- Anaconda is installed: `conda deactivate` before working here; uv manages Python and venv.
- uv installed in `~/.local/bin`.
- Ollama runs natively on the Mac (CPU), not in Docker. Qdrant runs in Docker
  (`docker compose up -d`). vLLM needs an NVIDIA GPU: runs on a rented/cloud GPU later.

## Stack and decisions so far

- Python 3.12, uv, src layout: `src/crochet_assistant/`; tests in `tests/`.
- Config via pydantic-settings, env prefix `CA_`, `.env` at project root.
- One OpenAI-compatible client for both Ollama and vLLM; only `base_url` changes.
- Dev models (small, CPU-friendly): LLM `qwen2.5:3b`, embeddings `nomic-embed-text`.
- Test marker `services` for tests that need Ollama + Qdrant (`uv run pytest -m services`).
- Data in `data/raw` and `data/processed` is git-ignored; a script downloads/rebuilds it.
- Add new dependencies only in the step that needs them.

## Roadmap

1. ⏳ **Project setup**: uv, config, ruff/pytest/pre-commit, Ollama + Qdrant running,
   smoke tests, push to GitHub
2. Scope + eval set first: `SCOPE.md` and ~50–100 questions in `eval/questions.yaml`
   (written before building, so they aren't biased by the system)
3. Corpus: collect sources (glossaries, US/UK tables, licensed patterns, own notes),
   download script, licence notes
4. Parse and clean → `data/processed/*.jsonl` with metadata (source, doc_type, terminology)
5. Chunking: 3 strategies (fixed tokens, recursive, structure-aware) + tests
6. Embeddings + Qdrant ingestion: one collection per chunking × embedding combination
7. Retrieval benchmark (hit@k, MRR) — cheap, no LLM; keep the best 2–3 combinations
8. RAG pipeline: retrieve → prompt → generate, with sources
9. Observability: Langfuse tracing
10. Generation benchmark: Langfuse dataset runs, LLM-as-judge (correctness, faithfulness),
    latency; vLLM on a GPU machine
11. FastAPI `POST /ask`, Docker Compose for the full stack, README with results table

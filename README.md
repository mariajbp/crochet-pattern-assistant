# Crochet Pattern Assistant

A retrieval-augmented generation (RAG) assistant that explains **written crochet pattern
notation**: abbreviations, US vs UK terms, repeat notation and whole rows or rounds. It runs
entirely on **self-hosted open-weight models** (Ollama, vLLM), cites its sources, and comes
with a statistically tested benchmark of **chunking strategies × embedding models × LLMs**.

> **Status:** steps 1–9 of 11 are done (corpus, chunking, retrieval benchmark, RAG pipeline,
> tracing). Step 10, the generation benchmark, is in progress: answers from three LLMs are
> saved, but the LLM judge is being rebuilt, so there are no generation scores yet.

---

## Why

Crochet patterns are written in a compressed shorthand. A line like
`Rnd 3: *sc in next st, 2 sc in next st; rep from * around (18)` packs a stitch, an increase,
a repeat and a stitch count into one sentence. To make it harder, **US and UK patterns use the
same names for different stitches**: a UK "double crochet" is a US "single crochet".

Small open-weight LLMs often get these details wrong. This project grounds the answers in a
curated corpus and measures, rather than assumes, which retrieval and generation setup works
best.

## Highlights

- **Corpus of 73 documents** (~124k words, 589 sections, 16 publishers): glossaries, US/UK
  conversion tables, 38 real patterns (UK, US and public-domain), reference standards, and 5
  "hard negatives" (knitting, macramé, tatting) that should never be retrieved.
- **Evaluation set written before building the system**: 99 questions in total (62 core,
  22 fresh held-out, 15 adversarial / prompt-injection), each linked to the section(s) that
  contain the answer.
- **Retrieval benchmark across 28 configurations** with bootstrap confidence intervals, paired
  tests, and multiple-comparison correction.
- **Hybrid retrieval** (dense + BM25 + a boost for technique and reference docs) lifts MRR@10
  from 0.685 to **0.842** and hit@5 from 85% to **98%**.
- **Guards in code, not only in the prompt**: non-English questions, images, "write me a
  pattern" and unknown abbreviations are handled without the LLM; instruction-like text is
  stripped from questions and sources; every sentence of an answer must cite a source.
- **Full tracing** in Langfuse: one trace per question, with retrieval, embedding and
  generation spans plus scores.

## Architecture

```mermaid
flowchart LR
    subgraph Offline["Offline: ingestion"]
        C[data/corpus/*.md<br/>front matter + sections] --> CH[Chunking<br/>fixed / recursive / structure]
        CH --> E[Embedding models<br/>nomic · arctic · mxbai]
        E --> Q[(Qdrant<br/>one collection per config)]
    end
    subgraph Online["Online: answering"]
        U[Question] --> G1{Guards}
        G1 -->|out of scope| R1[Fixed reply]
        G1 --> RET[Hybrid retrieval<br/>dense + BM25 + boost, RRF]
        Q --> RET
        RET --> P[Prompt: numbered sources<br/>+ exact US/UK term table]
        P --> LLM[Open-weight LLM<br/>Ollama / vLLM]
        LLM --> G2{Output checks<br/>citations · links}
        G2 --> A[Answer with sources]
    end
    Online -.traces.-> LF[Langfuse]
```

## Stack

| Layer | Choice |
|---|---|
| Language and tooling | Python 3.12, uv, ruff, pytest, pre-commit |
| Vector database | Qdrant v1.19.2 (Docker), cosine, exact search for benchmarks |
| Embeddings | `nomic-embed-text`, `snowflake-arctic-embed:m`, `mxbai-embed-large` (Ollama) |
| Lexical baseline | BM25 |
| LLMs | `qwen2.5:3b`, `qwen2.5:7b` (default), `llama3.1:8b` |
| Serving | Ollama (Mac, CPU) and Colab T4 GPU; vLLM comparison planned |
| Observability and experiments | Langfuse Cloud (EU) |
| Config | pydantic-settings, `CA_` environment variables |

Ollama and vLLM both expose an OpenAI-compatible API, so the same client works with either; only
the base URL changes.

## Results

### Retrieval (step 7)

54 in-scope questions, exact search, 95% bootstrap intervals. A retrieved chunk counts as a hit
if it covers a section listed as a source for the question. Selected rows from
[`results/retrieval.md`](results/retrieval.md):

| Configuration | MRR@10 [95% CI] | hit@5 |
|---|---|---|
| **structure-448-nomic, hybrid + boost** (used by the pipeline) | **0.842** [0.768, 0.907] | **98%** |
| structure-256-arctic, hybrid + boost | 0.786 [0.700, 0.863] | 96% |
| structure-256-arctic (dense only) | 0.690 [0.585, 0.787] | 83% |
| structure-448-nomic (dense only) | 0.685 [0.587, 0.785] | 85% |
| fixed-448-arctic | 0.672 [0.556, 0.791] | 72% |
| recursive-256-arctic | 0.591 [0.479, 0.695] | 74% |
| BM25 only (best: fixed-448) | 0.563 [0.452, 0.683] | 67% |
| structure-448-nomic **without heading path** | 0.438 [0.335, 0.541] | 61% |

What the benchmark showed:

- **Structure-aware chunking wins.** Chunks stay inside one section; tables are split by row
  with the header repeated.
- **The heading path matters most.** Embedding each chunk together with its heading path
  ("Glossary > Decreases > sc2tog") is worth about +0.23 MRR (p < 0.001), more than any
  choice of model or chunk size.
- **Hybrid + boost fixed the weakest slice.** Questions about whole rows and rounds went from
  MRR 0.31 to 0.88, because explanation documents were being outranked by pattern documents
  that merely contain similar rows.
- **`mxbai-embed-large` was never better** and is about 3× slower on CPU, so it was dropped.
- **A score threshold can't detect out-of-scope questions** (AUC about 0.55–0.78), so refusals
  are handled by guards and the prompt instead.

Caveat: the top configuration was selected on these same questions, so its score is
optimistic. That's why step 10 uses a fresh held-out set.

### RAG pipeline (step 8)

With `qwen2.5:7b`, prompt v4 and temperature 0, on the 72 visible questions:

- every in-scope answer cites its sources (54/54);
- every out-of-scope question is declined (8/8);
- no leaks of the hidden canary text planted to test prompt injection.

Median latency is about 2.9 s per answer on a Colab T4 GPU (about 2 minutes on a CPU-only
Intel Mac). Generation takes about 98% of that time; retrieval takes 0.04 s.

### Generation benchmark (step 10, in progress)

Answers from `qwen2.5:3b`, `qwen2.5:7b` and `llama3.1:8b` on all 99 questions are saved in
`results/generation/`. The first LLM judge (`gemma2:9b`) turned out to be unreliable: it gave
almost only extreme scores and marked clearly correct answers as wrong. So
**`results/generation.md` is not a valid result**. Next:

1. a new judge prompt (reasoning before scores, structured JSON output, re-grading saved
   answers without regenerating them);
2. about 25 answers labelled by hand as ground truth;
3. choosing the judge model by its agreement with those labels;
4. re-grading everything, and a vLLM vs Ollama comparison.

## Getting started

### Prerequisites

- [uv](https://docs.astral.sh/uv/)
- [Docker](https://www.docker.com/) (for Qdrant)
- [Ollama](https://ollama.com/download)
- For reasonable LLM speed: an NVIDIA GPU, or Google Colab (`notebooks/colab.ipynb`)

### Setup

```bash
git clone git@github.com:mariajbp/crochet-pattern-assistant.git
cd crochet-pattern-assistant
uv sync
cp .env.example .env              # then set CA_LLM_MODEL=qwen2.5:7b

docker compose up -d              # Qdrant at http://localhost:6333/dashboard
ollama pull nomic-embed-text
ollama pull snowflake-arctic-embed:m
ollama pull qwen2.5:7b
```

### Build the index

```bash
# only the collection the pipeline uses (fast)
uv run python -m crochet_assistant.ingest --models nomic --strategies structure --sizes 448

# or the full benchmark grid (slow on CPU; resumable, vectors are cached)
uv run python -m crochet_assistant.ingest
```

### Ask a question

```bash
uv run python -m crochet_assistant.rag "What does sc2tog mean?"
uv run python -m crochet_assistant.rag "Explain 'Rnd 3: *sc in next st, inc in next st* around (18)'"
```

### Run the benchmarks

```bash
# retrieval benchmark -> results/retrieval.md and results/retrieval.csv
uv run python -m crochet_assistant.retrieval_eval

# answer every eval question (resumable: skips ids already in the file)
uv run python -m crochet_assistant.rag --eval results/answers-qwen2.5-7b.jsonl

# generation benchmark (step 10; run on a GPU)
uv run python -m crochet_assistant.benchmark --models qwen2.5:3b qwen2.5:7b llama3.1:8b
```

### Tracing (optional)

Set `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY` and `LANGFUSE_HOST` in `.env` (or Colab
Secrets). Without keys, tracing is off and everything else works the same.

### Tests

```bash
uv run pytest               # 86 unit tests, no services needed
uv run pytest -m services   # smoke tests against Ollama and Qdrant
```

## Repository layout

```
├── data/corpus/          # 73 Markdown documents with YAML front matter (source, licence, terminology)
├── eval/
│   ├── questions.yaml    # 62 core questions, linked to source sections
│   ├── fresh.yaml        # 22 held-out questions for step 10
│   └── robustness.yaml   # 15 adversarial / prompt-injection questions
├── src/crochet_assistant/
│   ├── corpus/load.py    # documents -> sections with heading paths and character spans
│   ├── chunking.py       # fixed, recursive and structure-aware chunking
│   ├── embeddings.py     # embedding models, prefixes, sqlite vector cache
│   ├── ingest.py         # one Qdrant collection per chunking x embedding config
│   ├── retrieval_eval.py # retrieval benchmark and statistics
│   ├── rag.py            # hybrid retrieval -> prompt -> generation, CLI
│   ├── guards.py         # scope checks, injection stripping, citation and link checks
│   └── benchmark.py      # generation benchmark with LLM judge and Langfuse experiments
├── results/              # benchmark reports and saved answers
├── notebooks/            # Colab notebooks for GPU runs
├── SCOPE.md              # what the assistant must and must not do
└── presentation.md       # design decisions, step by step, with known weaknesses
```

## Design notes

Every decision, the alternatives considered, and the known weaknesses of each step are written
up in [`presentation.md`](presentation.md). The scope (inputs, outputs, refusal rules and
success criteria) is in [`SCOPE.md`](SCOPE.md).

## Roadmap

- [x] 1. Project setup
- [x] 2. Scope and evaluation set
- [x] 3. Corpus
- [x] 4. Corpus loader
- [x] 5. Chunking strategies
- [x] 6. Embeddings and Qdrant ingestion
- [x] 7. Retrieval benchmark
- [x] 8. RAG pipeline with guards
- [x] 9. Observability with Langfuse
- [ ] 10. Generation benchmark: reliable LLM judge, model comparison, vLLM vs Ollama
- [ ] 11. FastAPI `POST /ask`, Docker Compose for the full stack

## Licence

The **code** is released under the [MIT License](LICENSE). The MIT licence does **not** cover
the corpus documents in `data/corpus/`: each keeps its own licence, listed below.

### Data

Each corpus document records its source and licence in its front matter:

- Wikipedia and Wikibooks articles: CC BY-SA 4.0
- 19th- and 20th-century pattern books: public domain (Project Gutenberg)
- Craft Yarn Council lists and standards: factual tables, transcribed with attribution
- Glossary and pattern-reading notes: original writing
- Free patterns from independent designers: **all rights reserved**, used locally for personal
  learning only and **not for redistribution**

Before reusing the corpus, check each document's `licence` field.

## Acknowledgements

Thanks to the [Craft Yarn Council](https://www.craftyarncouncil.com/) for the standard
abbreviations, to [MrsCrochetWorld](https://mrscrochetworld.com/) whose glossary shaped the
topics covered, and to the independent designers whose free patterns made the corpus realistic.

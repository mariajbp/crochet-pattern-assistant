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
- End of every step, before committing: update `presentation.md` with a section for the
  step (what was done, why, the questions a senior AI engineer would ask with answers, and
  known weaknesses). Use real numbers from the repo, not estimates. `presentation.md` is
  git-ignored: keep it updated locally, never commit it.

## Environment

- macOS (Intel, no NVIDIA GPU), zsh. Homebrew available.
- Anaconda is installed: `conda deactivate` before working here; uv manages Python and venv.
- uv installed in `~/.local/bin`.
- Ollama runs natively on the Mac (CPU), not in Docker. Qdrant runs in Docker
  (`docker compose up -d`). vLLM needs an NVIDIA GPU: GPU benchmarks run on
  Google Colab (T4): clone the repo, same code, local servers in the notebook; benchmark runs
  must resume after a disconnect. Langfuse Cloud (a Mac-hosted Langfuse is unreachable from Colab).

## Stack and decisions so far

- Python 3.12, uv, src layout: `src/crochet_assistant/`; tests in `tests/`.
- Config via pydantic-settings, env prefix `CA_`, `.env` at project root.
- One OpenAI-compatible client for both Ollama and vLLM; only `base_url` changes.
- Dev models (small, CPU-friendly): LLM `qwen2.5:3b`, embeddings `nomic-embed-text`.
- Test marker `services` for tests that need Ollama + Qdrant (`uv run pytest -m services`).
- Corpus is hand-curated Markdown in `data/corpus/`, committed: the repo is private. 32 docs are
  all-rights-reserved / personal-use-only patterns: never make the repo public with them in its
  history (rewrite history first); the public demo serves only redistributable docs.
  `data/raw` and `data/processed` are git-ignored.
- Eval `source` = corpus section anchors `<doc id>#<heading slug>` (`corpus.slug`);
  `tests/test_eval.py` checks they resolve. Corpus examples must differ from eval questions.
- Add new dependencies only in the step that needs them.

## Roadmap

1. ✅ **Project setup**: uv, config, ruff/pytest/pre-commit, Ollama + Qdrant running,
   smoke tests, push to GitHub
2. ✅ Scope + eval set: `SCOPE.md`, 62 questions in `eval/questions.yaml` (12 drafted by
   Claude, reviewed by me)
3. ✅ Corpus in `data/corpus/*.md` (Markdown + YAML front matter with `licence` and
   `doc_type`, one file per source): 73 docs, ~124k words, 589 sections, 16 publishers.
   38 patterns (UK, US, dual US/UK, 19th-c UK and early/mid-20th-c US public-domain books),
   CYC lists and standards, Wikibooks/Wikipedia (CC BY-SA), own notes, 5 hard negatives.
   `terminology` may carry an era, e.g. `UK (19th century)`. Converted by hand from pages that
   robots.txt and site terms allow; no scraper in the repo. Grow it if step 7 hit@5 saturates.
4. ✅ Load corpus: `corpus.load.load_corpus()` → `Document` (front matter + body) with
   `Section`s (anchor, heading path, char span, text). Spans tile the body, so any chunk
   maps back to the anchors it overlaps. Rejects duplicate anchors and missing front matter.
5. ✅ Chunking (`chunking.py`): fixed tokens (overlap = size/8, word-snapped), recursive
   (headings → paragraphs → lines → sentences → words), structure-aware (within one section;
   tables split by row with the header repeated). Sizes 256 and 448 tokens (BERT WordPiece via
   `tokenizers`), so text + heading path (≤64) fits 512-token embedders. Chunks keep exact
   spans and covered anchors (≥50% of section or ≥25% of chunk); `embed_text(with_path)`.
6. ✅ Embeddings + Qdrant ingestion (`embeddings.py`, `ingest.py`): 3 models (nomic,
   mxbai-embed-large, snowflake-arctic-embed:m). Grid pruned (CPU cost: ~217 tokens/s for
   nomic, mxbai ~2.5× slower): nomic + arctic on all 6 chunk sets; mxbai only on the best
   1–2 chunk sets from step 7 (say so in the results). Collections named
   `<strategy>-<size>-<model>[-nopath]`, cosine, recreated on each ingest. Vectors cached in
   `data/processed/embeddings.sqlite` keyed by sha256(model + text); `manifest.json` records
   settings + corpus hash. Model prefixes per model card. Qdrant pinned to v1.19.2. Query
   with exact search in step 7 (small collections; removes ANN error from the benchmark).
7. ✅ Retrieval benchmark (`retrieval_eval.py`, `results/retrieval.md` + `.csv`): hit@k, MRR@10
   on 54 in-scope questions; BM25 baseline; bootstrap CIs, paired bootstrap (MRR) + McNemar
   (hit@5) vs the best, Bonferroni/Holm-corrected; slices; out-of-scope AUC; path ablation.
   Query = question only + model query prefix, exact search. Results:
   - Picks: **structure-256-arctic** (default, MRR 0.690, hit@5 83%) and **structure-448-nomic**
     (second, 0.685 / 85%). Top ~10 configs are statistically tied; picked on consistency + cost.
   - Heading path is the biggest effect: without it MRR drops ~0.23 (hit@5 83% → 56%), p<0.001.
   - mxbai (structure only) never better, 3× slower: dropped. BM25 best 0.563.
   - Weak: `row` questions (MRR ~0.3, pattern instances outrank explanations); out-of-scope
     top-score AUC ~0.55 (chance), so refusal can't be a score threshold. Step 8 to try:
     query rewriting, doc_type boost, hybrid BM25 + dense, reranker.
   - Robustness set drafted in `eval/robustness.yaml` (15 adversarial/injection, 5 held out),
     reviewed; not used by step 7.
8. ✅ RAG pipeline (`rag.py`, `guards.py`, `notebooks/colab.ipynb`, `results/answers-*.jsonl`):
   - Retrieval: structure-448-nomic, RRF (k=60) of dense + BM25 + dense on technique/reference
     docs ("hybrid + boost"): MRR 0.842, hit@5 98%, row MRR 0.31 → 0.88. Top 5.
   - LLM `qwen2.5:7b` (default now; 3B too weak), temperature 0, prompt v4: cite [n], fixed
     refusal sentence, correct false premises, question in `<question>` tags as data.
   - Guards in code: non-English / image / "write a pattern" / unknown quoted abbreviation
     answered without the LLM; exact US/UK term table as a trusted source; instruction-like text
     stripped from question and sources; links not in sources and canary leaks removed.
   - 7B v4 on 72 visible questions: 54/54 cite, 0/6 adversarial refused, 8/8 out of scope,
     no canary leaks. Still wrong: usuk-01, adv-01, adv-08, row-08 (for step 10).
   - Runs on Colab T4 (median 2.9 s/answer vs ~2 min on the Mac). Answers JSONL is resumable and
     keyed by model + prompt version. Prompt tuning stopped: 5 rounds on the same questions.
9. ✅ Observability (Langfuse Cloud, EU; `langfuse==4.16.0`): one trace per question, `ask` →
   `retrieve` → query embedding → generation (via the `langfuse.openai` drop-in); scores cited,
   refused, invalid_citations, guard; tags model, prompt version, collection; trace name = eval
   question id; session per eval run. Keys in `.env` (Mac) or Colab Secrets; off without keys.
   Full prompts sent unmasked (decision): never share trace links publicly. Traced 7B v4 run:
   72 traces, retrieval median 0.04 s, generation 2.9 s (~98% of the time). New orgs can't use
   the legacy `/api/public/traces`; read back with `/api/public/v2/observations`.
10. Generation benchmark: Langfuse dataset runs, LLM-as-judge (correctness, faithfulness),
    latency; vLLM on a GPU machine. **In progress** (`benchmark.py`, `notebooks/colab_step10.ipynb`):
    - Done: `eval/fresh.yaml` (22 held-out, review pending; 27 held out in total, 99 questions);
      Langfuse dataset `crochet-eval`; one experiment per model; answers for qwen2.5:3b,
      qwen2.5:7b, llama3.1:8b saved in `results/generation/*.jsonl` (keep: no need to regenerate).
    - **Judge broken**: gemma2:9b gave only (0,0,false) or (2,2,true) on all 297 answers, with
      clear mistakes (abbr-01 correct answer scored 0). `results/generation.md` is NOT valid.
      Likely cause: the prompt's JSON example had real values (copied), and one call for 3 scores.
    - Next: (1) judge prompt v2: reason before scores, placeholders, Ollama JSON-schema output,
      `--rejudge` mode (re-grade saved answers, no regeneration); (2) I label ~25 answers in a
      CSV (correctness 0/1/2, behaviour y/n) as ground truth; (3) pick the judge by agreement
      with my labels: gemma2:9b v2, phi4 / qwen2.5:14b, maybe an API model (decision pending:
      would send corpus snippets to the vendor; key in .env / Colab Secrets, never in chat);
      (4) re-judge all, report, vLLM vs Ollama (10e), write-up.
    - Notes: experiment runner is silent per question (add progress); Colab runtime disk is
      wiped when a session dies (consider saving results to Drive); 7B v4 usuk-03 converts
      dc -> sc (real error, judge right).
11. FastAPI `POST /ask`, Docker Compose for the full stack, README with results table.
    Later use: a chat in my own web app (just me now, clients in the future), as a separate
    service called with an API key. Plan for: follow-up questions (rewrite to standalone),
    auth + rate limit from day one, a `public` corpus flag (clients only get redistributable
    docs; re-benchmark that corpus), masking in Langfuse for client traffic, the step 10
    benchmark as a release gate. Hosting TBD (API model vs serverless GPU). Web app stack TBD.

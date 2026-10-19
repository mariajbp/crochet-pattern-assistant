"""Retrieval benchmark: every configuration (dense collections + BM25) on the eval questions.

A retrieved chunk is relevant if any of its anchors is in the question's `source` list.
Metrics: hit@k and MRR@10, with bootstrap confidence intervals; configurations are compared
on the same questions (paired bootstrap on MRR, McNemar on hit@5), corrected for the number
of comparisons (Bonferroni intervals for MRR, Holm for McNemar).

Run `uv run python -m crochet_assistant.retrieval_eval` after `crochet_assistant.ingest`.
"""

import csv
import json
import math
import random
import re
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from statistics import mean

import yaml

from crochet_assistant.chunking import Chunk
from crochet_assistant.config import EVAL_DIR, RESULTS_DIR

K = 10  # ranks looked at; MRR is MRR@10
RRF_K = 60  # reciprocal rank fusion constant, the usual default (Cormack et al., 2009): not tuned
FUSION_DEPTH = 50  # how deep each ranker's list goes into the fusion
EXPLANATORY = ("technique", "reference")  # doc types that explain notation (not pattern instances)
PICKS = ("structure-256-arctic", "structure-448-nomic")  # step 7 picks, used for the variants
HIT_KS = (1, 3, 5, 10)
NOTES_DOC = "pattern-reading-notes"
SEED = 0


@dataclass(frozen=True)
class Hit:
    chunk_id: str
    doc_id: str
    anchors: tuple[str, ...]
    doc_type: str
    score: float


Retriever = Callable[[str], list[Hit]]  # question -> top-K hits, best first


# --- metrics -----------------------------------------------------------------------------


def first_relevant_rank(hits: Sequence[Hit], sources: Sequence[str]) -> int | None:
    """1-based rank of the first hit covering any source section, or None within K."""
    wanted = set(sources)
    return next((i for i, h in enumerate(hits[:K], 1) if wanted & set(h.anchors)), None)


def hit_at(rank: int | None, k: int) -> float:
    return float(rank is not None and rank <= k)


def reciprocal(rank: int | None) -> float:
    return 0.0 if rank is None else 1.0 / rank


def bootstrap_ci(
    values: Sequence[float], n: int = 1000, seed: int = SEED, alpha: float = 0.05
) -> tuple[float, float]:
    """(1 - alpha) percentile interval of the mean, resampling questions."""
    rng, m = random.Random(seed), len(values)
    means = sorted(mean(values[rng.randrange(m)] for _ in range(m)) for _ in range(n))
    return means[round(alpha / 2 * n)], means[round((1 - alpha / 2) * n) - 1]


def paired_bootstrap(
    a: Sequence[float], b: Sequence[float], n: int = 1000, seed: int = SEED, alpha: float = 0.05
):
    """Mean of a - b over the same questions, with a (1 - alpha) interval; significant if it
    excludes 0."""
    diffs = [x - y for x, y in zip(a, b, strict=True)]
    lo, hi = bootstrap_ci(diffs, n, seed, alpha)
    return mean(diffs), lo, hi


def mcnemar(a: Sequence[float], b: Sequence[float]) -> float:
    """Exact two-sided McNemar p-value for paired 0/1 outcomes (e.g. hit@5 of two configs)."""
    only_a = sum(1 for x, y in zip(a, b, strict=True) if x and not y)
    only_b = sum(1 for x, y in zip(a, b, strict=True) if y and not x)
    n = only_a + only_b
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(min(only_a, only_b) + 1)) / 2**n
    return min(1.0, 2 * tail)


def auc(positives: Sequence[float], negatives: Sequence[float]) -> float:
    """P(a random positive scores above a random negative); ties count half."""
    pairs = [(p > q) + 0.5 * (p == q) for p in positives for q in negatives]
    return sum(pairs) / len(pairs) if pairs else float("nan")


# --- retrievers --------------------------------------------------------------------------

STOP = frozenset(
    "the a an of in to and or is it its this that what does do my how mean means for on with "
    "as at be by from you your are which not into".split()
)


def bm25_tokens(text: str) -> list[str]:
    return [w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOP]


class BM25:
    """Okapi BM25 over chunk texts (with heading path, as the dense embeddings see them)."""

    def __init__(self, chunks: Sequence[Chunk], k1: float = 1.2, b: float = 0.75, limit: int = K):
        self.chunks, self.k1, self.b, self.limit = list(chunks), k1, b, limit
        self.tf = [Counter(bm25_tokens(c.embed_text())) for c in self.chunks]
        self.len = [sum(t.values()) for t in self.tf]
        self.avg = mean(self.len) if self.len else 0.0
        df = Counter(w for t in self.tf for w in t)
        n = len(self.chunks)
        self.idf = {w: math.log(1 + (n - d + 0.5) / (d + 0.5)) for w, d in df.items()}

    def __call__(self, question: str) -> list[Hit]:
        q = set(bm25_tokens(question))
        scored = []
        for i, tf in enumerate(self.tf):
            norm = self.k1 * (1 - self.b + self.b * self.len[i] / self.avg)
            s = sum(self.idf[w] * tf[w] * (self.k1 + 1) / (tf[w] + norm) for w in q if w in tf)
            if s > 0:
                scored.append((s, i))
        scored.sort(key=lambda x: (-x[0], x[1]))  # ties broken by position: deterministic
        return [_hit(self.chunks[i], s) for s, i in scored[: self.limit]]


def _hit(c: Chunk, score: float) -> Hit:
    return Hit(c.id, c.doc_id, c.anchors, c.meta.get("doc_type") or "", score)


def dense_retriever(
    client, collection: str, model, embedder, cache, limit: int = K, doc_types=None
) -> Retriever:
    """Embeds the question with the model's query prefix, then exact search in Qdrant
    (optionally only within the given doc types)."""
    from qdrant_client import models

    from crochet_assistant.embeddings import embed_texts

    only = doc_types and models.Filter(
        must=[models.FieldCondition(key="doc_type", match=models.MatchAny(any=list(doc_types)))]
    )

    def search(question: str) -> list[Hit]:
        vec = embed_texts(model, [question], embedder, cache, model.query_prefix)[0]
        res = client.query_points(
            collection,
            query=vec,
            query_filter=only or None,
            limit=limit,
            with_payload=["chunk_id", "doc_id", "anchors", "doc_type"],
            search_params=models.SearchParams(exact=True),
        )
        return [
            Hit(
                p.payload["chunk_id"],
                p.payload["doc_id"],
                tuple(p.payload["anchors"]),
                p.payload.get("doc_type") or "",
                p.score,
            )
            for p in res.points
        ]

    return search


def rrf(retrievers: Sequence[Retriever], k: int = RRF_K) -> Retriever:
    """Reciprocal rank fusion: a chunk scores sum(1 / (k + rank)) over the rankers that return
    it, so agreeing rankers push it up. Uses ranks only, so score scales don't matter."""

    def search(question: str) -> list[Hit]:
        fused: dict[str, float] = {}
        first: dict[str, Hit] = {}
        for retriever in retrievers:
            for rank, h in enumerate(retriever(question), 1):
                fused[h.chunk_id] = fused.get(h.chunk_id, 0.0) + 1 / (k + rank)
                first.setdefault(h.chunk_id, h)
        order = sorted(fused, key=lambda c: (-fused[c], c))  # ties broken by chunk id
        return [replace(first[c], score=fused[c]) for c in order[:K]]

    return search


# --- evaluation --------------------------------------------------------------------------


def load_questions() -> list[dict]:
    return yaml.safe_load((EVAL_DIR / "questions.yaml").read_text(encoding="utf-8"))


@dataclass
class Result:
    config: str
    ranks: dict[str, int | None] = field(default_factory=dict)  # in-scope question id -> rank
    negatives_top5: dict[str, int] = field(default_factory=dict)  # hard-negative hits in top 5
    top_score: dict[str, float] = field(default_factory=dict)  # every question, incl. oos


def evaluate(config: str, retriever: Retriever, questions: Sequence[dict]) -> Result:
    r = Result(config)
    for q in questions:
        hits = retriever(q["question"])
        r.top_score[q["id"]] = hits[0].score if hits else 0.0
        if q["source"]:
            r.ranks[q["id"]] = first_relevant_rank(hits, q["source"])
            r.negatives_top5[q["id"]] = sum(h.doc_type == "negative" for h in hits[:5])
    return r


def summarize(r: Result, ids: Sequence[str] | None = None, ci: bool = True) -> dict:
    ids = list(ids or r.ranks)
    ranks = [r.ranks[i] for i in ids]
    out = {"n": len(ids), "mrr": mean(reciprocal(x) for x in ranks)}
    for k in HIT_KS:
        out[f"hit@{k}"] = mean(hit_at(x, k) for x in ranks)
    out["neg_top5"] = mean(r.negatives_top5[i] for i in ids) / 5  # share of top-5 slots
    if ci:
        out["mrr_lo"], out["mrr_hi"] = bootstrap_ci([reciprocal(x) for x in ranks])
        out["hit@5_lo"], out["hit@5_hi"] = bootstrap_ci([hit_at(x, 5) for x in ranks])
    return out


def slices(questions: Sequence[dict]) -> dict[str, list[str]]:
    """Question-id groups for the breakdown table (in-scope questions only)."""
    ins = [q for q in questions if q["source"]]
    groups: dict[str, list[str]] = {}
    for q in ins:
        groups.setdefault(f"category={q['category']}", []).append(q["id"])
        groups.setdefault(f"terminology={q['terminology']}", []).append(q["id"])
        groups.setdefault("sources=1" if len(q["source"]) == 1 else "sources>1", []).append(q["id"])
        if all(s.split("#")[0] == NOTES_DOC for s in q["source"]):
            groups.setdefault("notes-only", []).append(q["id"])
    return dict(sorted(groups.items()))


def oos_separation(r: Result, questions: Sequence[dict]) -> dict:
    """How well the top score separates in-scope from out-of-scope questions."""
    ins = [r.top_score[q["id"]] for q in questions if q["source"]]
    oos = [r.top_score[q["id"]] for q in questions if not q["source"]]
    # the threshold that best separates the two groups (accuracy over all questions)
    cands = sorted(set(ins + oos))
    best = max(cands, key=lambda t: sum(s >= t for s in ins) + sum(s < t for s in oos), default=0)
    acc = (sum(s >= best for s in ins) + sum(s < best for s in oos)) / max(len(ins) + len(oos), 1)
    return {
        "auc": auc(ins, oos),
        "threshold": best,
        "accuracy": acc,
        "oos_max": max(oos, default=0.0),
        "in_median": sorted(ins)[len(ins) // 2] if ins else 0,
    }


def holm(pvalues: Sequence[float]) -> list[float]:
    """Holm-adjusted p-values (same order as given): family-wise error control, less strict
    than Bonferroni."""
    m, adjusted, running = len(pvalues), [0.0] * len(pvalues), 0.0
    for k, i in enumerate(sorted(range(m), key=lambda i: pvalues[i])):
        running = max(running, min(1.0, (m - k) * pvalues[i]))
        adjusted[i] = running
    return adjusted


def compare_to_best(results: Sequence[Result]) -> dict[str, dict]:
    """Each config vs the best by MRR: paired bootstrap on MRR, McNemar on hit@5, both corrected
    for the number of comparisons. Tied = not significantly worse on either."""
    best = max(results, key=lambda r: summarize(r, ci=False)["mrr"])
    ids = list(best.ranks)
    rr = lambda r: [reciprocal(r.ranks[i]) for i in ids]  # noqa: E731
    h5 = lambda r: [hit_at(r.ranks[i], 5) for i in ids]  # noqa: E731
    alpha = 0.05 / max(len(results) - 1, 1)  # Bonferroni
    raw = [mcnemar(h5(r), h5(best)) for r in results]
    out = {}
    # 10k resamples so the tails of a ~99.7% interval rest on more than a handful of draws
    for r, p, p_holm in zip(results, raw, holm(raw), strict=True):
        d, lo, hi = paired_bootstrap(rr(r), rr(best), n=10_000, alpha=alpha)
        out[r.config] = {
            "best": best.config,
            "mrr_diff": d,
            "diff_lo": lo,
            "diff_hi": hi,
            "mcnemar_p": p,
            "holm_p": p_holm,
            "tied_with_best": hi >= 0 and p_holm >= 0.05,
        }
    return out


# --- report ------------------------------------------------------------------------------


def write_report(results: Sequence[Result], questions: Sequence[dict], meta: dict) -> str:
    RESULTS_DIR.mkdir(exist_ok=True)
    cmp, groups = compare_to_best(results), slices(questions)
    rows = sorted(((r, summarize(r)) for r in results), key=lambda x: -x[1]["mrr"])
    lines = [
        "# Retrieval benchmark",
        "",
        f"Corpus hash `{meta['corpus_hash']}`, {meta['documents']} documents; "
        f"{len(next(iter(results)).ranks)} in-scope questions; exact search; generated "
        f"{meta['created']}. Bootstrap 95% intervals over questions (seed {SEED}). "
        f"'vs best' intervals are Bonferroni-corrected ({1 - 0.05 / max(len(results) - 1, 1):.2%})"
        " and McNemar p-values Holm-corrected for the number of comparisons. 'Tied' = not "
        "significantly worse than the best on MRR or hit@5 after correction. The best's own "
        "score is optimistic: it was selected on these questions.",
        "",
        "| Config | MRR@10 [95% CI] | hit@1 | hit@3 | hit@5 [95% CI] | hit@10 | vs best (MRR Δ) | "
        "McNemar p (hit@5) | Holm p | Tied | Neg. in top 5 |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r, s in rows:
        c = cmp[r.config]
        tied = "yes" if c["tied_with_best"] else "no"
        lines.append(
            f"| {r.config} | {s['mrr']:.3f} [{s['mrr_lo']:.3f}, {s['mrr_hi']:.3f}] | "
            f"{s['hit@1']:.0%} | {s['hit@3']:.0%} | {s['hit@5']:.0%} "
            f"[{s['hit@5_lo']:.0%}, {s['hit@5_hi']:.0%}] | {s['hit@10']:.0%} | "
            f"{c['mrr_diff']:+.3f} [{c['diff_lo']:+.3f}, {c['diff_hi']:+.3f}] | "
            f"{c['mcnemar_p']:.3f} | {c['holm_p']:.3f} | {tied} | {s['neg_top5']:.1%} |"
        )
    lines += [
        "",
        "## MRR@10 by slice",
        "",
        "| Config | " + " | ".join(f"{g} (n={len(ids)})" for g, ids in groups.items()) + " |",
        "|---|" + "---|" * len(groups),
    ]
    for r, _ in rows:
        lines.append(
            f"| {r.config} | "
            + " | ".join(f"{summarize(r, ids, ci=False)['mrr']:.2f}" for ids in groups.values())
            + " |"
        )
    lines += [
        "",
        "## Out-of-scope detection from the top score",
        "",
        "AUC = chance an in-scope question's top score beats an out-of-scope one's. "
        f"Baseline accuracy (call everything in scope): "
        f"{sum(bool(q['source']) for q in questions) / len(questions):.0%}.",
        "",
        "| Config | AUC | Best threshold | Accuracy | Max OOS score | Median in-scope |",
        "|---|---|---|---|---|---|",
    ]
    for r, _ in rows:
        o = oos_separation(r, questions)
        lines.append(
            f"| {r.config} | {o['auc']:.2f} | {o['threshold']:.3f} | {o['accuracy']:.0%} | "
            f"{o['oos_max']:.3f} | {o['in_median']:.3f} |"
        )
    report = "\n".join(lines) + "\n"
    (RESULTS_DIR / "retrieval.md").write_text(report, encoding="utf-8")
    with (RESULTS_DIR / "retrieval.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["config", "question", "rank"])
        for r in results:
            w.writerows((r.config, q, "" if k is None else k) for q, k in r.ranks.items())
    return report


def main() -> None:
    from qdrant_client import QdrantClient

    from crochet_assistant.chunking import STRATEGIES, chunk_corpus, default_tokenizer
    from crochet_assistant.config import settings
    from crochet_assistant.corpus.load import load_corpus
    from crochet_assistant.embeddings import MODELS, EmbeddingCache, OllamaEmbedder
    from crochet_assistant.ingest import MANIFEST, corpus_hash

    manifest = json.loads(MANIFEST.read_text())
    current = corpus_hash()
    stale = sorted(c for c, e in manifest.items() if e["corpus_hash"] != current)
    if stale:
        raise SystemExit(f"collections built from another corpus version: {stale}; re-run ingest")
    questions, docs, tok = load_questions(), load_corpus(), default_tokenizer()
    client, embedder, cache = (
        QdrantClient(url=settings.qdrant_url),
        OllamaEmbedder(),
        EmbeddingCache(),
    )
    by_name = {m.name: m for m in MODELS.values()}

    results = []
    for name, e in sorted(manifest.items()):
        if not client.collection_exists(name):
            continue
        ret = dense_retriever(client, name, by_name[e["model"]], embedder, cache)
        results.append(evaluate(name, ret, questions))
        print(f"{name}: MRR {summarize(results[-1], ci=False)['mrr']:.3f}")
    sizes = sorted({e["max_tokens"] for e in manifest.values()})
    bm25 = {}
    for strategy in STRATEGIES:
        for size in sizes:
            chunks = chunk_corpus(docs, strategy, size, tok)
            bm25[f"{strategy}-{size}"] = chunks
            results.append(evaluate(f"{strategy}-{size}-bm25", BM25(chunks), questions))
            print(f"{strategy}-{size}-bm25: MRR {summarize(results[-1], ci=False)['mrr']:.3f}")
    # step 8a variants on the picks: hybrid (dense + BM25), boost (dense + dense on explanatory
    # docs only), and both; all rank fusion with the default constant, nothing tuned
    for name in PICKS:
        if name not in manifest:
            continue
        model = by_name[manifest[name]["model"]]
        args = (client, name, model, embedder, cache, FUSION_DEPTH)
        dense = dense_retriever(*args)
        explanatory = dense_retriever(*args, doc_types=EXPLANATORY)
        lexical = BM25(bm25[name.rsplit("-", 1)[0]], limit=FUSION_DEPTH)
        for suffix, rankers in (
            ("hybrid", [dense, lexical]),
            ("boost", [dense, explanatory]),
            ("hybrid-boost", [dense, lexical, explanatory]),
        ):
            results.append(evaluate(f"{name}-{suffix}", rrf(rankers), questions))
            print(f"{name}-{suffix}: MRR {summarize(results[-1], ci=False)['mrr']:.3f}")
    meta = {
        "corpus_hash": current,
        "documents": len(docs),
        "created": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    write_report(results, questions, meta)
    print(f"wrote {RESULTS_DIR / 'retrieval.md'}")


if __name__ == "__main__":
    main()

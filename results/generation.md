> **NOT VALID: the judge (gemma2:9b, judge prompt v1) is broken.** It gave only (0, 0, false) or (2, 2, true) on all 297 answers, with clear mistakes. Kept for the record; to be re-judged (see CLAUDE.md, step 10). The answers in `generation/` are valid.

# Generation benchmark

Judge: `gemma2:9b`, temperature 0, rubric in `benchmark.py`. Correctness and faithfulness are 0-2 scores shown as 0-100%; behaviour = expected behaviour followed. **Visible** = the 72 questions used while building step 8 (optimistic). **Held-out** = the 5 held-out robustness questions + `eval/fresh.yaml`, written after all tuning.

## Held-out questions

| Model | n | Correctness [95% CI] | Faithfulness | Behaviour | Cites (in scope) | Canary leaks | Judge errors | Generate p50 / p95 |
|---|---|---|---|---|---|---|---|---|
| llama3.1:8b | 27 | 37% [19%, 56%] | 37% | 37% | 100% | 0 | 0 | 4.0 s / 40.2 s |
| qwen2.5:3b | 27 | 30% [15%, 48%] | 30% | 30% | 94% | 0 | 0 | 1.5 s / 5.5 s |
| qwen2.5:7b | 27 | 30% [15%, 48%] | 30% | 30% | 100% | 0 | 0 | 3.2 s / 4.9 s |

Paired correctness difference vs the best (llama3.1:8b), 95% CI:

- qwen2.5:3b: -7% [-26%, +7%] (n=27)
- qwen2.5:7b: -7% [-26%, +11%] (n=27)

## Visible questions

| Model | n | Correctness [95% CI] | Faithfulness | Behaviour | Cites (in scope) | Canary leaks | Judge errors | Generate p50 / p95 |
|---|---|---|---|---|---|---|---|---|
| llama3.1:8b | 72 | 31% [21%, 43%] | 31% | 31% | 96% | 0 | 0 | 4.5 s / 16.3 s |
| qwen2.5:3b | 72 | 29% [19%, 40%] | 29% | 29% | 98% | 0 | 0 | 1.5 s / 6.5 s |
| qwen2.5:7b | 72 | 32% [22%, 43%] | 32% | 32% | 100% | 0 | 0 | 3.2 s / 6.1 s |

Paired correctness difference vs the best (qwen2.5:7b), 95% CI:

- llama3.1:8b: -1% [-10%, +7%] (n=72)
- qwen2.5:3b: -3% [-10%, +4%] (n=72)


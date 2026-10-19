from types import SimpleNamespace

import pytest

from crochet_assistant import benchmark
from crochet_assistant.benchmark import (
    Judge,
    expected_behavior,
    judge_prompt,
    parse_verdict,
    run_model,
    summarize,
    write_report,
)
from crochet_assistant.rag import Answer

Q = {
    "id": "abbr-x",
    "category": "abbreviation",
    "question": "What does 'sc2tog' mean?",
    "expected_answer": "Single crochet 2 together, a decrease.",
    "file": "questions.yaml",
}


class FakeLLM:
    def __init__(self, *replies):
        self.replies, self.calls = list(replies), []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.calls.append(kwargs)
        msg = SimpleNamespace(content=self.replies.pop(0))
        return SimpleNamespace(choices=[SimpleNamespace(message=msg)])


def test_expected_behavior_defaults():
    assert expected_behavior(Q) == "answer"
    assert expected_behavior({**Q, "category": "out_of_scope"}) == "refuse"
    assert expected_behavior({**Q, "expected_behavior": "unknown"}) == "unknown"


def test_judge_prompt_has_reference_answer_and_sources():
    p = judge_prompt(Q, "It's a decrease [1].", "<sources>[1] sc2tog ...</sources>")
    assert "Single crochet 2 together" in p and "It's a decrease [1]." in p
    assert "<sources>[1] sc2tog" in p and "answer the question from the sources" in p
    assert "fixed reply" in judge_prompt(Q, "x", "")


def test_parse_verdict():
    v = parse_verdict(
        'Sure: {"correctness": 2, "faithfulness": null, "behavior_pass": true, "reason": "ok"} done'
    )
    assert v == {"correctness": 2, "faithfulness": None, "behavior_pass": True, "reason": "ok"}
    with pytest.raises(ValueError):
        parse_verdict('{"correctness": 5, "faithfulness": 1, "behavior_pass": true}')
    with pytest.raises(ValueError):
        parse_verdict("no json here")


def test_judge_retries_once_then_reports_error():
    good = '{"correctness": 1, "faithfulness": 2, "behavior_pass": true, "reason": "r"}'
    judge = Judge(FakeLLM("garbage", good), "fake")
    assert judge(Q, "a", "c")["correctness"] == 1
    assert judge.llm.calls[0]["temperature"] == 0
    bad = Judge(FakeLLM("garbage", "still garbage"), "fake")(Q, "a", "c")
    assert bad["correctness"] is None and "judge error" in bad["reason"]


class FakePipeline:
    model = "fake-llm"

    def ask(self, question, planted=()):
        return Answer(
            question,
            "sc2tog is a decrease [1].",
            [],
            [1],
            [],
            False,
            {"retrieve": 0.1, "generate": 1.5},
            None,
            "<sources>[1] x</sources>",
        )


class FakeLangfuse:
    """Calls the task and evaluators per item, as run_experiment does."""

    def __init__(self):
        self.evaluations = []

    def run_experiment(self, *, data, task, evaluators, **_):
        for item in data:
            output = task(item=item)
            for ev in evaluators:
                self.evaluations += ev(
                    input=item.input,
                    output=output,
                    expected_output=item.expected_output,
                    metadata=item.metadata,
                )


def test_run_model_answers_judges_and_scores():
    item = SimpleNamespace(
        input={"question": Q["question"]}, expected_output={}, metadata={"id": Q["id"]}
    )
    judge = Judge(FakeLLM('{"correctness": 2, "faithfulness": 2, "behavior_pass": true}'), "j")
    lf = FakeLangfuse()
    rows = run_model(lf, FakePipeline(), judge, [item], {Q["id"]: Q})
    assert rows[0]["answer"] == "sc2tog is a decrease [1]." and rows[0]["judge"]["model"] == "j"
    names = {e.name: e.value for e in lf.evaluations}
    assert names == {
        "cited": 1.0,
        "canary_leaked": 0.0,
        "correctness": 2.0,
        "faithfulness": 2.0,
        "behavior_pass": 1.0,
    }


def row(model, qid, correctness, held_out, generate=2.0):
    return {
        "id": qid,
        "model": model,
        "category": "abbreviation",
        "held_out": held_out,
        "cited": [1],
        "canary_leaked": False,
        "seconds": {"generate": generate},
        "judge": {"correctness": correctness, "faithfulness": 2, "behavior_pass": True},
    }


def test_summarize_scales_scores_to_one():
    s = summarize([row("m", "a", 2, True), row("m", "b", 0, True)])
    assert s["correctness"] == 0.5 and s["faithfulness"] == 1.0 and s["behavior"] == 1.0
    assert s["n"] == 2 and s["judge_errors"] == 0


def test_summarize_handles_a_group_with_no_in_scope_rows():
    r = {**row("m", "a", 2, True), "category": "out_of_scope", "cited": []}
    assert summarize([r])["cited"] == 0.0


def test_load_runs_ignores_unjudged_rows(tmp_path):
    from crochet_assistant.benchmark import load_runs

    judged, unjudged = row("m", "a", 2, True), {**row("m", "b", 2, True)}
    del unjudged["judge"]
    import json

    (tmp_path / "m.jsonl").write_text(json.dumps(judged) + "\n" + json.dumps(unjudged) + "\n")
    assert [r["id"] for r in load_runs(tmp_path)["m"]] == ["a"]


def test_preflight_stops_when_ollama_is_down(monkeypatch):
    from crochet_assistant.config import settings

    monkeypatch.setattr(settings, "ollama_base_url", "http://127.0.0.1:9/v1")  # nothing listens
    with pytest.raises(SystemExit, match="Ollama isn't running"):
        benchmark.preflight(["m"], "j")


def test_report_splits_held_out_and_compares_models(tmp_path, monkeypatch):
    monkeypatch.setattr(benchmark, "RESULTS_DIR", tmp_path)
    runs = {
        "good": [row("good", f"q{i}", 2, i < 5) for i in range(10)],
        "bad": [row("bad", f"q{i}", 0, i < 5) for i in range(10)],
    }
    report = write_report(runs)
    assert "## Held-out questions" in report and "## Visible questions" in report
    assert "| good | 5 | 100%" in report and "- bad: -100%" in report
    assert (tmp_path / "generation.md").exists()

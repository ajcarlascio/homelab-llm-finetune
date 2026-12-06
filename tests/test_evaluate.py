import asyncio
import json

from llmft.classifiers import Output
from llmft.cli import main
from llmft.data import Example
from llmft.evaluate import evaluate, report, save_run


class Echo:
    """Predicts the first word of the message, and fails on demand."""

    name = "echo"

    def __init__(self) -> None:
        self.calls = 0

    async def classify(self, text: str) -> Output:
        self.calls += 1
        if text == "boom":
            raise ConnectionError("server went away")
        return Output(predicted=text.split()[0], raw=text, latency_ms=12.0)

    async def aclose(self) -> None:
        return None


def test_evaluate_warms_up_and_survives_a_failure(capsys):
    classifier = Echo()
    examples = [Example("a hi", "a"), Example("b hi", "a"), Example("boom", "c")]
    predictions = asyncio.run(evaluate(classifier, examples, concurrency=2, progress=False))
    assert classifier.calls == 4  # the warm-up call plus one per example
    assert [p.correct for p in predictions] == [True, False, False]
    assert predictions[2].error == "ConnectionError: server went away"


def test_save_and_report(tmp_path, capsys):
    predictions = asyncio.run(
        evaluate(Echo(), [Example("a x", "a"), Example("a y", "b")], progress=False)
    )
    summary = save_run(tmp_path, "echo-run", {"model": "echo", "split": "val"}, predictions)
    assert summary["accuracy"] == 0.5
    saved = json.loads((tmp_path / "echo-run" / "summary.json").read_text())
    assert saved["model"] == "echo"
    assert len((tmp_path / "echo-run" / "predictions.jsonl").read_text().splitlines()) == 2

    table = report(tmp_path)
    assert "| echo-run | echo | val (2) | 50.0% |" in table
    assert main(["--results-dir", str(tmp_path), "report"]) == 0
    assert "echo-run" in capsys.readouterr().out


def test_report_with_no_results(tmp_path):
    assert report(tmp_path).startswith("No results yet")

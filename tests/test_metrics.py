import pytest

from llmft.metrics import Prediction, macro_f1, percentile, summarize


def test_macro_f1_by_hand():
    golds = ["a", "a", "b", "b"]
    preds = ["a", "b", "b", None]
    # a: precision 1/1, recall 1/2 -> F1 2/3. b: precision 1/2, recall 1/2 -> F1 1/2.
    assert macro_f1(golds, preds) == pytest.approx((2 / 3 + 1 / 2) / 2)


def test_perfect_and_empty():
    assert macro_f1(["a", "b"], ["a", "b"]) == 1.0
    assert macro_f1([], []) == 0.0


def test_percentile_nearest_rank():
    values = [float(v) for v in range(1, 101)]
    assert percentile(values, 50) == 50
    assert percentile(values, 95) == 95
    assert percentile([], 50) == 0.0


def test_summary_counts_invalid_and_errors_separately():
    predictions = [
        Prediction("t1", "a", "a", 100, input_tokens=10, output_tokens=2, cost_usd=0.001),
        Prediction("t2", "a", "b", 300),
        Prediction("t3", "b", None, 200),
        Prediction("t4", "b", None, 0, error="ConnectError: refused"),
    ]
    summary = summarize(predictions)
    assert summary["accuracy"] == 0.25
    assert summary["invalid"] == 1
    assert summary["errors"] == 1
    assert summary["latency_ms"]["p50"] == 200  # failed calls aren't timed
    assert summary["cost_per_1k_usd"] == 0.25
    assert summary["top_confusions"][0] == {"gold": "a", "predicted": "b", "count": 1}

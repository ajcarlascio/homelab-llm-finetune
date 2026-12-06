"""Scoring: accuracy, macro-F1, latency percentiles and cost."""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass
from typing import Any


@dataclass
class Prediction:
    text: str
    gold: str
    predicted: str | None  # None when the output wasn't a valid label, or the call failed
    latency_ms: float
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    error: str | None = None

    @property
    def correct(self) -> bool:
        return self.predicted == self.gold


def macro_f1(golds: list[str], predicted: list[str | None]) -> float:
    """F1 for each gold label, averaged with equal weight, so rare intents count as much as
    common ones. An invalid prediction is a miss for the gold label and nothing else."""
    labels = sorted(set(golds))
    true_pos: Counter[str] = Counter()
    false_pos: Counter[str] = Counter()
    false_neg: Counter[str] = Counter()
    for gold, pred in zip(golds, predicted, strict=True):
        if pred == gold:
            true_pos[gold] += 1
        else:
            false_neg[gold] += 1
            if pred is not None:
                false_pos[pred] += 1
    scores = []
    for label in labels:
        tp, fp, fn = true_pos[label], false_pos[label], false_neg[label]
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        total = precision + recall
        scores.append(2 * precision * recall / total if total else 0.0)
    return sum(scores) / len(scores) if scores else 0.0


def percentile(values: list[float], pct: float) -> float:
    """Nearest-rank percentile."""
    if not values:
        return 0.0
    ordered = sorted(values)
    rank = max(1, math.ceil(pct / 100 * len(ordered)))
    return ordered[rank - 1]


def summarize(predictions: list[Prediction]) -> dict[str, Any]:
    n = len(predictions)
    golds = [p.gold for p in predictions]
    predicted = [p.predicted for p in predictions]
    latencies = [p.latency_ms for p in predictions if p.error is None]
    cost = sum(p.cost_usd for p in predictions)
    confusions = Counter(
        (p.gold, p.predicted or "(invalid)") for p in predictions if not p.correct and not p.error
    )
    return {
        "examples": n,
        "accuracy": round(sum(p.correct for p in predictions) / n, 4) if n else 0.0,
        "macro_f1": round(macro_f1(golds, predicted), 4),
        "invalid": sum(p.predicted is None and p.error is None for p in predictions),
        "errors": sum(p.error is not None for p in predictions),
        "latency_ms": {
            "p50": round(percentile(latencies, 50), 1),
            "p95": round(percentile(latencies, 95), 1),
            "mean": round(sum(latencies) / len(latencies), 1) if latencies else 0.0,
        },
        "tokens": {
            "input": sum(p.input_tokens for p in predictions),
            "output": sum(p.output_tokens for p in predictions),
        },
        "cost_usd": round(cost, 6),
        "cost_per_1k_usd": round(cost / n * 1000, 4) if n else 0.0,
        "top_confusions": [
            {"gold": gold, "predicted": pred, "count": count}
            for (gold, pred), count in confusions.most_common(10)
        ],
    }

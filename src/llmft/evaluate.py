"""Run a classifier over a set of examples, then save and compare the results."""

from __future__ import annotations

import asyncio
import json
import time
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from llmft.classifiers import Classifier
from llmft.data import Example
from llmft.metrics import Prediction, summarize

WARM_UP_TEXT = "I still haven't received my new card."


async def evaluate(
    classifier: Classifier,
    examples: list[Example],
    *,
    concurrency: int = 1,
    progress: bool = True,
) -> list[Prediction]:
    """Classify every example. One untimed warm-up call goes first: it fails fast if the
    endpoint is wrong, and keeps cold-start time out of the latency numbers."""
    await classifier.classify(WARM_UP_TEXT)
    semaphore = asyncio.Semaphore(concurrency)
    done = 0

    async def one(example: Example) -> Prediction:
        nonlocal done
        async with semaphore:
            try:
                output = await classifier.classify(example.text)
                prediction = Prediction(
                    text=example.text,
                    gold=example.label,
                    predicted=output.predicted,
                    latency_ms=round(output.latency_ms, 1),
                    input_tokens=output.input_tokens,
                    output_tokens=output.output_tokens,
                    cost_usd=output.cost_usd,
                )
            except Exception as exc:  # one failed call shouldn't sink the whole run
                prediction = Prediction(
                    text=example.text,
                    gold=example.label,
                    predicted=None,
                    latency_ms=0.0,
                    error=f"{type(exc).__name__}: {exc}",
                )
        done += 1
        if progress and (done % 100 == 0 or done == len(examples)):
            print(f"  {done}/{len(examples)}", flush=True)
        return prediction

    return list(await asyncio.gather(*(one(e) for e in examples)))


def save_run(
    results_dir: Path, name: str, meta: dict[str, Any], predictions: list[Prediction]
) -> dict[str, Any]:
    """Write predictions.jsonl and summary.json under results_dir/name. Returns the summary."""
    run_dir = results_dir / name
    run_dir.mkdir(parents=True, exist_ok=True)
    with (run_dir / "predictions.jsonl").open("w", encoding="utf-8") as f:
        for prediction in predictions:
            f.write(json.dumps(asdict(prediction), ensure_ascii=False) + "\n")
    summary = {
        "name": name,
        "created": datetime.now(UTC).isoformat(timespec="seconds"),
        **meta,
        **summarize(predictions),
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def report(results_dir: Path) -> str:
    """A Markdown table of every saved run, best accuracy first."""
    summaries = [
        json.loads(path.read_text(encoding="utf-8"))
        for path in sorted(results_dir.glob("*/summary.json"))
    ]
    if not summaries:
        return "No results yet. Run `llmft baseline` or `llmft bench` first."
    summaries.sort(key=lambda s: s["accuracy"], reverse=True)
    rows = [
        "| Run | Model | Split (n) | Accuracy | Macro-F1 | p50 ms | p95 ms | $ per 1k |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for s in summaries:
        rows.append(
            f"| {s['name']} | {s.get('model', '?')} | {s.get('split', '?')} ({s['examples']}) "
            f"| {s['accuracy']:.1%} | {s['macro_f1']:.3f} | {s['latency_ms']['p50']:.0f} "
            f"| {s['latency_ms']['p95']:.0f} | {s['cost_per_1k_usd']:.3f} |"
        )
    return "\n".join(rows)


def default_name(prefix: str) -> str:
    return f"{prefix}-{time.strftime('%Y%m%d-%H%M%S')}"

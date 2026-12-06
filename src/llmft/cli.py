"""The `llmft` command: data, baseline, bench, train, export, report."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from llmft import data
from llmft.classifiers import Classifier, ClaudeClassifier, LlamaCppClassifier
from llmft.evaluate import default_name, evaluate, report, save_run
from llmft.profiles import PROFILES


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.handler(args)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="llmft", description="Fine-tune, serve and measure a small intent classifier."
    )
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    commands = parser.add_subparsers(required=True, metavar="COMMAND")

    p = commands.add_parser("data", help="download Banking77 and write the splits")
    p.set_defaults(handler=cmd_data)

    p = commands.add_parser("baseline", help="score Claude, zero-shot (costs a little money)")
    p.add_argument("--model", default="claude-haiku-5-5")
    p.add_argument("--effort", default="low", help="Claude's effort setting; '' for default")
    _add_eval_args(p, concurrency=8)
    p.set_defaults(handler=cmd_baseline)

    p = commands.add_parser("bench", help="score a model served by llama.cpp's llama-server")
    p.add_argument("--url", required=True, help="e.g. http://192.0.2.10:8091")
    p.add_argument("--api-key-file", type=Path, help="file holding the server's API key")
    p.add_argument("--style", choices=["finetuned", "zero-shot"], default="finetuned")
    p.add_argument("--model", required=True, help="a label for the report, e.g. qwen3-0.6b-q8")
    _add_eval_args(p, concurrency=1)
    p.set_defaults(handler=cmd_bench)

    p = commands.add_parser("train", help="fine-tune a LoRA adapter (needs the train extra)")
    p.add_argument("--profile", choices=sorted(PROFILES), required=True)
    p.add_argument("--base-model", default=None, help="Hugging Face ID or local path")
    p.add_argument("--epochs", type=float)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--rank", type=int, default=16, help="LoRA rank")
    p.add_argument("--limit", type=int, help="train on this many examples (quick tests)")
    p.add_argument("--run-dir", type=Path, help="default: runs/<profile>-<time>")
    p.set_defaults(handler=cmd_train)

    p = commands.add_parser("export", help="merge an adapter and make GGUF files")
    p.add_argument("run_dir", type=Path)
    p.add_argument("--run", action="store_true", help="run the Docker commands too")
    p.set_defaults(handler=cmd_export)

    p = commands.add_parser("report", help="compare every saved run")
    p.set_defaults(handler=cmd_report)
    return parser


def _add_eval_args(p: argparse.ArgumentParser, *, concurrency: int) -> None:
    p.add_argument("--split", choices=data.SPLITS, default="val")
    p.add_argument("--limit", type=int, default=500, help="0 for the whole split")
    p.add_argument("--concurrency", type=int, default=concurrency)
    p.add_argument("--name", help="results folder name; default: model and time")


def cmd_data(args: argparse.Namespace) -> int:
    args.data_dir.mkdir(parents=True, exist_ok=True)
    counts = data.prepare(args.data_dir)
    print(", ".join(f"{name}: {n:,}" for name, n in counts.items()))
    return 0


def cmd_baseline(args: argparse.Namespace) -> int:
    if not os.environ.get("ANTHROPIC_API_KEY"):
        print("Set ANTHROPIC_API_KEY first.", file=sys.stderr)
        return 2
    labels = data.load_labels(args.data_dir)
    classifier = ClaudeClassifier(labels, model=args.model, effort=args.effort or None)
    meta = {"model": args.model, "kind": "claude", "effort": args.effort or "default"}
    return _run_eval(args, classifier, meta)


def cmd_bench(args: argparse.Namespace) -> int:
    labels = data.load_labels(args.data_dir)
    api_key = os.environ.get("LLMFT_API_KEY")
    if args.api_key_file:
        api_key = args.api_key_file.read_text(encoding="utf-8").strip()
    classifier = LlamaCppClassifier(
        args.url, labels, style=args.style, api_key=api_key, name=args.model
    )
    meta = {"model": args.model, "kind": "llama.cpp", "style": args.style}
    return _run_eval(args, classifier, meta)


def _run_eval(args: argparse.Namespace, classifier: Classifier, meta: dict[str, Any]) -> int:
    examples = data.sample(data.load(args.data_dir, args.split), args.limit)
    name = args.name or default_name(meta["model"].replace("/", "_"))
    print(f"Scoring {meta['model']} on {len(examples)} {args.split} examples...")

    async def go() -> list[Any]:
        try:
            return await evaluate(classifier, examples, concurrency=args.concurrency)
        finally:
            await classifier.aclose()

    predictions = asyncio.run(go())
    summary = save_run(args.results_dir, name, {**meta, "split": args.split}, predictions)
    print(
        f"\nAccuracy {summary['accuracy']:.1%}, macro-F1 {summary['macro_f1']:.3f}, "
        f"p50 {summary['latency_ms']['p50']:.0f} ms, p95 {summary['latency_ms']['p95']:.0f} ms, "
        f"invalid {summary['invalid']}, errors {summary['errors']}, "
        f"cost ${summary['cost_usd']:.4f}"
    )
    print(f"Saved to {args.results_dir / name}")
    return 0 if summary["errors"] == 0 else 1


def cmd_train(args: argparse.Namespace) -> int:
    try:
        from llmft.train import DEFAULT_BASE_MODEL, train
    except ImportError as exc:  # pragma: no cover - depends on what's installed
        print(f"Training needs the train extra ({exc}). See README.md.", file=sys.stderr)
        return 2
    run_dir = args.run_dir or Path("runs") / f"{args.profile}-{time.strftime('%Y%m%d-%H%M%S')}"
    record = train(
        profile_name=args.profile,
        data_dir=args.data_dir,
        run_dir=run_dir,
        base_model=args.base_model or DEFAULT_BASE_MODEL,
        epochs=args.epochs,
        learning_rate=args.lr,
        lora_rank=args.rank,
        limit=args.limit,
    )
    print(json.dumps(record, indent=2))
    print(f"\nAdapter saved to {run_dir / 'adapter'}. Next: llmft export {run_dir}")
    return 0


def cmd_export(args: argparse.Namespace) -> int:
    from llmft.export import gguf_commands, merge, render

    merged = merge(args.run_dir)
    print(f"Merged model saved to {merged}")
    commands = gguf_commands(args.run_dir)
    uid, gid = os.getuid(), os.getgid()
    if not args.run:
        print("\nMake the GGUF files with:\n")
        for command in commands:
            print(render(command, uid, gid) + "\n")
        return 0
    for command in commands:
        rendered = [part.format(uid=uid, gid=gid) for part in command]
        print("$ " + render(command, uid, gid))
        subprocess.run(rendered, check=True)
    print(f"\nGGUF files are in {args.run_dir}")
    return 0


def cmd_report(args: argparse.Namespace) -> int:
    print(report(args.results_dir))
    return 0


if __name__ == "__main__":
    sys.exit(main())

# Roadmap

Milestones for weeks 17 to 22 of the study plan this project came from. Weeks 13 to 16 (neural
networks, transformers and fine-tuning from scratch) come first, and make this make sense.

## M0: Data and the Claude baseline (week 17)

- [ ] `uv sync`, `uv run pytest`, `uv run llmft data`.
- [ ] Read 30 messages from `data/val.jsonl`. Which intents look easy to confuse?
- [ ] `uv run llmft baseline --limit 200`, then read `results/*/summary.json`, especially
      `top_confusions`. Do Claude's mistakes match your guesses?
- [ ] Run it on the full test set for the results table:
      `uv run llmft baseline --split test --limit 0`.

**Done when** Claude's row in the results table is filled in.

## M1: Serve the untuned model on the homelab (week 17)

- [ ] Follow [deploy/homelab/README.md](deploy/homelab/README.md) on the laptop node, with `Qwen3-0.6B-Q8_0.gguf`
      from ggml-org.
- [ ] `uv run llmft bench --style zero-shot --model qwen3-0.6b-zero-shot-q8_0 ...` on 200
      validation messages, then on the test set.
- [ ] Try 2 and 4 threads. Write down p50 and p95 for each, and what else the box was doing.

**Done when** the floor's row is filled in and the server runs from your homelab's own
Compose setup, behind its profile.

## M2: The first fine-tune (week 18)

- [ ] Train on Kaggle with `--profile kaggle-t4`. Note how long it took.
- [ ] Compare the run's `val_accuracy` with the zero-shot model's.
- [ ] Optional: start a `homelab-cpu` run overnight and compare the time with Kaggle's. Replace
      the estimates in docs/hardware.md with what you measured.

**Done when** the fine-tuned model beats the untuned one on validation.

## M3: GGUF, quantized, served at home (week 19)

- [ ] `llmft export`, then make Q8_0 and Q4_K_M files with the llama.cpp Docker image.
- [ ] Serve each one and bench it on validation. How much accuracy does Q4_K_M give up for
      its speed?
- [ ] Pick one and run it on the test set.

**Done when** the fine-tuned model serves benchmark traffic from the homelab.

## M4: Experiments and error analysis (week 20)

- [ ] At least 3 runs that each change one thing: LoRA rank (8, 16, 32), epochs (1, 2, 3), or
      how much training data (10%, 30%, 100%, with `--limit`). A learning curve is the most
      telling of these.
- [ ] Find the 5 intents with the lowest F1 and read their misclassified messages. Are the
      labels ambiguous, or is the model wrong?
- [ ] Fill in the results table and write down what you'd try next.

**Done when** the README has the results table and a paragraph on the top errors.

## M5: A router for event-driven-agent (week 21)

Use the small model as the front door of a support inbox, and send only the hard cases to
Claude.

- [ ] Get a confidence for each answer: ask llama-server for token probabilities (`n_probs`)
      and work out the chosen intent's probability.
- [ ] Plot accuracy against coverage: if you only keep answers above a threshold, how many
      messages does the small model handle, and how accurately?
- [ ] Map a few intents to event-driven-agent's events: `transaction_charged_twice` to
      `refund.requested`, `terminate_account` to `subscription.cancel_requested`,
      `card_payment_not_recognised` to `dispute.opened`, `declined_card_payment` to
      `payment.failed`. Anything unmapped or below the threshold goes to Claude.
- [ ] Re-run event-driven-agent's evals with the router in front.

**Done when** the evals still pass with at least half the messages routed by the small model.

## v1.0 (week 22)

- [ ] Write it up: a small model against Claude on a homelab, with accuracy, latency and cost.
- [ ] Tag v1.0 and add the numbers to your resume.

## Later

- [ ] [nanochat](https://github.com/karpathy/nanochat): train a small chat model end to end on
      rented GPUs.
- [ ] With an RTX A1000: train at home in bf16, try Unsloth, and serve from the GPU.

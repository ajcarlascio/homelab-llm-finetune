# homelab-llm-finetune

[![CI](https://github.com/ajcarlascio/homelab-llm-finetune/actions/workflows/ci.yml/badge.svg)](https://github.com/ajcarlascio/homelab-llm-finetune/actions/workflows/ci.yml)

Fine-tune a 0.6B-parameter open model to sort bank customers' messages into 77 intents, serve
it from a homelab CPU with llama.cpp, and measure it against Claude on accuracy, latency and
cost.

Big models are great generalists. For one narrow, high-volume task, a small model trained for
it might be cheaper, faster and private. This project measures whether that's true here:

- **The floor:** Qwen3-0.6B before any training, told the 77 intents in its prompt.
- **The baseline:** Claude Haiku 5.5, zero-shot, through the API.
- **The challenger:** the same Qwen3-0.6B after LoRA fine-tuning, quantized and served on the
  homelab.

## Results

To be filled in at milestone M4, from `llmft report`. Every row uses the full test set (3,080
messages) and the same settings: one request at a time, after a warm-up.

| Model | Where | Accuracy | Macro-F1 | p50 latency | p95 latency | Cost per 1k messages |
|---|---|---|---|---|---|---|
| Qwen3-0.6B, zero-shot, Q8_0 | Homelab CPU | | | | | electricity |
| Claude Haiku 5.5, zero-shot | API | | | | | |
| Qwen3-0.6B + LoRA, Q8_0 | Homelab CPU | | | | | electricity |
| Qwen3-0.6B + LoRA, Q4_K_M | Homelab CPU | | | | | electricity |

## How it works

```mermaid
flowchart LR
    D["Banking77<br/>13,083 labeled messages"] --> S["llmft data<br/>train, val, test"]
    S --> T["llmft train<br/>LoRA on a Kaggle T4<br/>or the homelab CPU"]
    T --> E["llmft export<br/>merge, GGUF, quantize"]
    E --> H["llama-server<br/>on the homelab CPU"]
    S --> C["llmft baseline<br/>Claude Haiku 5.5"]
    H --> B["llmft bench"]
    C --> R["llmft report"]
    B --> R
```

## Quick start

You need [uv](https://docs.astral.sh/uv/).

```sh
uv sync
uv run pytest
uv run llmft data                         # download Banking77 and split it
export ANTHROPIC_API_KEY=...              # from https://platform.claude.com
uv run llmft baseline --limit 200         # Claude on 200 validation messages
uv run llmft report
```

Each run saves its predictions and a summary under `results/`, and prints what it cost.
Haiku 5.5 costs $0.10 per million input tokens, so even the whole test set costs well under
a dollar.

## Train

Training needs a GPU to be quick, and the homelab's GPU is busy transcoding video, so the
recommended path is Kaggle's free T4. [docs/kaggle.md](docs/kaggle.md) walks through it:

```sh
pip install -e ".[train]"
llmft data
llmft train --profile kaggle-t4 --run-dir runs/t4-r16
llmft export runs/t4-r16
```

There are profiles for training at home too: `homelab-cpu` (overnight), `homelab-pascal`
(a Quadro P1000, with old PyTorch) and `a1000` (an RTX A1000, if you upgrade). See
[docs/hardware.md](docs/hardware.md) for what each needs and costs in time.

## Serve and measure

[deploy/homelab](deploy/homelab) has a hardened Compose file for llama.cpp's server: CPU only,
behind an API key, on the LAN address only, and off unless you turn on its profile. Then, from
any machine on the LAN:

```sh
uv run llmft bench --url http://192.0.2.10:8091 --api-key-file ~/llm_api_key \
  --model qwen3-0.6b-lora-q8_0 --split test --limit 0
uv run llmft report
```

## Making the comparison fair

- **Same messages for everyone.** Runs sample with a fixed seed, so each model sees the same
  messages. Settings are chosen on the validation set; the test set is only for the table.
- **Every answer is a valid intent.** Claude answers through structured outputs with the 77
  intents as an enum. The local models decode under a grammar that only allows the 77
  intents. So accuracy measures which intent a model picks, not whether it followed the format.
- **Latency is wall time at the client,** one request at a time, after a warm-up call. Claude's
  includes the trip over the internet; the homelab's includes the LAN.
- **Cost** for Claude comes from token counts and list prices. The homelab's marginal cost is
  electricity, which isn't counted.
- **Human labels only.** The model trains on Banking77's human annotations, never on Claude's
  answers. Anthropic's terms restrict using Claude's outputs to train competing models, and
  the comparison would mean less anyway.

## Layout

```
src/llmft/
  data.py          download, verify and split Banking77
  prompts.py       prompts, completions, the label grammar, output parsing
  classifiers.py   Claude via the API; a GGUF model via llama-server
  evaluate.py      run a classifier, save results, compare runs
  metrics.py       accuracy, macro-F1, latency percentiles, cost
  profiles.py      training settings per machine
  train.py         LoRA fine-tuning with TRL and PEFT
  export.py        merge the adapter, then GGUF and quantization commands
deploy/homelab/    Compose file and guide for serving
docs/              Kaggle and hardware guides
```

## Roadmap

[ROADMAP.md](ROADMAP.md): baseline, homelab serving, the first fine-tune, quantization,
experiments, and using the model as a router for
[event-driven-agent](https://github.com/ajcarlascio/event-driven-agent).

## Credits and licenses

- Code: MIT.
- Banking77: CC BY 4.0. Iñigo Casanueva, Tadas Temčinas, Daniela Gerz, Matthew Henderson and
  Ivan Vulić, [Efficient Intent Detection with Dual Sentence Encoders](https://arxiv.org/abs/2003.04807),
  NLP for ConvAI workshop at ACL 2020.
- [Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B): Apache 2.0.
- [llama.cpp](https://github.com/ggml-org/llama.cpp): MIT.

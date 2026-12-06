# What runs where

This project was built for a typical two-box homelab. The NAS is a small office PC running a
Docker stack (6 CPU cores, 32 GB of RAM), with an old Quadro P1000 that transcodes video for
Jellyfin. The second node is an old gaming laptop with a GTX 1050 that runs monitoring, DNS and
backups. Neither is great for training, and either can serve a small model, so the work is
split up.

| Job | Where | Why |
|---|---|---|
| Data, the Claude baseline, benchmarks | Any machine | Light, and needs no GPU |
| Training (recommended) | Kaggle's free T4 | 16 GB of VRAM and fp16; an epoch takes minutes |
| Training (at home, no GPU) | The NAS CPU, overnight | No driver trouble, just slow |
| Training (at home, on a Pascal GPU) | A P1000, when it's free | Possible, in fp32, with old PyTorch |
| Serving | The laptop node's CPU, in llama.cpp | Keeps AI work off the NAS; a 0.6B model needs under 2 GB of RAM |

The training times below are rough estimates from counting operations, not measurements:
about 0.45M tokens per epoch at roughly 2.4 GFLOP per token. Milestone M2 is to measure them.

## Kaggle (recommended)

See [kaggle.md](kaggle.md). Kaggle's free tier gives about 30 GPU-hours a week, and a 12-hour
limit per session. Use the `kaggle-t4` profile. Expect a few minutes per epoch.

## The homelab CPU

```sh
uv sync --extra train
uv run llmft train --profile homelab-cpu
```

PyPI's torch wheels for Linux bring the CUDA libraries along (several GB). On a CPU-only box,
install the CPU build first so the rest doesn't pull CUDA in:

```sh
uv venv
uv pip install torch --index-url https://download.pytorch.org/whl/cpu
uv pip install -e ".[train]"
```

Expect a few hours per epoch on 6 cores. It competes with everything else on the box, so run
it at night and lower its priority with `nice -n 19`.

## A Pascal GPU (Quadro P1000, GTX 1050)

It works, with three catches:

1. **Old PyTorch.** Pascal (compute capability 6.1) is only in PyTorch's CUDA 12.6 builds,
   and the last release with those is 2.14:
   ```sh
   uv venv
   uv pip install "torch==2.14.*" --index-url https://download.pytorch.org/whl/cu126
   uv pip install -e ".[train]"
   python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name())"
   ```
   CUDA 12 builds run on any 525-or-newer driver, so a 550 driver should be fine. NVIDIA's
   590 driver series drops Pascal, so don't upgrade the driver on that box.
2. **fp32 only.** Pascal's fp16 is too slow to help and it has no bf16, so the
   `homelab-pascal` profile trains in fp32 with small batches and activation checkpointing.
   Expect something like half an hour to an hour per epoch on a P1000.
3. **Memory.** It needs about 3.5 GB of the P1000's 4 GB. Don't train while Jellyfin is
   transcoding. A 2 GB or 3 GB laptop GPU won't fit a 0.6B model in fp32.

Unsloth and vLLM need compute capability 7.0 or newer, so neither works on Pascal. Plain
Transformers, PEFT and TRL do.

## The upgrade worth knowing about: an RTX A1000

An NVIDIA RTX A1000 (Ampere, 8 GB) fits the same slot as a P1000: low-profile, single-slot,
50 W, no power connector. It was about CA$925 at Newegg.ca in December 2026. With it:

- training at home in bf16 with the `a1000` profile, and Unsloth and vLLM work;
- llama.cpp can serve from the GPU (`server-cuda` image, `--n-gpu-layers 99`);
- the box can move to a current NVIDIA driver instead of staying on a Pascal-era one;
- it has NVENC too, so it can take over the P1000's transcoding.

None of this project needs it. It just moves training from Kaggle to home.

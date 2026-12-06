# Training on Kaggle

Kaggle notebooks come with free NVIDIA T4 GPUs: about 30 GPU-hours a week, 12 hours per
session at most. That's plenty: one training run takes minutes.

## Set up

1. Sign up at https://www.kaggle.com and verify your phone number. GPUs and internet access
   need it.
2. Create a notebook. Under **Settings**, set **Accelerator** to **GPU T4 x2** and turn
   **Internet** on. This project uses one of the two GPUs.

## Train

Run each block in its own cell:

```sh
!git clone https://github.com/ajcarlascio/homelab-llm-finetune
%cd homelab-llm-finetune
!pip install -q -e ".[train]"
!nvidia-smi --query-gpu=name,memory.total --format=csv
```

`pip` keeps Kaggle's preinstalled PyTorch, which matches Kaggle's GPU driver. It upgrades
Transformers, PEFT and TRL if they're older than this project needs.

```sh
!llmft data
!llmft train --profile kaggle-t4 --run-dir /kaggle/working/runs/t4-r16
```

The last lines show the run's record, including `val_accuracy` on 300 validation messages.
That's a quick check. The real score comes from `llmft bench` against the GGUF file you serve.

## Bring it home

Merge the adapter into the base model while you're on Kaggle, where PyTorch is already set up:

```sh
!llmft export /kaggle/working/runs/t4-r16
!cd /kaggle/working/runs/t4-r16 && zip -qr merged.zip merged run.json
```

Download `merged.zip` from the notebook's **Output** panel (about 1.2 GB). At home, unzip it
into `runs/t4-r16/` and make the GGUF files with llama.cpp's Docker image. `llmft export`
printed the exact commands, which look like this:

```sh
docker run --rm --user "$(id -u):$(id -g)" -v "$PWD/runs/t4-r16:/work" \
  ghcr.io/ggml-org/llama.cpp:full-b12949 \
  --convert /work/merged --outtype bf16 --outfile /work/model-bf16.gguf
docker run --rm --user "$(id -u):$(id -g)" -v "$PWD/runs/t4-r16:/work" \
  ghcr.io/ggml-org/llama.cpp:full-b12949 \
  --quantize /work/model-bf16.gguf /work/model-q8_0.gguf Q8_0
```

Then serve `model-q8_0.gguf` as described in
[deploy/homelab/README.md](../deploy/homelab/README.md).

## Experiments

Change one thing per run and give each run its own `--run-dir`:

```sh
!llmft train --profile kaggle-t4 --rank 8 --run-dir /kaggle/working/runs/t4-r8
!llmft train --profile kaggle-t4 --epochs 3 --run-dir /kaggle/working/runs/t4-r16-e3
```

Compare `val_accuracy` in each run's `run.json` to pick settings. Score only the winner on the
test set.

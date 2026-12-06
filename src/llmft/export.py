"""From a LoRA adapter to GGUF files that llama.cpp can serve.

1. Merge the adapter into the base model's weights (needs the `train` extra).
2. Convert the merged model to GGUF, then quantize it, using llama.cpp's own tools from its
   `full` Docker image, so you don't have to build llama.cpp.
"""

from __future__ import annotations

import shlex
from pathlib import Path

LLAMA_CPP_FULL_IMAGE = "ghcr.io/ggml-org/llama.cpp:full-b12949"
QUANTIZATIONS = ("Q8_0", "Q4_K_M")


def merge(run_dir: Path) -> Path:
    """Fold the LoRA weights into the base model and save a standalone model to run_dir/merged."""
    import torch
    from peft import AutoPeftModelForCausalLM
    from transformers import AutoTokenizer

    adapter_dir = run_dir / "adapter"
    merged_dir = run_dir / "merged"
    model = AutoPeftModelForCausalLM.from_pretrained(str(adapter_dir), dtype=torch.float32)
    # Merge in fp32, then save in bf16 (Qwen3's native precision): half the size to download.
    model = model.merge_and_unload().to(torch.bfloat16)
    model.save_pretrained(str(merged_dir))
    AutoTokenizer.from_pretrained(str(adapter_dir)).save_pretrained(str(merged_dir))
    return merged_dir


def gguf_commands(run_dir: Path, image: str = LLAMA_CPP_FULL_IMAGE) -> list[list[str]]:
    """Docker commands that convert run_dir/merged to a bf16 GGUF file, then quantize it.

    Q8_0 is nearly lossless; Q4_K_M is smaller and faster on a CPU. Measure both.
    """
    docker = [
        "docker", "run", "--rm",
        "--user", "{uid}:{gid}",  # filled in by the caller, so the files aren't owned by root
        "-v", f"{run_dir.resolve()}:/work",
        image,
    ]  # fmt: skip
    commands = [
        [*docker, "--convert", "/work/merged", "--outtype", "bf16", "--outfile",
         "/work/model-bf16.gguf"],
    ]  # fmt: skip
    for quant in QUANTIZATIONS:
        out = f"/work/model-{quant.lower()}.gguf"
        commands.append([*docker, "--quantize", "/work/model-bf16.gguf", out, quant])
    return commands


def render(command: list[str], uid: int, gid: int) -> str:
    return shlex.join(part.format(uid=uid, gid=gid) for part in command)

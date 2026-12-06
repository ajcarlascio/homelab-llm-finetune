"""Training settings for each machine this project knows about. See docs/hardware.md."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Profile:
    description: str
    dtype: str  # what the base model's weights are loaded as
    fp16: bool = False  # fp16 mixed precision (Turing GPUs like the T4)
    bf16: bool = False  # bf16 mixed precision (Ampere and newer, like the RTX A1000)
    batch_size: int = 16
    grad_accum: int = 1
    activation_checkpointing: bool = False
    epochs: float = 2
    max_length: int = 128
    use_cpu: bool = False
    max_steps: int = -1  # -1 means "use epochs"
    val_samples: int = 300  # validation messages to score at the end of training


PROFILES = {
    "kaggle-t4": Profile(
        description="Kaggle's free NVIDIA T4 (16 GB). The recommended place to train.",
        dtype="float32",
        fp16=True,
    ),
    "a1000": Profile(
        description="An RTX A1000 (8 GB, Ampere), the optional homelab GPU upgrade.",
        dtype="bfloat16",
        bf16=True,
    ),
    "homelab-pascal": Profile(
        description=(
            "A Pascal GPU like the Quadro P1000 (4 GB). No useful fp16 or bf16, so it trains "
            "in fp32, small batches and slowly. Needs torch 2.14 or older with CUDA 12.6."
        ),
        dtype="float32",
        batch_size=4,
        grad_accum=4,
        activation_checkpointing=True,
        epochs=1,
        val_samples=200,
    ),
    "homelab-cpu": Profile(
        description=(
            "The homelab's CPU, overnight. No GPU or driver trouble, just patience: expect hours "
            "per epoch (a rough estimate; measure it)."
        ),
        dtype="float32",
        batch_size=8,
        grad_accum=2,
        epochs=1,
        use_cpu=True,
        val_samples=100,
    ),
    "cpu-smoke": Profile(
        description="A few steps on the CPU, to check the pipeline works. Not a real run.",
        dtype="float32",
        batch_size=2,
        epochs=1,
        max_length=64,
        use_cpu=True,
        max_steps=3,
        val_samples=4,
    ),
}

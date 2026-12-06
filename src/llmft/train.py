"""LoRA fine-tuning with TRL. Needs the `train` extra: pip install -e ".[train]"

The model learns to write " <intent>" after the fine-tuned prompt. Loss is computed on that
completion only, not on the prompt, and TRL appends the EOS token so the model learns to stop.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

from llmft import prompts
from llmft.data import Example, load, load_labels, sample
from llmft.profiles import PROFILES

DEFAULT_BASE_MODEL = "Qwen/Qwen3-0.6B"  # Apache 2.0


def train(
    *,
    profile_name: str,
    data_dir: Path,
    run_dir: Path,
    base_model: str = DEFAULT_BASE_MODEL,
    epochs: float | None = None,
    learning_rate: float = 2e-4,
    lora_rank: int = 16,
    limit: int | None = None,
) -> dict[str, Any]:
    """Fine-tune a LoRA adapter and save it to run_dir/adapter. Returns the run's record."""
    import torch
    from datasets import Dataset
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trl import SFTConfig, SFTTrainer

    profile = PROFILES[profile_name]
    train_examples = sample(load(data_dir, "train"), limit)
    val_examples = sample(load(data_dir, "val"), profile.val_samples)
    labels = load_labels(data_dir)

    def to_rows(examples: list[Example]) -> Dataset:
        return Dataset.from_list(
            [
                {"prompt": prompts.prompt(e.text), "completion": prompts.completion(e.label)}
                for e in examples
            ]
        )

    tokenizer = AutoTokenizer.from_pretrained(base_model)
    model = AutoModelForCausalLM.from_pretrained(base_model, dtype=getattr(torch, profile.dtype))
    lora = LoraConfig(
        r=lora_rank,
        lora_alpha=2 * lora_rank,
        lora_dropout=0.05,
        target_modules="all-linear",
        task_type="CAUSAL_LM",
    )
    args = SFTConfig(
        output_dir=str(run_dir / "checkpoints"),
        num_train_epochs=epochs or profile.epochs,
        max_steps=profile.max_steps,
        per_device_train_batch_size=profile.batch_size,
        gradient_accumulation_steps=profile.grad_accum,
        activation_checkpointing=profile.activation_checkpointing,
        activation_checkpointing_kwargs={"use_reentrant": False},
        learning_rate=learning_rate,
        lr_scheduler_type="cosine",
        warmup_steps=0.03,  # a float under 1 is a fraction of all steps
        fp16=profile.fp16,
        bf16=profile.bf16,  # say so explicitly: TRL turns bf16 on when fp16 is off
        use_cpu=profile.use_cpu,
        max_length=profile.max_length,
        completion_only_loss=True,
        logging_steps=20,
        save_strategy="no",
        report_to="none",
        seed=0,
    )
    trainer = SFTTrainer(
        model=model,
        args=args,
        train_dataset=to_rows(train_examples),
        processing_class=tokenizer,
        peft_config=lora,
    )

    started = time.time()
    trainer.train()
    minutes = (time.time() - started) / 60

    adapter_dir = run_dir / "adapter"
    trainer.save_model(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))
    val_accuracy = quick_accuracy(trainer.model, tokenizer, val_examples, labels)

    record = {
        "base_model": base_model,
        "profile": profile_name,
        "settings": asdict(profile),
        "epochs": epochs or profile.epochs,
        "learning_rate": learning_rate,
        "lora_rank": lora_rank,
        "train_examples": len(train_examples),
        "train_minutes": round(minutes, 1),
        "val_examples_scored": len(val_examples),
        "val_accuracy": round(val_accuracy, 4),
        "final_train_loss": _last_loss(trainer.state.log_history),
        "versions": _versions(),
    }
    (run_dir / "run.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    return record


def quick_accuracy(model: Any, tokenizer: Any, examples: list[Example], labels: list[str]) -> float:
    """Greedy-decode a handful of validation messages with plain transformers.

    A quick check that training worked. The real evaluation runs against the GGUF model in
    llama.cpp (`llmft bench`), which is what you'll serve.
    """
    import torch

    if not examples:
        return 0.0
    model.eval()
    correct = 0
    with torch.no_grad():
        for example in examples:
            inputs = tokenizer(prompts.prompt(example.text), return_tensors="pt").to(model.device)
            output = model.generate(
                **inputs,
                max_new_tokens=16,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
            )
            new_tokens = output[0, inputs["input_ids"].shape[1] :]
            text = tokenizer.decode(new_tokens, skip_special_tokens=True)
            correct += prompts.parse(text, labels) == example.label
    return correct / len(examples)


def _last_loss(history: list[dict[str, Any]]) -> float | None:
    """The last logged training loss, or the run's average if no step was logged."""
    for key in ("loss", "train_loss"):
        losses = [entry[key] for entry in history if key in entry]
        if losses:
            return round(losses[-1], 4)
    return None


def _versions() -> dict[str, str]:
    import importlib.metadata as metadata

    names = ("torch", "transformers", "peft", "trl", "datasets", "accelerate")
    return {name: metadata.version(name) for name in names}

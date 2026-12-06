"""Train and merge a tiny random model on the CPU, to check the pipeline end to end.

Skipped unless the train extra is installed. It builds a made-up model a few kilobytes big, so
it needs no downloads, and checks the plumbing (data, TRL, PEFT, saving, merging), not quality.
"""

from __future__ import annotations

import json
from dataclasses import replace

import pytest

pytest.importorskip("torch")
pytest.importorskip("trl")

from llmft import prompts
from llmft.export import merge
from llmft.profiles import PROFILES
from llmft.train import train

from .conftest import LABELS


def _tiny_model(path) -> None:
    from tokenizers import Tokenizer, models, pre_tokenizers, trainers
    from transformers import PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM

    corpus = [prompts.prompt(f"message {i}") + prompts.completion(label) for i in range(5)
              for label in LABELS]  # fmt: skip
    special = ["<|endoftext|>", "<unk>"]
    tokenizer = Tokenizer(models.WordLevel(unk_token="<unk>"))
    tokenizer.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tokenizer.train_from_iterator(corpus, trainers.WordLevelTrainer(special_tokens=special))
    fast = PreTrainedTokenizerFast(
        tokenizer_object=tokenizer,
        eos_token="<|endoftext|>",
        pad_token="<|endoftext|>",
        unk_token="<unk>",
    )
    fast.save_pretrained(path)

    config = Qwen3Config(
        vocab_size=fast.vocab_size,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=16,
        max_position_embeddings=256,
        eos_token_id=fast.eos_token_id,
        pad_token_id=fast.pad_token_id,
    )
    Qwen3ForCausalLM(config).save_pretrained(path)


@pytest.mark.parametrize("checkpointing", [False, True], ids=["plain", "activation-checkpointing"])
def test_train_and_merge_on_cpu(tmp_path, data_dir, monkeypatch, checkpointing):
    # The Pascal profile saves memory with activation checkpointing, so exercise that too.
    smoke = replace(PROFILES["cpu-smoke"], activation_checkpointing=checkpointing)
    monkeypatch.setitem(PROFILES, "cpu-smoke", smoke)
    base = tmp_path / "tiny-base"
    _tiny_model(base)
    run_dir = tmp_path / "run"

    record = train(
        profile_name="cpu-smoke", data_dir=data_dir, run_dir=run_dir, base_model=str(base)
    )

    assert (run_dir / "adapter" / "adapter_config.json").exists()
    assert record["val_examples_scored"] == 3  # the fake data has only 3 validation messages
    assert 0.0 <= record["val_accuracy"] <= 1.0
    assert json.loads((run_dir / "run.json").read_text())["profile"] == "cpu-smoke"

    merged = merge(run_dir)
    assert (merged / "config.json").exists()
    assert any(merged.glob("*.safetensors"))

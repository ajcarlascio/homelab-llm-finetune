"""Prompts, completions and output parsing, shared by training and inference.

The fine-tuned model only works if it sees at inference time exactly the prompt format it was
trained on, so both sides import from here.
"""

from __future__ import annotations

from typing import Literal

from llmft.data import clean

Style = Literal["finetuned", "zero-shot"]

FINETUNED_TEMPLATE = "Classify this bank customer's message.\nMessage: {text}\nIntent:"

# For a model that hasn't been fine-tuned: it needs the list of intents. The list comes before
# the message so that llama.cpp can reuse the cached prefix across requests.
ZERO_SHOT_TEMPLATE = (
    "Classify this bank customer's message as exactly one of these intents:\n"
    "{labels}\n\nMessage: {text}\nIntent:"
)


def prompt(text: str, style: Style = "finetuned", labels: list[str] | None = None) -> str:
    if style == "finetuned":
        return FINETUNED_TEMPLATE.format(text=clean(text))
    if not labels:
        raise ValueError("The zero-shot prompt needs the list of labels.")
    return ZERO_SHOT_TEMPLATE.format(labels="\n".join(labels), text=clean(text))


def completion(label: str) -> str:
    """What the model learns to write after the prompt. The trainer appends the EOS token."""
    return f" {label}"


def grammar(labels: list[str]) -> str:
    """A GBNF grammar that only allows one of the labels, for llama.cpp's constrained decoding.

    With it, a small model can't answer with something that isn't an intent, so accuracy
    measures which intent it picks, not whether it follows the format.
    """
    for label in labels:
        if '"' in label or "\\" in label:
            raise ValueError(f"Label {label!r} can't go in a GBNF string literal.")
    choices = " | ".join(f'"{label}"' for label in labels)
    return f'root ::= " "? ({choices})'


def parse(output: str, labels: list[str]) -> str | None:
    """The label the model wrote, or None if it isn't one of them."""
    words = output.strip().split()
    if not words:
        return None
    candidate = words[0]
    return candidate if candidate in set(labels) else None

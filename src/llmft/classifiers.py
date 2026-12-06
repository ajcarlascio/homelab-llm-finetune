"""Classifiers: Claude through the API, or a local GGUF model behind a llama.cpp server."""

from __future__ import annotations

import html
import json
import time
from dataclasses import dataclass
from typing import Any, Protocol

import httpx

from llmft import prompts
from llmft.prompts import Style

# USD per million tokens (input, output). Check https://platform.claude.com/docs/en/about-claude/pricing
# before trusting these. A classification prompt is far below Haiku's 100k-token price tier.
CLAUDE_PRICES = {
    "claude-haiku-5-5": (0.10, 0.50),
    "claude-sonnet-5-5": (2.00, 10.00),
    "claude-opus-5-5": (4.00, 20.00),
}


@dataclass
class Output:
    predicted: str | None
    raw: str
    latency_ms: float
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0


class Classifier(Protocol):
    name: str

    async def classify(self, text: str) -> Output: ...

    async def aclose(self) -> None: ...


class ClaudeClassifier:
    """Zero-shot Claude, constrained by structured outputs to answer with one of the labels."""

    def __init__(
        self,
        labels: list[str],
        *,
        model: str = "claude-haiku-5-5",
        effort: str | None = "low",
        client: Any = None,
    ) -> None:
        if client is None:
            from anthropic import AsyncAnthropic

            client = AsyncAnthropic(max_retries=4)
        self.client = client
        self.labels = labels
        self.model = model
        self.effort = effort
        self.name = model
        self.system = (
            "You label messages that customers send to their bank. Pick the one intent from "
            "the list that best matches what the customer wants.\n\nIntents:\n" + "\n".join(labels)
        )
        self.schema = {
            "type": "object",
            "properties": {"intent": {"type": "string", "enum": labels}},
            "required": ["intent"],
            "additionalProperties": False,
        }

    async def classify(self, text: str) -> Output:
        output_config: dict[str, Any] = {"format": {"type": "json_schema", "schema": self.schema}}
        if self.effort:
            output_config["effort"] = self.effort
        started = time.perf_counter()
        response = await self.client.messages.create(
            model=self.model,
            max_tokens=64,
            system=self.system,
            messages=[
                {"role": "user", "content": f"<message>{html.escape(text, quote=False)}</message>"}
            ],
            output_config=output_config,
            thinking={"type": "disabled"},
        )
        latency_ms = (time.perf_counter() - started) * 1000
        raw = "".join(block.text for block in response.content if block.type == "text")
        try:
            predicted = json.loads(raw).get("intent")
        except (json.JSONDecodeError, AttributeError):
            predicted = None  # a refusal, or output cut off at max_tokens
        if predicted not in self.labels:
            predicted = None
        tokens_in, tokens_out = response.usage.input_tokens, response.usage.output_tokens
        return Output(
            predicted=predicted,
            raw=raw,
            latency_ms=latency_ms,
            input_tokens=tokens_in,
            output_tokens=tokens_out,
            cost_usd=_claude_cost(self.model, tokens_in, tokens_out),
        )

    async def aclose(self) -> None:
        await self.client.close()


class LlamaCppClassifier:
    """A GGUF model served by llama.cpp's llama-server, decoding under a label-only grammar."""

    def __init__(
        self,
        base_url: str,
        labels: list[str],
        *,
        style: Style = "finetuned",
        api_key: str | None = None,
        name: str | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self.http = httpx.AsyncClient(
            base_url=base_url, headers=headers, timeout=120, transport=transport
        )
        self.labels = labels
        self.style: Style = style
        self.grammar = prompts.grammar(labels)
        self.name = name or f"llama.cpp ({style})"

    async def classify(self, text: str) -> Output:
        payload = {
            "prompt": prompts.prompt(text, self.style, self.labels),
            "n_predict": 24,
            "temperature": 0,  # greedy: the same message always gets the same answer
            "top_k": 1,
            "grammar": self.grammar,
            "cache_prompt": True,
        }
        started = time.perf_counter()
        response = await self.http.post("/completion", json=payload)
        latency_ms = (time.perf_counter() - started) * 1000
        response.raise_for_status()
        data = response.json()
        raw = data.get("content", "")
        return Output(
            predicted=prompts.parse(raw, self.labels),
            raw=raw,
            latency_ms=latency_ms,
            input_tokens=int(data.get("tokens_evaluated") or 0),
            output_tokens=int(data.get("tokens_predicted") or 0),
        )

    async def aclose(self) -> None:
        await self.http.aclose()


def _claude_cost(model: str, tokens_in: int, tokens_out: int) -> float:
    for name, (input_price, output_price) in CLAUDE_PRICES.items():
        if name in model:
            return (tokens_in * input_price + tokens_out * output_price) / 1_000_000
    return 0.0

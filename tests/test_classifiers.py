import json
from types import SimpleNamespace

import httpx
import pytest
from anthropic.types import Message

from llmft.classifiers import ClaudeClassifier, LlamaCppClassifier

from .conftest import LABELS

pytestmark = pytest.mark.anyio


@pytest.fixture
def anyio_backend():
    return "asyncio"


def _message(text: str, stop_reason: str = "end_turn") -> Message:
    return Message.model_validate(
        {
            "id": "msg_1",
            "type": "message",
            "role": "assistant",
            "model": "claude-haiku-5-5",
            "content": [{"type": "text", "text": text}],
            "stop_reason": stop_reason,
            "stop_sequence": None,
            "usage": {"input_tokens": 700, "output_tokens": 9},
        }
    )


class FakeMessages:
    def __init__(self, reply: str) -> None:
        self.reply = reply
        self.calls: list[dict] = []

    async def create(self, **kwargs):
        self.calls.append(kwargs)
        return _message(self.reply)


def _fake_client(reply: str) -> SimpleNamespace:
    async def close() -> None:
        return None

    return SimpleNamespace(messages=FakeMessages(reply), close=close)


async def test_claude_request_constrains_the_answer():
    client = _fake_client('{"intent": "card_arrival"}')
    classifier = ClaudeClassifier(LABELS, client=client)
    output = await classifier.classify("Where's my <card>?")
    assert output.predicted == "card_arrival"
    assert output.cost_usd == pytest.approx((700 * 0.10 + 9 * 0.50) / 1e6)
    call = client.messages.calls[0]
    assert call["model"] == "claude-haiku-5-5"
    assert call["thinking"] == {"type": "disabled"}
    assert call["output_config"]["effort"] == "low"
    schema = call["output_config"]["format"]["schema"]
    assert schema["properties"]["intent"]["enum"] == LABELS
    assert call["messages"][0]["content"] == "<message>Where's my &lt;card&gt;?</message>"


@pytest.mark.parametrize("reply", ["I can't help with that.", '{"intent": "not_a_label"}'])
async def test_claude_bad_answers_count_as_invalid(reply):
    classifier = ClaudeClassifier(LABELS, client=_fake_client(reply), effort=None)
    assert (await classifier.classify("hi")).predicted is None
    assert "effort" not in classifier.client.messages.calls[0]["output_config"]


async def test_llamacpp_request_and_parsing():
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        body = {"content": " lost_or_stolen_card", "tokens_evaluated": 31, "tokens_predicted": 6}
        return httpx.Response(200, json=body)

    classifier = LlamaCppClassifier(
        "http://llm.test:8091",
        LABELS,
        api_key="secret",
        transport=httpx.MockTransport(handler),
    )
    output = await classifier.classify("Someone took my card")
    await classifier.aclose()

    assert output.predicted == "lost_or_stolen_card"
    assert (output.input_tokens, output.output_tokens) == (31, 6)
    request = seen[0]
    assert request.url.path == "/completion"
    assert request.headers["authorization"] == "Bearer secret"
    payload = json.loads(request.content)
    assert payload["temperature"] == 0
    assert payload["prompt"].endswith("Message: Someone took my card\nIntent:")
    assert '"card_arrival"' in payload["grammar"]


async def test_llamacpp_http_errors_raise():
    transport = httpx.MockTransport(lambda request: httpx.Response(401, json={"error": "no"}))
    classifier = LlamaCppClassifier("http://llm.test", LABELS, transport=transport)
    with pytest.raises(httpx.HTTPStatusError):
        await classifier.classify("hi")
    await classifier.aclose()

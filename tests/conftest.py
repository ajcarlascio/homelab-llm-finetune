from __future__ import annotations

import hashlib
import json
from pathlib import Path

import httpx
import pytest

from llmft import data

LABELS = ["card_arrival", "lost_or_stolen_card", "Refund_not_showing_up"]

TRAIN_CSV = "text,category\n" + "\n".join(
    [f'"Where is my card, day {i}?",card_arrival' for i in range(10)]
    + [f'"I lost my card\non trip {i}",lost_or_stolen_card' for i in range(10)]
    + [f"Refund {i} still not here,Refund_not_showing_up" for i in range(10)]
)
TEST_CSV = (
    "text,category\nWhen will my card come?,card_arrival\n"
    "My card was stolen,lost_or_stolen_card\nNo refund yet,Refund_not_showing_up\n"
)
CATEGORIES = json.dumps(LABELS)


def fake_dataset() -> tuple[dict[str, bytes], dict[str, str]]:
    files = {
        "train.csv": TRAIN_CSV.encode(),
        "test.csv": TEST_CSV.encode(),
        "categories.json": CATEGORIES.encode(),
    }
    checksums = {name: hashlib.sha256(body).hexdigest() for name, body in files.items()}
    return files, checksums


def serve(files: dict[str, bytes]) -> httpx.MockTransport:
    def handler(request: httpx.Request) -> httpx.Response:
        name = request.url.path.rsplit("/", 1)[-1]
        return httpx.Response(200, content=files[name]) if name in files else httpx.Response(404)

    return httpx.MockTransport(handler)


@pytest.fixture
def data_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A prepared data directory built from a tiny fake Banking77."""
    files, checksums = fake_dataset()
    monkeypatch.setattr(data, "FILES", checksums)
    data.prepare(tmp_path, transport=serve(files))
    return tmp_path

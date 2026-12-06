"""Banking77: download, verify, split and load.

Banking77 (Casanueva et al., 2020) is 13,083 messages that customers sent a bank, each labeled
by people with one of 77 intents. It's licensed CC BY 4.0:
https://github.com/PolyAI-LDN/task-specific-datasets

`prepare` writes four files to the data directory:
    train.jsonl  90% of the original training set, for fine-tuning
    val.jsonl    the other 10%, for choosing settings (stratified, fixed seed)
    test.jsonl   the original test set; touch it only to report results
    labels.json  the 77 intents, in the dataset's order
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import random
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path

import httpx

BASE_URL = "https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/master/banking_data"
# Checksums of the files this project was built against, so a changed upstream file can't
# silently change the results.
FILES = {
    "train.csv": "b06e26ac675513959a63135f11b94ea7786ed02da65db93a5650d8838cbc664b",
    "test.csv": "d12d6e3bc4c3103966ae786dc435913c0c563dfa328f5a3646d0e62cfeeb474d",
    "categories.json": "53261da888122daf2d120d925458631d9619e15d82e56052e7a42e535ce32b63",
}
VALIDATION_FRACTION = 0.1
SEED = 0
SPLITS = ("train", "val", "test")


@dataclass(frozen=True)
class Example:
    text: str
    label: str


def clean(text: str) -> str:
    """Collapse whitespace. A few messages contain line breaks, which would break the prompt's
    one-line format."""
    return " ".join(text.split())


def download(
    data_dir: Path,
    *,
    base_url: str = BASE_URL,
    files: dict[str, str] | None = None,
    transport: httpx.BaseTransport | None = None,
) -> Path:
    """Fetch the raw files into data_dir/raw, skipping any that are already there and intact."""
    raw = data_dir / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    with httpx.Client(transport=transport, timeout=60, follow_redirects=True) as client:
        for name, expected in (files or FILES).items():
            path = raw / name
            if path.exists() and _sha256(path.read_bytes()) == expected:
                continue
            response = client.get(f"{base_url}/{name}")
            response.raise_for_status()
            actual = _sha256(response.content)
            if actual != expected:
                raise ValueError(
                    f"{name} has changed upstream (sha256 {actual}, expected {expected}). "
                    "Check the dataset before updating the checksum in data.py."
                )
            path.write_bytes(response.content)
    return raw


def stratified_split(
    examples: list[Example], fraction: float = VALIDATION_FRACTION, seed: int = SEED
) -> tuple[list[Example], list[Example]]:
    """Hold out the same fraction of every label, so rare intents appear in both parts."""
    by_label: dict[str, list[Example]] = defaultdict(list)
    for example in examples:
        by_label[example.label].append(example)
    rng = random.Random(seed)
    train: list[Example] = []
    val: list[Example] = []
    for label in sorted(by_label):
        group = by_label[label][:]
        rng.shuffle(group)
        n_val = max(1, round(len(group) * fraction))
        val += group[:n_val]
        train += group[n_val:]
    rng.shuffle(train)
    rng.shuffle(val)
    return train, val


def prepare(data_dir: Path, *, transport: httpx.BaseTransport | None = None) -> dict[str, int]:
    """Download Banking77 and write the splits. Returns the number of examples in each."""
    raw = download(data_dir, transport=transport)
    labels: list[str] = json.loads((raw / "categories.json").read_text(encoding="utf-8"))
    original_train = _read_csv(raw / "train.csv")
    test = _read_csv(raw / "test.csv")
    unknown = {e.label for e in original_train + test} - set(labels)
    if unknown:
        raise ValueError(f"Labels missing from categories.json: {sorted(unknown)}")

    train, val = stratified_split(original_train)
    splits = {"train": train, "val": val, "test": test}
    for name, examples in splits.items():
        lines = [json.dumps(asdict(e), ensure_ascii=False) for e in examples]
        (data_dir / f"{name}.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (data_dir / "labels.json").write_text(json.dumps(labels, indent=1) + "\n", encoding="utf-8")
    return {name: len(examples) for name, examples in splits.items()}


def load(data_dir: Path, split: str) -> list[Example]:
    if split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}, not {split!r}")
    path = data_dir / f"{split}.jsonl"
    if not path.exists():
        raise FileNotFoundError(f"{path} doesn't exist yet. Run `llmft data` first.")
    with path.open(encoding="utf-8") as f:
        return [Example(**json.loads(line)) for line in f if line.strip()]


def load_labels(data_dir: Path) -> list[str]:
    path = data_dir / "labels.json"
    if not path.exists():
        raise FileNotFoundError(f"{path} doesn't exist yet. Run `llmft data` first.")
    return json.loads(path.read_text(encoding="utf-8"))


def sample(examples: list[Example], limit: int | None, seed: int = SEED) -> list[Example]:
    """The same `limit` examples every time, so every model is scored on the same messages."""
    if not limit or limit >= len(examples):
        return examples
    return random.Random(seed).sample(examples, limit)


def _read_csv(path: Path) -> list[Example]:
    reader = csv.DictReader(io.StringIO(path.read_text(encoding="utf-8"), newline=""))
    return [Example(text=clean(row["text"]), label=row["category"]) for row in reader]


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()

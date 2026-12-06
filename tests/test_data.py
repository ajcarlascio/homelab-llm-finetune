import json

import pytest

from llmft import data
from llmft.data import Example, stratified_split

from .conftest import LABELS, fake_dataset, serve


def test_prepare_writes_all_splits(data_dir):
    assert data.load_labels(data_dir) == LABELS
    train, val, test = (data.load(data_dir, s) for s in data.SPLITS)
    assert len(train) + len(val) == 30
    assert {e.label for e in val} == set(LABELS)  # every label is held out
    assert len(test) == 3
    assert all("\n" not in e.text for e in train + val)  # line breaks were collapsed


def test_split_is_stratified_and_repeatable():
    examples = [Example(f"m{i}", label) for label in "abc" for i in range(20)]
    train, val = stratified_split(examples, fraction=0.1, seed=7)
    assert sorted(e.label for e in val) == ["a", "a", "b", "b", "c", "c"]
    assert not set(train) & set(val)
    assert (train, val) == stratified_split(examples, fraction=0.1, seed=7)


def test_download_rejects_a_changed_file(tmp_path):
    files, checksums = fake_dataset()
    tampered = {**files, "test.csv": b"text,category\nsomething else,card_arrival\n"}
    with pytest.raises(ValueError, match="changed upstream"):
        data.download(tmp_path, files=checksums, transport=serve(tampered))


def test_download_skips_intact_files(tmp_path):
    files, checksums = fake_dataset()
    data.download(tmp_path, files=checksums, transport=serve(files))
    # Nothing is served now, so this only passes if nothing is fetched again.
    data.download(tmp_path, files=checksums, transport=serve({}))


def test_sample_is_stable():
    examples = [Example(str(i), "a") for i in range(100)]
    assert data.sample(examples, 10) == data.sample(examples, 10)
    assert data.sample(examples, 0) == examples
    assert data.sample(examples, None) == examples


def test_load_explains_a_missing_split(tmp_path):
    with pytest.raises(FileNotFoundError, match="llmft data"):
        data.load(tmp_path, "train")


def test_real_checksums_cover_every_file():
    assert set(data.FILES) == {"train.csv", "test.csv", "categories.json"}
    assert all(len(sha) == 64 for sha in data.FILES.values())
    json.dumps(data.FILES)

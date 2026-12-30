import json
from types import SimpleNamespace

import polars as pl
import pytest

from pinnerformer import experiment
from pinnerformer.pipeline import prepare_split, split_fingerprint
from pinnerformer.prepared import read_snapshot, read_targets
from pinnerformer.shards import TrainingShards


def test_upgrade_preserves_tokens_targets_and_old_split_on_failure(
    tmp_path, monkeypatch
):
    root = tmp_path / "prepared"
    bucket = root / "evaluation-shards/bucket=0"
    bucket.mkdir(parents=True)
    (root / "training-shards").mkdir()
    dataset = tmp_path / "events.json"
    source_table = tmp_path / "listens.parquet"
    pl.DataFrame({"uid": ["u"], "item": ["0001"], "ts": [1]}).write_parquet(
        source_table
    )
    spec = {
        "name": "sample",
        "user": "uid",
        "item": "item",
        "time": "ts",
        "events": {"listen": True},
        "sources": [{"path": str(source_table), "event": "listen"}],
    }
    dataset.write_text(json.dumps(spec))
    opts = SimpleNamespace(
        length=256, seed=42, **dict.fromkeys(experiment.SPLIT_SETTINGS, 1)
    )
    info = {
        "version": 2,
        "cutoff": 9,
        "evaluation_buckets": [0],
        "input_fingerprint": split_fingerprint(dataset, spec, opts),
    }
    opts.user_fraction = 1.0
    assert split_fingerprint(dataset, spec, opts) == info["input_fingerprint"]
    catalog = ["9007199254740993", "0001", "2"]
    old = {
        "preparation.json": info,
        "catalog.json": catalog,
        "catalog_groups.json": {"0001": "g1"},
        "feature_vocab.json": {"track_group": ["g1"], "is_organic": [0, 1]},
        "split.json": {
            "cutoff": 9,
            "train": ["u"],
            "validation": [],
            "evaluation": ["v"],
        },
        "training-shards/manifest.json": {
            "version": 1,
            "num_buckets": 1,
            "train_users": {"0": 1},
        },
    }
    truth = {
        "all": ["0001"],
        "recent": [],
        "returning": [],
        "new": ["0001"],
        "unknown": [],
        "next": ["0001"],
    }
    for filename, value in old.items():
        (root / filename).write_text(json.dumps(value))
    source = bucket / "targets.jsonl"
    source.write_text(json.dumps([2, "v", truth]) + "\n")
    (root / "keep.txt").write_text("owned by user")

    def no_rebuild(*args, **kwargs):
        pytest.fail("An unchanged split must keep its original training data")

    monkeypatch.setattr(experiment, "main", no_rebuild)
    # Fail after target conversion in the staging directory.
    (root / "catalog.json").write_text("broken")
    with pytest.raises(ValueError):
        prepare_split(root, dataset, spec, opts, [])
    assert source.is_file() and not (bucket / "targets.parquet").exists()
    assert json.loads((root / "preparation.json").read_text()) == info
    (root / "catalog.json").write_text(json.dumps(catalog))
    prepare_split(root, dataset, spec, opts, [])
    assert list(root.rglob("*.json")) == [root / "preparation.json"]
    assert not list(root.rglob("*.jsonl"))
    vocab = pl.read_parquet(root / "vocabulary.parquet")
    assert vocab.select("track_index", "track_id").rows() == list(enumerate(catalog, 1))
    for filename in old.keys() - {"training-shards/manifest.json"}:
        assert read_snapshot(root, filename) == old[filename]
    assert list(read_targets(bucket)) == [(2, "v", truth)]
    assert TrainingShards.open(root / "training-shards").train_users == {0: 1}
    assert (root / "keep.txt").read_text() == "owned by user"
    assert pl.read_parquet(root / "events.parquet").select(
        "user_id", "item_id", "category_id", "event_type"
    ).rows() == [("u", "0001", None, "listen")]
    before = (root / "preparation.json").stat().st_mtime_ns
    prepare_split(root, dataset, spec, opts, [])
    assert (root / "preparation.json").stat().st_mtime_ns == before

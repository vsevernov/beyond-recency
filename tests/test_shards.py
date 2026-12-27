import json
from pathlib import Path
from types import SimpleNamespace

import polars as pl
import pytest
from polars.testing import assert_frame_equal

from pinnerformer.evaluation import History, classify_targets, target_slices
from pinnerformer.experiment import main
from pinnerformer.prepared import read_snapshot, read_targets
from pinnerformer.shards import TrainingShards, assign_buckets

ROOT = Path(__file__).resolve().parents[1]


def test_balanced_assignment_is_repeatable_for_skewed_ids():
    users = pl.DataFrame({"user_id": [str(2**54 + i * 400) for i in range(301)]})
    balanced = assign_buckets(users, 8, "balanced", 17)
    counts = balanced.group_by("bucket").len()["len"].to_list()
    assert len(counts) == 8 and max(counts) - min(counts) == 1
    assert assign_buckets(users, 8, "modulo", 17)["bucket"].n_unique() == 1
    assert_frame_equal(balanced, assign_buckets(users.reverse(), 8, "balanced", 17))


@pytest.mark.parametrize(
    "groups",
    [None, {"a": "old", "z": "old", "b": "current", "c": "other", "q": "unseen"}],
)
def test_disk_target_classification_matches_full_positive_history(groups):
    users = {1: ["a", "b", "b", "c", "q"], 2: ["q"]}
    times = {1: [1, 2, 4, 4, 8], 2: [1]}
    flags = {1: [1, 1, 1, 1, 0], 2: [0]}
    future = ["a", "b", "c", "z", "q", "unknown"]
    raw = pl.DataFrame(
        [
            (u, str(u), t, track, flag, groups.get(track) if groups else None)
            for u, items in users.items()
            for t, track, flag in zip(times[u], items, flags[u])
        ],
        schema=[
            "user_index",
            "user_id",
            "timestamp",
            "track_id",
            "is_positive",
            "track_group",
        ],
        orient="row",
    )
    targets = pl.DataFrame({"user_index": [1, 2], "targets": [future, future]})
    actual = classify_targets(raw.lazy(), targets, 10, groups, 1)
    for idx, _, rows in actual.iter_rows():
        history = History(users[idx], times[idx], [], flags[idx])
        slices = target_slices(history, set(future), groups, 1)
        for key in ("recent", "returning", "new", "unknown"):
            assert {r["track_id"] for r in rows if r["slice"] == key} == slices[key]


def test_saved_shards_support_repartitioning_and_equal_rank_steps(
    tmp_path, yambda_data
):
    data = yambda_data
    reference = None
    for n in (3, 5):
        out = tmp_path / str(n)
        main(
            [
                "--dataset",
                str(data / "yambda-50m.json"),
                "--output",
                str(out),
                "--prepare-only",
                "--num-buckets",
                str(n),
                "--length",
                "4",
                "--max-train-actions",
                "32",
                "--validation-fraction",
                "0.1",
                "--device",
                "cuda",
            ]
        )
        study = out / "yambda-50m"
        assert not (out / "metrics.csv").exists()
        assert not list(study.glob("*.pt"))
        shards = TrainingShards.open(study / "training-shards")
        split = read_snapshot(study, "split.json")
        assert sum(shards.train_users.values()) == len(split["train"])
        assert max(shards.train_users.values()) - min(shards.train_users.values()) <= 1
        assert sorted(shards.epoch_order(42, 0)) == list(range(n))
        args = SimpleNamespace(batch_size=3, drop_last=False, sequences_per_user=2)
        counts = shards.batch_counts(args, world_size=2)
        frames = []
        for bucket, nusers in shards.train_users.items():
            original = shards.read_train(bucket)
            frames.append(original)
            assert original.group_by("user_index").len()["len"].max() <= 32
            assert original["user_index"].n_unique() == nusers
            assert set(shards.read_validation(bucket)["user_index"]).isdisjoint(
                original["user_index"]
            )
            covered = set()
            for epoch in range(2):
                a, b = (
                    shards.read_train(bucket, rank=r, world_size=2, epoch=epoch)
                    for r in range(2)
                )
                assert set(a["user_index"]).isdisjoint(b["user_index"])
                for frame in (a, b):
                    ids = frame["user_index"].unique()
                    covered.update(ids)
                    assert len(ids) == nusers // 2
                    assert (len(ids) * 2 + 2) // 3 == counts[bucket]
                    assert_frame_equal(
                        frame.sort(frame.columns),
                        original.filter(pl.col("user_index").is_in(ids.implode())).sort(
                            frame.columns
                        ),
                    )
            assert covered == set(original["user_index"])
        with pytest.raises(ValueError, match="rank"):
            shards.read_train(0, rank=2, world_size=2)
        inputs = pl.read_parquet(
            study / "evaluation-shards" / "*" / "input.parquet", hive_partitioning=False
        )
        assert inputs.group_by("user_index").len()["len"].max() == 4
        truth = {
            uid: labels
            for bucket in (study / "evaluation-shards").glob("bucket=*")
            for _, uid, labels in read_targets(bucket)
        }
        assert set(truth) == set(split["evaluation"])
        train = pl.concat(frames)
        actual = (
            split,
            truth,
            read_snapshot(study, "catalog.json"),
            train.sort(train.columns),
            inputs.sort(inputs.columns),
        )
        if reference:
            assert actual[:3] == reference[:3]
            assert_frame_equal(actual[3], reference[3])
            assert_frame_equal(actual[4], reference[4])
        reference = actual


def test_training_from_saved_shards_works_after_source_removal(
    tmp_path, yambda_data, small_profile
):
    data = yambda_data
    profile = [
        "--training-config",
        str(small_profile),
        "--objectives",
        "aa",
        "daa",
        "--threads",
        "1",
    ]
    first, replay = tmp_path / "first", tmp_path / "replay"
    main(
        [
            "--dataset",
            str(data / "yambda-50m.json"),
            "--num-buckets",
            "5",
            "--save-shards",
            "--output",
            str(first),
            *profile,
        ]
    )
    for path in data.glob("*.parquet"):
        path.unlink()
    prepared = first / "yambda-50m"
    main(["--prepared", str(prepared), "--output", str(replay), *profile])
    for artifact in (
        "catalog.json",
        "split.json",
        "preparation.json",
        "feature_vocab.json",
        "checkpoints.json",
        "aa.loss.json",
        "daa.loss.json",
        "popularity.jsonl",
        "aa.jsonl",
        "daa.jsonl",
    ):
        assert (prepared / artifact).read_bytes() == (
            replay / "yambda-50m" / artifact
        ).read_bytes()
    assert (replay / "metrics.csv").read_bytes() == (first / "metrics.csv").read_bytes()
    assert json.loads((replay / "run.json").read_text())["num_buckets"] == 5
    checkpoints = json.loads((prepared / "checkpoints.json").read_text())
    assert all("_buckets5_" in filename for filename in checkpoints.values())
    assert all(
        (replay / "yambda-50m" / filename).is_file()
        for filename in checkpoints.values()
    )
    for flags in (["--length", "128"], ["--num-buckets", "7"]):
        bad = tmp_path / "invalid"
        with pytest.raises(SystemExit):
            main(["--prepared", str(prepared), "--output", str(bad), *profile, *flags])
        assert not bad.exists()
    missing = next((prepared / "evaluation-shards").glob("*/input.parquet"))
    missing.unlink()
    with pytest.raises(FileNotFoundError):
        main(
            [
                "--prepared",
                str(prepared),
                "--output",
                str(tmp_path / "incomplete"),
                *profile,
            ]
        )
    assert not (tmp_path / "incomplete").exists()

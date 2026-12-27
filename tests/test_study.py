import csv
import json
import logging
from collections import defaultdict

import polars as pl
import pytest
import torch
from polars.testing import assert_frame_equal

from pinnerformer.datasets import PinnerFormerInferenceDataset, PinnerFormerTrainDataset
from pinnerformer.evaluation import DAY, History, split_events, target_slices
from pinnerformer.events import read_spec, scan_sources
from pinnerformer.experiment import main
from pinnerformer.model import PinnerFormer
from pinnerformer.training import encode

DATASETS = ("yambda-50m", "yambda-500m")


def test_interest_slices_include_all_events_tied_at_recent_boundary():
    h = History(["a", "b", "c", "x"], [1, 2, 2, 3], [1] * 4, [1, 1, 1, 0])
    groups = {"a": "old", "b": "r", "c": "s", "x": "new", "d": "old"}
    slices = target_slices(h, set("abcdx?"), groups, 1)
    assert slices == {
        "all": set("abcdx?"),
        "returning": {"a", "d"},
        "recent": {"b", "c"},
        "new": {"x"},
        "unknown": {"?"},
    }


@pytest.mark.parametrize("objective", ["aa", "daa", "dla_time", "dla_pos"])
def test_training_targets(objective):
    frame = pl.DataFrame(
        {
            "user_index": [1] * 5,
            "track_index": [1, 2, 3, 4, 5],
            "timestamp": [0, 10, 10, 20, 30],
            "event_type_id": [1] * 5,
            "is_positive": [1, 1, 0, 1, 1],
            "track_group_index": [0] * 5,
            "is_organic": [-1] * 5,
        }
    )
    dataset = PinnerFormerTrainDataset(
        frame,
        observed_until=100000,
        max_seq_len=5,
        target_window_days=1,
        mode=objective,
        deterministic=True,
    )
    dataset.cutoffs_list[0] = [2]
    row = dataset[0]
    labels = row["targets"][row["targets_mask"]].tolist()
    if objective == "aa":
        assert labels == [4, 5]
    else:
        assert len(labels) == 3
        assert set(labels[1:]) <= {4, 5}
        assert labels[0] in ({4, 5} if objective == "daa" else {2, 4, 5})


@pytest.mark.parametrize("objective", ["dla_time", "dla_pos"])
def test_local_objective_masks_users_without_an_eligible_cutoff(objective):
    frame = pl.DataFrame(
        {
            "user_index": [1] * 6 + [2] * 6,
            "track_index": list(range(1, 7)) * 2,
            "timestamp": list(range(6)) * 2,
            "event_type_id": [1] * 12,
            "is_positive": [1] * 6 + [1, 1, 1, 1, 1, 0],
            "track_group_index": [0] * 12,
            "is_organic": [-1] * 12,
        }
    )
    dataset = PinnerFormerTrainDataset(
        frame, observed_until=10, max_seq_len=6, min_hist=5, mode=objective
    )
    assert dataset.n_with_cutoff == 1
    assert dataset[0]["targets_mask"].any()
    assert not dataset[1]["targets_mask"].any()


def test_causal_prefix():
    torch.manual_seed(7)
    model = PinnerFormer(4, 2, 8, 5, organic_values=(0, 1)).eval()
    batch = {
        "track_indices": torch.tensor([[1, 2, 3]]),
        "event_type_ids": torch.ones((1, 3), dtype=torch.long),
        "timestamps": torch.tensor([[0, 8, 30]]),
        "time_since_previous": torch.tensor([[0, 8, 22]]),
        "seq_mask": torch.ones((1, 3), dtype=torch.bool),
        "is_organic": torch.tensor([[0, 1, -1]]),
        "track_group_indices": torch.zeros((1, 3), dtype=torch.long),
    }
    with torch.no_grad():
        torch.testing.assert_close(
            encode(model, batch)[:, :2],
            encode(model, {k: v[:, :2] for k, v in batch.items()}),
        )


def test_feature_tokens_are_fit_on_training_history_only():
    rows = [
        (u, "base", d * DAY, "common", 0 if u == "a" else 1)
        for u in ("a", "b")
        for d in (1, 2, 3, 4, 5, 41, 54)
    ]
    rows += [(u, "future-item", 41 * DAY, "future-group", None) for u in ("a", "b")]
    events = pl.DataFrame(
        rows,
        schema=["user_id", "track_id", "timestamp", "track_group", "is_organic"],
        orient="row",
    )
    train, hist, targets, items, held, _, vocab = split_events(
        events, 40 * DAY, 42, use_track_group=True
    )
    held_user = held["user_id"].item()
    assert vocab == {
        "track_group": ["common"],
        "is_organic": [1 if held_user == "a" else 0],
    }
    assert (
        train["track_group_index"].unique().to_list()
        == hist["track_group_index"].unique().to_list()
        == [1]
    )
    assert train["is_organic"].unique().to_list() == vocab["is_organic"]
    held_value = 0 if held_user == "a" else 1
    assert hist["is_organic"].unique().to_list() == [held_value]
    batch = PinnerFormerInferenceDataset(hist, max_seq_len=6)[0]
    assert batch["is_organic"].tolist() == [[held_value] * 5 + [-1]]
    model = PinnerFormer(1, 1, 8, 6, organic_values=vocab["is_organic"])
    assert model.organic_embedding_indices[batch["is_organic"] + 1].tolist() == [
        [0] * 6
    ]
    assert model.organic_embedding_indices[vocab["is_organic"][0] + 1] == 1
    assert items["track_id"].to_list() == ["base"]
    assert set(targets["targets"].item()) == {"base", "future-item"}


def test_full_study(tmp_path, caplog, yambda_data, small_profile):
    data = yambda_data
    frame, nested = [
        scan_sources(read_spec(data / f"{name}.json")).collect() for name in DATASETS
    ]
    assert frame.height == 4000
    assert_frame_equal(frame, nested)
    assert_frame_equal(
        frame.head(1),
        frame.filter((frame["user_id"] == "0") & (frame["timestamp"] == 0)),
    )
    assert frame.head(2).select(
        "is_organic", "played_ratio_pct", "track_length_seconds"
    ).rows() == [
        (0, 60, 120),
        (1, 60, 120),
    ]
    result = tmp_path / "result"
    args = [
        "--dataset",
        str(data / "yambda-50m.json"),
        "--dataset",
        str(data / "yambda-500m.json"),
        "--output",
        str(result),
        "--training-config",
        str(small_profile),
        "--epochs",
        "2",
        "--width",
        "8",
        "--threads",
        "1",
        "--save-events",
    ]
    with caplog.at_level(logging.INFO, logger="pinnerformer"):
        main(args)
    assert len(list(result.glob("*/*.scalars.csv"))) == 8
    assert not list(result.rglob("*.html"))
    for name in DATASETS:
        for objective in ("aa", "daa", "dla_time", "dla_pos"):
            series = defaultdict(list)
            with (result / name / f"{objective}.scalars.csv").open() as f:
                for row in csv.DictReader(f):
                    series[row["title"] + "/" + row["series"]].append(
                        [int(row["iteration"]), float(row["value"])]
                    )
            losses = json.loads((result / name / f"{objective}.loss.json").read_text())
            assert series["loss/train_epoch"] == list(map(list, enumerate(losses, 1)))
            assert series["progress/percent"][-1][1] == 100
            assert len(series["Loss Val/val"]) >= 2
            assert len(series["lr/encoder"]) == len(series["lr/embeddings"])
            assert series["lr/encoder"][0][0] == 1
            assert series["embeddings/norm"][0][0] == 0
            assert series["embeddings/norm"][-1][0] == series["lr/encoder"][-1][0]
            assert series["embeddings/drift"][0] == [0, 0.0]
            assert series["embeddings/drift"][-1][1] > 0.0
            assert series["model/temperature"][0] == [0, 1.0]
            assert all(0 <= value <= 1 for _, value in series["metric/auc/val"])
            assert series["metric/hitrate@10/val"]
    logs = caplog.messages
    for name in DATASETS:
        assert any(msg.startswith(f"[{name}] Split ready") for msg in logs)
        for objective in ("aa", "daa", "dla_time", "dla_pos"):
            prefix = f"[{name}/{objective}] "
            messages = [
                msg.removeprefix(prefix) for msg in logs if msg.startswith(prefix)
            ]
            stages = [
                "Preparing training sequences",
                "Epoch 1/2 started",
                "Epoch 1/2 batch 1/",
                "Epoch 1/2 finished",
                "Epoch 2/2 finished",
                "Ranking top-20",
                "Recall@20 all=",
            ]
            indices = [
                next(i for i, msg in enumerate(messages) if msg.startswith(stage))
                for stage in stages
            ]
            assert indices == sorted(indices)
    with (result / "metrics.csv").open() as f:
        summary = list(csv.DictReader(f))
    assert len(summary) == 50
    for name in DATASETS:
        root = result / name
        split = json.loads((root / "split.json").read_text())
        assert set(split["train"]).isdisjoint(split["evaluation"])
        catalog = json.loads((root / "catalog.json").read_text())
        assert "99" not in catalog
        vocab = json.loads((root / "feature_vocab.json").read_text())
        normalized = pl.read_parquet(root / "events.parquet")
        checkpoints = json.loads((root / "checkpoints.json").read_text())
        assert set(checkpoints) == {"aa", "daa", "dla_pos", "dla_time"}
        suffix = (
            "__ep2_bs8_acc1_buckets3_layers2_heads4_width8_len64_id32"
            "_neg128_ib64_lr0.0001_logq-off_seed42.pt"
        )
        assert checkpoints == {
            objective: objective + suffix for objective in checkpoints
        }
        assert {path.name for path in root.glob("*.pt")} == set(checkpoints.values())
        weights = torch.load(root / checkpoints["aa"], weights_only=True)
        assert (
            weights["track_group_embeddings.weight"].shape[0]
            == len(vocab["track_group"]) + 1
        )
        assert (
            weights["is_organic_embeddings.weight"].shape[0]
            == len(vocab["is_organic"]) + 1
        )
        assert vocab == {"track_group": [], "is_organic": [0, 1]}
        assert normalized["track_group"].is_null().all()
        reference = None
        for path in sorted(root.glob("*.jsonl")):
            records = [json.loads(line) for line in path.read_text().splitlines()]
            targets = {r["user"]: r["targets"] for r in records}
            assert set(targets) == set(split["evaluation"])
            if reference is None:
                reference = targets
            assert targets == reference
            for r in records:
                ranking, truth = r["ranking"], r["targets"]["all"]
                assert len(set(ranking)) == len(ranking) == 20
                assert set(ranking) <= set(catalog)
                assert "99" in truth
                assert r["recall"]["all"] == len(
                    set(ranking).intersection(truth)
                ) / len(truth)
            for row in summary:
                if row["dataset"] == name and row["objective"] == path.stem:
                    scores = [
                        r["recall"][row["slice"]]
                        for r in records
                        if row["slice"] in r["recall"]
                    ]
                    assert int(row["users"]) == len(scores)
                    assert int(row["k"]) == 20
                    if scores:
                        assert float(row["macro_recall"]) == pytest.approx(
                            sum(scores) / len(scores)
                        )
                    else:
                        assert row["macro_recall"] == ""
    with pytest.raises(SystemExit):
        main(args)
    broken = tmp_path / "bad"
    (data / "yambda-500m.parquet").unlink()
    overrides = {
        str(result): str(broken),
    }
    with pytest.raises(FileNotFoundError):
        main([overrides.get(a, a) for a in args])
    assert not broken.exists()


def test_paired_comparison(tmp_path):
    from pinnerformer.compare import compare

    for name, ranking in [("aa", ["a", "b"]), ("daa", ["b", "a"])]:
        rows = [
            {
                "user": "1",
                "ranking": ranking,
                "targets": {"returning": ["b", "c"], "new": []},
            },
            {"user": "2", "ranking": ranking, "targets": {"returning": [], "new": []}},
        ]
        (tmp_path / f"{name}.jsonl").write_text("\n".join(map(json.dumps, rows)))
    assert compare(tmp_path, "aa", "daa", "returning", 1) == {
        "users": 1,
        "delta": 0.5,
        "ci95": [0.5, 0.5],
    }
    assert compare(tmp_path, "aa", "daa", "new", 1)["delta"] is None
    with pytest.raises(ValueError):
        compare(tmp_path, "aa", "daa", "returning", 3)

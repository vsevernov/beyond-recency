import argparse
import json
from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest
import torch

from pinnerformer.evaluation import DAY, prepare_split
from pinnerformer.experiment import main
from pinnerformer.loss import sampled_softmax
from pinnerformer.model import PinnerFormer
from pinnerformer.optimization import RowWiseAdagrad
from pinnerformer.settings import DEFAULTS, add_training_settings, encoder_settings
from pinnerformer.shards import TrainingShards


def test_profile_comments_do_not_change_joint_training(tmp_path):
    path = tmp_path / "profile.json"
    path.write_text(
        json.dumps(
            {
                "_comment": {"logq": "Sampling correction"},
                "variants": {
                    "aa": {"_comment": "One anchor", "logq": True},
                    "daa": {"_comment": "Multiple anchors", "logq": True},
                },
            }
        )
    )
    argv = ["--training-config", str(path)]
    parser = argparse.ArgumentParser()
    effective = add_training_settings(parser, argv)
    args = parser.parse_args(argv)
    assert args.objectives == ["aa", "daa"]
    assert args.logq and effective == {"logq": True}


def test_reference_profile_and_cli_precedence(small_profile):
    assert (
        DEFAULTS["width"],
        DEFAULTS["length"],
        DEFAULTS["num_heads"],
        DEFAULTS["num_layers"],
    ) == (128, 256, 4, 8)
    assert (DEFAULTS["negatives"], DEFAULTS["inbatch_negatives"]) == (8192, 5000)
    argv = [
        "--width",
        "12",
        "--training-config",
        str(small_profile),
        "--drop-last",
    ]
    parser = argparse.ArgumentParser()
    add_training_settings(parser, argv)
    args = parser.parse_args(argv)
    assert (args.width, args.num_buckets, args.drop_last) == (12, 3, True)
    model = PinnerFormer(5, 1, **encoder_settings(vars(args)))
    block = model.encoder.layers[0]
    assert len(model.encoder.layers) == 2
    assert (block.self_attn.num_heads, block.linear1.weight.shape) == (4, (48, 12))
    assert model.track_embeddings.weight.shape == (6, 32)
    assert model.get_track_embeddings(torch.tensor([0, 1])).shape == (2, 12)


@pytest.mark.parametrize(
    "settings",
    [
        {"batch_size": True},
        {"num_bucket": 5},
        {"width": 21},
        {"inbatch_negatives": 0, "negatives": 0},
    ],
)
def test_invalid_settings_fail_before_data_or_output(tmp_path, settings):
    path = tmp_path / "settings.json"
    path.write_text(json.dumps(settings))
    with pytest.raises(SystemExit, match="2"):
        main(
            [
                "--dataset",
                "missing.json",
                "--output",
                str(tmp_path / "run"),
                "--training-config",
                str(path),
            ]
        )
    assert not (tmp_path / "run").exists()


def test_shards_use_raw_user_ids_and_training_catalog_only(tmp_path):
    ids = [2**53 + i for i in range(21)]
    events = pl.DataFrame(
        [
            (str(uid), f"track-{uid}" if d == 5 else str(d), d * DAY)
            for uid in ids
            for d in (1, 2, 3, 4, 5, 6, 7, 21, 24)
        ],
        schema=["user_id", "track_id", "timestamp"],
        orient="row",
    )
    train, hist, future, tracks, held, _, _, members = prepare_split(
        events,
        20 * DAY,
        42,
        4,
        workdir=tmp_path,
        num_buckets=3,
        max_train_actions=4,
        min_history=2,
        validation_fraction=0.4,
    )
    train = train.collect()
    actual_val = set(members.filter(pl.col("validation"))["user_id"])
    training = set(members["user_id"]) - actual_val
    test = set(held["user_id"])
    assert test.isdisjoint(actual_val | training)
    assert actual_val and training
    for bucket in range(3):
        raw_ids = sorted(
            uid for uid in ids if uid % 3 == bucket and str(uid) not in test
        )
        expected_val = (
            pl.Series(raw_ids).sample(fraction=0.4, seed=42 + bucket).to_list()
        )
        assert set(
            map(
                int,
                members.filter((pl.col("bucket") == bucket) & pl.col("validation"))[
                    "user_id"
                ],
            )
        ) == set(expected_val)
        part = pl.read_parquet(tmp_path / "capped" / f"{bucket}.parquet")
        assert {int(uid) for uid in part["user_id"]} == set(raw_ids)
        assert set(part["timestamp"]) == {d * DAY for d in (4, 5, 6, 7)}
    assert set(tracks["track_id"]) == {"4", "6", "7"} | {
        f"track-{uid}" for uid in training
    }
    assert train["timestamp"].max() < 20 * DAY
    assert set(hist["user_index"]) == set(held["user_index"])
    assert future["targets"].to_list() == [["21"]] * len(held)


def test_batch_counts_drop_at_each_bucket(tmp_path):
    shards = TrainingShards(tmp_path, 4, {1: 3, 2: 3, 3: 5})
    args = SimpleNamespace(batch_size=4, drop_last=True, sequences_per_user=1)
    assert shards.batch_counts(args) == {1: 0, 2: 0, 3: 1}
    with pytest.raises(ValueError, match="no-drop-last"):
        TrainingShards(tmp_path, 3, {1: 3, 2: 3}).batch_counts(args)
    args.drop_last = False
    assert shards.batch_counts(args) == {1: 1, 2: 1, 3: 2}


def test_rowwise_accumulator_sums_duplicate_gradients_before_squaring():
    table = torch.nn.Embedding(4, 2, sparse=True)
    table.weight.data.zero_()
    opt = RowWiseAdagrad([table.weight], lr=0.5, eps=1e-10)
    for _ in range(2):
        opt.zero_grad()
        (
            table(torch.tensor([1, 1, 2]))
            * torch.tensor([[1.0, 0.0], [2.0, 4.0], [0.0, 2.0]])
        ).sum().backward()
        opt.step()
    torch.testing.assert_close(
        opt.state[table.weight]["sum"], torch.tensor([0.0, 25.0, 4.0, 0.0])
    )
    expected = np.array([[0.0, 0.0], [3.0, 4.0], [0.0, 2.0], [0.0, 0.0]]) / np.sqrt(
        [[1.0], [12.5], [2.0], [1.0]]
    )
    np.testing.assert_allclose(
        table.weight.detach(), -0.5 * (1 + 1 / np.sqrt(2)) * expected, rtol=1e-6
    )


@pytest.mark.parametrize(
    "n_random,n_inbatch,expected_candidates", [(0, 1, 1), (2, 0, 2), (2, 1, 3)]
)
def test_independent_negative_pool_sizes(n_random, n_inbatch, expected_candidates):
    model = PinnerFormer(4, 1, width=4, num_layers=1)
    seen = []
    model.track_embeddings.register_forward_pre_hook(
        lambda _, args: seen.append(args[0].numel())
    )
    batch = {
        "user_index": torch.arange(2),
        "targets": torch.tensor([[1], [2]]),
        "targets_mask": torch.ones(2, 1, dtype=torch.bool),
        "user_positives": torch.zeros(2, 1, dtype=torch.long),
        "negatives": torch.tensor([3, 4])[:n_random],
    }
    loss = sampled_softmax(
        model, torch.randn(2, 1, 4), batch, 11, inbatch_negatives=n_inbatch
    )
    assert seen == [expected_candidates, 2]
    assert loss.isfinite()


def test_hash_fallback_uses_global_catalog_ids_and_keeps_pretrained_rows():
    indices = torch.tensor([0, 1, -1, 2, -2])
    vectors = torch.tensor([[1.0, 2.0, 3.0, 4.0], [-1.0, 0.0, 0.0, 1.0]])
    model = PinnerFormer(
        4,
        1,
        width=4,
        num_layers=1,
        hashed_embeddings=True,
        hashed_n_hashes=2,
        hashed_table_size=13,
        pretrained_tracks=(indices, vectors),
    )
    ids = torch.arange(5)
    result = model.lookup_tracks(ids)
    torch.testing.assert_close(result[[1, 3]], vectors)
    torch.testing.assert_close(
        result[[2, 4]], model.track_embeddings(torch.tensor([2, 4]))
    )
    assert result[0].count_nonzero() == 0
    result.sum().backward()
    assert model.pretrained_track_embeddings.weight.grad is None


def test_partial_accumulation_steps_and_validation_keep_training_state(
    tmp_path, monkeypatch
):
    from pinnerformer import training

    # Five microbatches per epoch across buckets of sizes three and two.
    # Every supervised microbatch has derivative 1, including the singleton last group.
    for bucket, users in [(0, 3), (1, 2)]:
        dest = tmp_path / f"bucket={bucket}"
        dest.mkdir()
        pl.DataFrame(
            [
                (u, i, i, 1, 0, 0, 1, u == users)
                for u in range(users + 1)
                for i in range(1, 8)
            ],
            schema=[
                "user_index",
                "track_index",
                "timestamp",
                "event_type_id",
                "track_group_index",
                "is_organic",
                "is_positive",
                "validation",
            ],
            orient="row",
        ).with_columns(pl.col("user_index").alias("user_slot")).write_parquet(
            dest / "part.parquet"
        )
    settings = {
        **DEFAULTS,
        "num_buckets": 2,
        "bucket_seed": 2,
        "epochs": 2,
        "grad_accum_steps": 2,
        "batch_size": 1,
        "num_workers": 0,
        "device": "cpu",
        "seed": 42,
        "negatives": 2,
        "length": 8,
        "logq": True,
    }
    model = PinnerFormer(7, 1, width=4, max_seq_len=8, num_layers=1)
    train_steps, val_counts, grad = [], [], []

    def sentinel_loss(model, batch, args, step, logq, *, training, logq_stats=None):
        assert model.training == training
        if training:
            train_steps.append(step)
            logq.update(torch.tensor([1]))
        else:
            val_counts.append(logq.total)
        return model.log_temp, 1

    monkeypatch.setattr(training, "batch_loss", sentinel_loss)
    real_step = torch.optim.AdamW.step

    def capture_step(optimizer, *args, **kwargs):
        grad.append(model.log_temp.grad.item())
        return real_step(optimizer, *args, **kwargs)

    monkeypatch.setattr(torch.optim.AdamW, "step", capture_step)
    training.fit(
        model,
        TrainingShards(tmp_path, 2, {0: 3, 1: 2}),
        {0: 3, 1: 2},
        SimpleNamespace(**settings),
        40 * DAY,
        "aa",
        dataset_name="study",
    )
    assert len(grad) == 6
    assert grad == pytest.approx([1.0] * 6, abs=2e-6)
    # NumPy seed 2 visits buckets [0, 1], seed 3 visits [1, 0].
    assert train_steps == [0, 0, 1, 2, 2, 3, 3, 4, 4, 5]
    assert val_counts == [3, 5, 7, 10]


def test_best_validation_epoch_supplies_checkpoint_for_final_ranking(
    tmp_path, monkeypatch, yambda_data, small_profile
):

    from pinnerformer import experiment, training

    data = yambda_data
    output = tmp_path / "result"
    args = [
        "--dataset",
        str(data / "yambda-50m.json"),
        "--training-config",
        str(small_profile),
        "--num-buckets",
        "3",
        "--validation-fraction",
        "0.2",
        "--checkpoint-selection",
        "validation-hitrate10",
        "--epochs",
        "3",
        "--sequences-per-user",
        "2",
        "--objectives",
        "daa",
        "--output",
        str(output),
    ]

    snapshots = []
    actual_validation = training.validation_hitrate

    def score(model, shards, args, cutoff, objective, epoch, writer):
        # Exercise the real fixed validation pass and compare its initial repeat.
        observed = actual_validation(
            model, shards, args, cutoff, objective, epoch, writer
        )
        assert 0 <= observed <= 1
        if epoch == 0:
            assert (
                actual_validation(model, shards, args, cutoff, objective, epoch, None)
                == observed
            )
        snapshots.append(model.track_embeddings.weight.detach().clone())
        # First trained epoch wins; an equal later result must keep those weights.
        return [0.1, 0.8, 0.8, 0.3][epoch]

    monkeypatch.setattr(training, "validation_hitrate", score)
    rank = experiment.ranked_users

    def checked_ranking(shards, model, *rest, **kwargs):
        if model is not None:
            torch.testing.assert_close(
                model.track_embeddings.weight, snapshots[1], rtol=0, atol=0
            )
        yield from rank(shards, model, *rest, **kwargs)

    monkeypatch.setattr(experiment, "ranked_users", checked_ranking)
    main(args)
    assert len(snapshots) == 4
    assert not torch.equal(snapshots[1], snapshots[3])
    root = output / "yambda-50m"
    checkpoint = json.loads((root / "checkpoints.json").read_text())["daa"]
    state = torch.load(root / checkpoint, weights_only=True)
    torch.testing.assert_close(
        state["track_embeddings.weight"], snapshots[1], rtol=0, atol=0
    )

import json
from pathlib import Path

import polars as pl
import pytest
import torch

from pinnerformer.datasets import PinnerFormerTrainDataset
from pinnerformer.model import PinnerFormer
from pinnerformer.settings import DEFAULTS, encoder_settings

ROOT = Path(__file__).resolve().parents[1]


def test_paper_positions_time_and_item_towers():
    settings = {
        **DEFAULTS,
        **json.loads((ROOT / "configs/pinnerformer.json").read_text()),
    }
    settings.update(settings["variants"]["daa"], sequence_origin="latest")
    assert (
        settings["width"],
        settings["retrieval_dim"],
        settings["num_layers"],
        settings["num_heads"],
    ) == (768, 256, 6, 8)
    assert (
        settings["horizon_days"] == 28
        and settings["logq"]
        and settings["interest_mode"] == "off"
    )
    raw = torch.tensor([[0.5, 1.0, -2.0], [-1.0, 0.0, 1.5]])
    model = PinnerFormer(
        2,
        1,
        **encoder_settings(
            {**settings, "width": 8, "retrieval_dim": 4, "num_layers": 1}
        ),
        pretrained_tracks=(torch.arange(3), raw),
    ).eval()
    ids = torch.tensor([[1, 2, 1], [1, 2, 0]])
    times = torch.tensor([[10, 20, 50], [15, 70, 0]])
    captured = {}

    def capture(name):
        def hook(module, inputs):
            captured[name] = inputs

        return hook

    model.positional_embeddings.register_forward_pre_hook(capture("pos"))
    model.ts_encoding.register_forward_pre_hook(capture("time"))
    model.input_projection.register_forward_pre_hook(capture("input"))
    states = model.get_users_embeddings(
        ids,
        ids * 0,
        ids.ne(0).long(),
        ids * 0,
        ids.ne(0),
        times,
        torch.tensor([[0, 10, 30], [0, 55, 0]]),
        listen_seconds=torch.tensor([[0.5, 4.0, 9.0], [1.0, 3.0, 0.0]]),
    )
    torch.testing.assert_close(
        captured["input"][0][0, :, -1], torch.tensor([0.5, 4.0, 9.0]).log()
    )
    assert captured["pos"][0].tolist() == [[2, 1, 0], [1, 0, 0]]
    assert captured["time"][1].tolist() == [[40, 30, 0], [55, 0, 0]]
    torch.testing.assert_close(captured["input"][0][0, :, :3], raw[[0, 1, 0]])
    candidates = model.get_track_embeddings(torch.tensor([1, 2]))
    assert candidates.shape == (2, 4) and states.shape == (2, 3, 4)
    (states[0, -1] @ candidates.T).sum().backward()
    assert model.pretrained_track_embeddings.weight.grad is None
    assert model.candidate_mlp[0].weight.grad.abs().sum() > 0
    assert model.input_projection.weight.grad.abs().sum() > 0


def test_paper_window_is_relative_to_end_of_input_and_only_positives_count():
    day = 86400
    frame = pl.DataFrame(
        {
            "user_index": [1] * 7,
            "timestamp": [d * day for d in [1, 10, 11, 12, 38, 38, 39]],
            "track_index": [1, 2, 3, 4, 5, 6, 7],
            "event_type_id": [1] * 7,
            "track_group_index": [0] * 7,
            "is_organic": [-1] * 7,
            "is_positive": [1, 1, 0, 1, 1, 0, 1],
        }
    )
    for mode in ("aa", "daa"):
        dataset = PinnerFormerTrainDataset(
            frame,
            observed_until=60 * day,
            max_seq_len=4,
            target_window_days=28,
            deterministic=True,
            mode=mode,
        )
        dataset.cutoffs_list[0] = [1]
        row = dataset[0]
        labels = row["targets"][row["targets_mask"]].tolist()
        if mode == "aa":
            assert labels == [4, 5]
            assert not row["targets_mask"][0, 0].any()
        else:
            assert row["targets_mask"].tolist() == [[True, True, False, False]]
            assert set(labels) <= {4, 5}


def test_paper_profile_trains_daa_from_shared_frozen_features(tmp_path, yambda_data):
    from pinnerformer.experiment import main

    fixture = yambda_data
    vectors = torch.randn(100, 5, generator=torch.Generator().manual_seed(8))
    pl.DataFrame({"item_id": range(100), "vector": vectors.tolist()}).write_parquet(
        tmp_path / "vectors.parquet"
    )
    profile = json.loads((ROOT / "configs/pinnerformer.json").read_text())
    profile.update(
        variants={"daa": {"track_embeddings": "vectors.parquet", "logq": True}},
        sequence_origin="latest",
        width=16,
        retrieval_dim=8,
        num_layers=1,
        length=16,
        negatives=12,
        inbatch_negatives=8,
        num_buckets=2,
        cms_table_size=128,
    )
    path = tmp_path / "profile.json"
    path.write_text(json.dumps(profile))
    settings = ["--training-config", str(path), "--threads", "1"]
    split = tmp_path / "split"
    main(
        [
            "--dataset",
            str(fixture / "yambda-50m.json"),
            "--prepare-only",
            "--output",
            str(split),
            *settings,
        ]
    )
    split = split / "yambda-50m"
    assert not (split / "dataset.json").exists()
    assert "dataset_config" in json.loads((split / "preparation.json").read_text())
    for shards in ["training-shards/*/*.parquet", "evaluation-shards/*/input.parquet"]:
        events = pl.read_parquet(split / shards)
        catalog = (
            pl.read_parquet(split / "vocabulary.parquet")
            .sort("track_index")["track_id"]
            .to_list()
        )
        item = int(catalog[events["track_index"][0] - 1])
        # The event fixture assigns length=120+item and played_ratio_pct=60+item%24
        assert (
            abs(events["listen_seconds"][0] - (120 + item) * (60 + item % 24) / 100)
            < 1e-4
        )
    result = tmp_path / "fit"
    main(["--prepared", str(split), "--output", str(result), *settings])
    result = result / "yambda-50m"
    checkpoints = json.loads((result / "checkpoints.json").read_text())
    assert list(checkpoints) == ["daa"]
    state = torch.load(result / checkpoints["daa"], weights_only=True)
    assert state["user_head.3.weight"].shape == (8, 64)
    assert state["candidate_mlp.2.weight"].shape == (8, 64)
    for idx, item in enumerate(catalog, start=1):
        torch.testing.assert_close(
            state["pretrained_track_embeddings.weight"][
                state["track_embedding_indices"][idx]
            ],
            vectors[int(item)],
            atol=0,
            rtol=0,
        )
    assert (result / "daa.jsonl").stat().st_size > 0


def test_latest_origin_rejects_targets_inside_the_sequence_before_writing(
    tmp_path, capsys
):
    from pinnerformer.experiment import main

    result = tmp_path / "run"
    with pytest.raises(SystemExit):
        main(
            [
                "--dataset",
                str(ROOT / "configs/yambda-50m.json"),
                "--output",
                str(result),
                "--objectives",
                "dla_time",
                "--sequence-origin",
                "latest",
            ]
        )
    assert "Local targets" in capsys.readouterr().err
    assert not result.exists()

import json
import shutil
from pathlib import Path

import polars as pl
import pytest
import torch

from pinnerformer.experiment import main
from pinnerformer.prepared import read_snapshot

ROOT = Path(__file__).resolve().parents[1]


def test_all_event_types_receive_training_gradients(tmp_path, yambda_data, monkeypatch):
    from pinnerformer import experiment

    name = "yambda-50m"
    config = tmp_path / "configs" / f"{name}.json"
    config.parent.mkdir()
    shutil.copy(ROOT / "configs" / config.name, config)
    listens = pl.read_parquet(yambda_data / "yambda-50m.parquet")
    for i, event in enumerate(
        ["listens", "likes", "dislikes", "unlikes", "undislikes"]
    ):
        dest = tmp_path / "data/raw/yambda/50m" / event
        dest.mkdir(parents=True)
        frame = listens.filter(pl.col("timestamp") // (2 * 86400) % 5 == i)
        if event != "listens":
            frame = frame.select("uid", "item_id", "timestamp", "is_organic")
        frame.write_parquet(dest / f"{event}.parquet")

    original_fit = experiment.fit

    def check_updates(model, *args, **kwargs):
        weights = model.event_type_embeddings.weight
        before = weights.detach().clone()
        result = original_fit(model, *args, **kwargs)
        changed = (weights.detach() != before).any(dim=1).tolist()
        assert changed == [False, True, True, True, True, True]
        return result

    monkeypatch.setattr(experiment, "fit", check_updates)
    output = tmp_path / "run"
    main(
        [
            "--dataset",
            str(config),
            "--output",
            str(output),
            "--training-config",
            str(ROOT / "configs/pinnerformer.json"),
            "--no-track-embeddings",
            "--width",
            "16",
            "--retrieval-dim",
            "8",
            "--num-layers",
            "1",
            "--length",
            "16",
            "--negatives",
            "16",
            "--inbatch-negatives",
            "8",
            "--cms-table-size",
            "128",
            "--weight-decay",
            "0",
            "--threads",
            "1",
        ]
    )
    manifests = json.loads((output / name / "checkpoints.json").read_text())
    state = torch.load(output / name / manifests["daa"], weights_only=True)
    assert state["event_type_embeddings.weight"].shape == (6, 16)


def test_prepared_yambda_split_supports_all_representation_choices(
    tmp_path, monkeypatch, yambda_data, small_profile
):
    monkeypatch.chdir(tmp_path)
    config = Path("configs/yambda-50m.json")
    config.parent.mkdir()
    shutil.copy(ROOT / config, config)
    for kind in ("likes", "dislikes", "unlikes", "undislikes"):
        directory = Path("data/raw/yambda/50m") / kind
        directory.mkdir(parents=True)
        pl.DataFrame(
            schema={"uid": pl.UInt32, "item_id": pl.UInt32, "timestamp": pl.UInt32}
        ).write_parquet(directory / f"{kind}.parquet")
    raw = Path("data/raw/yambda")
    listens = raw / "50m/listens"
    listens.mkdir(parents=True)
    shutil.copy(yambda_data / "yambda-50m.parquet", listens / "part.parquet")
    settings = [
        "--training-config",
        str(small_profile),
        "--threads",
        "1",
        "--length",
        "8",
        "--num-buckets",
        "2",
    ]
    main(
        [
            "--dataset",
            str(config),
            "--prepare-only",
            "--output",
            "data/prepared/pilot",
            *settings,
        ]
    )
    prepared = Path("data/prepared/pilot/yambda-50m")
    train = [
        "--prepared",
        str(prepared),
        "--objectives",
        "daa",
        "--anchors-per-row",
        "2",
        "--sample-positions",
        "2",
        "--k",
        "3",
        *settings,
    ]
    with pytest.raises(SystemExit):
        main([*train, "--track-embeddings", "--output", "results/missing"])
    assert not Path("results/missing").exists()

    vectors = raw / "embeddings.parquet"
    pl.DataFrame(
        {"item_id": [0, 1], "vectors": [[1.0, 0.0], [0.0, 1.0]]}
    ).write_parquet(vectors)
    for mode in ["off", "query_tokens", "per_anchor"]:
        for use_pretrained in (False, True):
            output = Path("results") / f"{mode}-{use_pretrained}"
            flag = ["--track-embeddings"] if use_pretrained else []
            main([*train, "--interest-mode", mode, "--output", str(output), *flag])
            dataset = output / "yambda-50m"
            assert json.loads((dataset / "split.json").read_text()) == read_snapshot(
                prepared, "split.json"
            )
            assert (dataset / "track_embeddings.json").exists() == use_pretrained
            if use_pretrained:
                report = json.loads((dataset / "track_embeddings.json").read_text())
                assert Path(report["path"]).resolve() == vectors.resolve()
                assert report["pretrained_tracks"] == 2
            assert (dataset / "daa.interests.json").exists() == (mode != "off")
            checkpoint = json.loads((dataset / "checkpoints.json").read_text())["daa"]
            assert (dataset / checkpoint).is_file()

    manifest = prepared / "preparation.json"
    metadata = json.loads(manifest.read_text())
    del metadata["dataset_config"]
    manifest.write_text(json.dumps(metadata))
    with pytest.raises(SystemExit):
        main([*train, "--output", "results/missing-reference"])
    assert not Path("results/missing-reference").exists()


def test_one_profile_selects_embedding_and_logq_per_objective(
    tmp_path, yambda_data, small_profile, monkeypatch
):
    # Create a checkout so true resolves the shared vector file the same way as the public CLI.
    repo = tmp_path / "checkout"
    marker = repo / "src/pinnerformer/experiment.py"
    marker.parent.mkdir(parents=True)
    marker.touch()
    (repo / "pyproject.toml").touch()
    settings = json.loads(small_profile.read_text())
    settings["variants"] = {
        "aa": {"track_embeddings": False, "logq": False},
        "daa": {"track_embeddings": True, "logq": True, "interest_mode": "per_anchor"},
    }
    small_profile.write_text(json.dumps(settings))
    split = repo / "data/prepared/train"
    common = ["--training-config", str(small_profile), "--threads", "1"]
    main(
        [
            "--dataset",
            str(yambda_data / "yambda-50m.json"),
            "--prepare-only",
            "--output",
            str(split),
            *common,
        ]
    )
    vectors = repo / "data/raw/yambda/embeddings.parquet"
    vectors.parent.mkdir(parents=True)
    pl.DataFrame({"item_id": range(100), "vectors": [[1.0, 2.0]] * 100}).write_parquet(
        vectors
    )
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    for objective in settings["variants"]:
        output = repo / "models" / objective
        main(
            [
                "--prepared",
                str(split / "yambda-50m"),
                "--output",
                str(output),
                "--objectives",
                objective,
                *common,
            ]
        )
        report = tmp_path / "state/beyond-recency/runs" / objective
        run = json.loads((report / "run.json").read_text())
        trained = output / "yambda-50m"
        manifest = json.loads((trained / "model.json").read_text())
        use_vectors = objective == "daa"
        assert run["logq"] is use_vectors
        assert manifest["encoder"]["interest_mode"] == (
            "per_anchor" if use_vectors else "off"
        )
        name = manifest["checkpoints"][objective]
        assert ("_logq-off_" in name) is (not use_vectors)
        state = torch.load(trained / name, weights_only=True)
        assert ("pretrained_track_embeddings.weight" in state) is use_vectors
        assert (report / "yambda-50m/track_embeddings.json").exists() is use_vectors

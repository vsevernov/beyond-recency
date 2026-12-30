import io
import json
import shutil
import zipfile
from pathlib import Path

import polars as pl
import pytest
import torch

from pinnerformer import experiment, pipeline
from pinnerformer.events import read_spec, scan_sources
from pinnerformer.prepared import read_snapshot, read_targets

ROOT = Path(__file__).resolve().parents[1]
START = 1511539200
DAY = 86400


def test_taobao_and_yambda_share_the_event_schema(tmp_path, yambda_data):
    spec = read_spec(ROOT / "configs/taobao.json")
    path = tmp_path / "UserBehavior.csv"
    spec["sources"][0]["path"] = str(path)
    user = "9007199254740993"
    path.write_text(
        f"{user},0007,01,pv,{START - 1}\n"
        + "".join(
            f"{user},0007,01,{action},{START + n}\n"
            for n, action in enumerate(("pv", "fav", "cart", "buy"))
        )
        + f"{user},0007,01,pv,{START + 9 * DAY}\n"
    )
    events = scan_sources(spec).collect()
    assert (
        events.schema
        == scan_sources(read_spec(yambda_data / "yambda-50m.json")).collect_schema()
    )
    assert events.height == 6
    assert events.slice(1, 4).select(
        "user_id", "track_id", "event_type_id", "is_positive"
    ).rows() == [(user, "0007", i + 1, int(i == 3)) for i in range(4)]
    assert (
        events["is_organic"].null_count()
        == events["played_ratio_pct"].null_count()
        == 6
    )


def test_taobao_pipeline(tmp_path, small_profile, monkeypatch):
    root = tmp_path / "project"
    (root / "src/pinnerformer").mkdir(parents=True)
    (root / "src/pinnerformer/experiment.py").touch()
    (root / "pyproject.toml").touch()
    shutil.copytree(ROOT / "configs", root / "configs")
    profile = json.loads(small_profile.read_text())
    profile.update(use_listen_duration=True, test_days=14, horizon_days=28)
    (root / "configs/pinnerformer.json").write_text(json.dumps(profile))
    state = tmp_path / "state"
    monkeypatch.chdir(root)
    monkeypatch.setenv("XDG_STATE_HOME", str(state))
    monkeypatch.setattr(
        pipeline, "download_flat_release", lambda *args: pytest.fail("Yambda download")
    )
    raw = root / "data/raw/taobao/UserBehavior.csv"
    raw.parent.mkdir(parents=True)
    rows = []
    for user in range(30):
        for day in range(9):
            for n, (item, group, action) in enumerate(
                [
                    ("01", "a", "pv"),
                    ("02", "b", "fav"),
                    ("03", "c", "cart"),
                    ("06", "", "pv"),
                    ("04", "a", "buy"),
                    ("05", "b", "buy"),
                ]
            ):
                rows.append(
                    f"{user},{item},{group},{action},{START + day * DAY + 43200 + n}\n"
                )
    # A conflicting category has no group credit. The late item cannot enter the catalog.
    rows.extend([f"0,01,b,pv,{START + 10}\n", f"0,late,z,pv,{START + 7 * DAY}\n"])
    rows.extend([f"0,outside,only-outside,buy,{START - 100}\n"] * 2)
    archive = raw.with_suffix(".csv.zip")
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as packed:
        packed.writestr("release/UserBehavior.csv", "".join(rows))
        packed.writestr("../unrelated.txt", "ignored")

    def run(stage):
        experiment.main(
            ["run", "taobao", "--stage", stage, "--objective", "daa", "--device", "cpu"]
        )

    with pytest.raises(SystemExit):
        experiment.main(
            [
                "--dataset",
                str(root / "configs/taobao.json"),
                "--track-embeddings",
                "--output",
                str(tmp_path / "wrong-vectors"),
            ]
        )
    run("data")
    assert raw.read_text() == "".join(rows)
    assert not (raw.parent.parent / "unrelated.txt").exists()
    prepared = root / "data/prepared/taobao/len64-buckets3"
    table = pl.read_parquet(prepared / "events.parquet")
    assert table.height == len(rows)
    assert table.filter(pl.col("category_id") == "only-outside").height == 2
    assert set(table["event_type"]) == {"pv", "fav", "cart", "buy"}
    assert table["surface"].null_count() == table.height
    assert set(table["dataset"]) == {"taobao"}
    assert read_snapshot(prepared, "catalog_groups.json") == {
        "02": "b",
        "03": "c",
        "04": "a",
        "05": "b",
    }
    group_vocab = read_snapshot(prepared, "feature_vocab.json")["track_group"]
    assert group_vocab == ["a", "b", "c"]
    histories = pl.read_parquet(prepared / "evaluation-shards/*/input.parquet")
    catalog = read_snapshot(prepared, "catalog.json")
    assert {"late", "outside"}.isdisjoint(catalog)
    for item, index in (("02", 2), ("03", 3), ("04", 1), ("05", 2), ("06", 0)):
        observed = histories.filter(pl.col("track_index") == catalog.index(item) + 1)
        assert observed["track_group_index"].unique().to_list() == [index]
    assert histories["is_organic"].unique().to_list() == [-1]
    for bucket in (prepared / "evaluation-shards").iterdir():
        assert all(
            set(targets["all"]) == {"04", "05"}
            for _, _, targets in read_targets(bucket)
        )
    saved = (prepared / "preparation.json").read_bytes()
    with raw.open("a") as f:
        f.write(f"1,99,a,unknown,{START}\n")
    with pytest.raises(SystemExit):
        run("data")
    assert (prepared / "preparation.json").read_bytes() == saved
    raw.rename(tmp_path / "offline.csv")
    run("train")
    (checkpoint,) = (root / "models").rglob("*.pt")
    group_weights = torch.load(checkpoint, map_location="cpu", weights_only=True)[
        "track_group_embeddings.weight"
    ]
    assert group_weights.shape[0] == 1 + len(group_vocab)
    assert group_weights[0].count_nonzero() == 0
    assert group_weights[1:].count_nonzero() > 0
    run("inference")
    assert len(list(state.rglob("inference/users/*.parquet"))) >= 1
    run("study")
    reports = sorted(state.rglob("category_comparison.json"))
    assert len(reports) == 2
    for report in reports:
        metrics = json.loads(report.read_text())["metrics"]
        assert metrics["subtopic_recall"]["users"] == 3
    run("study-report")


def test_optional_surface_from_source_to_export(
    tmp_path, small_profile, yambda_data, monkeypatch
):
    root = tmp_path / "checkout"
    (root / "src/pinnerformer").mkdir(parents=True)
    (root / "src/pinnerformer/experiment.py").touch()
    (root / "pyproject.toml").touch()
    configs = root / "configs"
    configs.mkdir()
    monkeypatch.chdir(root)
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    config = configs / "yambda-50m.json"
    spec = json.loads((yambda_data / config.name).read_text())
    spec["surface_column"] = "screen"
    spec["groups"] = {"event_column": "optional_category", "as_feature": True}
    monkeypatch.setattr(pipeline, "download_flat_release", lambda *args: None)
    raw = yambda_data / spec["sources"][0]["path"]
    events = pl.read_parquet(raw).with_columns(
        pl.when(pl.col("timestamp") >= 84 * DAY)
        .then(pl.lit("future surface"))
        .when(pl.col("timestamp") % (4 * DAY) == 0)
        .then(pl.lit("search"))
        .when(pl.col("uid") % 2 == 0)
        .then(pl.lit("home"))
        .otherwise(None)
        .alias("screen"),
        (pl.col("uid") + 2**53).alias("session"),
    )
    events.write_parquet(raw)
    spec["sources"][0]["path"] = str(raw)
    config.write_text(json.dumps(spec))
    profile = json.loads(small_profile.read_text())
    profile["user_fraction"] = 0.8
    (configs / "pinnerformer.json").write_text(json.dumps(profile))
    stages = ["run", "50m", "--device", "cpu", "--objective", "daa"]
    experiment.main([*stages, "--stage", "data"])
    (prepared,) = (root / "data/prepared").rglob("preparation.json")
    table = pl.read_parquet(prepared.parent / "events.parquet")
    assert table.height == events.height
    assert table["category_id"].is_null().all()
    assert (
        table.select("surface", "source__session").rows()
        == events.select("screen", "session").rows()
    )
    assert read_snapshot(prepared.parent, "feature_vocab.json")["surface"] == [
        "home",
        "search",
    ]

    # Observe the real optimizer update and the inputs used again after checkpoint reload.
    weights = []
    indices = set()
    original = experiment.PinnerFormer.get_users_embeddings

    def capture(self, *args, **kwargs):
        weights.append(self.surface_embeddings.weight.detach().clone())
        indices.update(kwargs["surface_indices"].unique().tolist())
        return original(self, *args, **kwargs)

    monkeypatch.setattr(experiment.PinnerFormer, "get_users_embeddings", capture)
    experiment.main([*stages, "--stage", "train"])
    assert indices == {0, 1, 2}
    assert not torch.equal(weights[0][1:], weights[-1][1:])
    assert weights[-1][0].count_nonzero() == 0
    trained = weights[-1]
    weights.clear()
    experiment.main([*stages, "--stage", "inference"])
    assert weights and torch.equal(weights[-1], trained)


def test_broken_taobao_archive_can_be_replaced(tmp_path):
    raw = tmp_path / "UserBehavior.csv"
    archive = raw.with_suffix(".csv.zip")
    archive.write_bytes(b"unfinished download")
    with pytest.raises(ValueError, match="UserBehavior.csv.zip"):
        pipeline.ensure_taobao_csv(raw)
    assert not raw.exists()
    with zipfile.ZipFile(archive, "w") as packed:
        packed.writestr("labels.csv", "other dataset")
    with pytest.raises(ValueError, match="UserBehavior.csv"):
        pipeline.ensure_taobao_csv(raw)
    assert list(tmp_path.iterdir()) == [archive]
    raw.write_text("existing local data")
    pipeline.ensure_taobao_csv(raw)
    assert raw.read_text() == "existing local data"


@pytest.mark.parametrize("known_size", [False, True])
def test_kaggle_download_is_retryable(tmp_path, monkeypatch, capsys, known_size):
    raw = tmp_path / "UserBehavior.csv"
    archive = io.BytesIO()
    line = b"1,2268318,2520377,pv,1511544070\n"
    with zipfile.ZipFile(archive, "w") as packed:
        packed.writestr(raw.name, line)
    responses = iter([b"incomplete ZIP", archive.getvalue()])

    def download(request, *, timeout):
        assert (
            request.full_url
            == "https://api.kaggle.com/v1/datasets.DatasetApiService/DownloadDataset"
        )
        assert request.get_method() == "POST"
        assert request.get_header("Content-type") == "application/json"
        assert json.loads(request.data) == {
            "ownerSlug": "marwa80",
            "datasetSlug": "userbehavior",
            "datasetVersionNumber": 1,
        }
        assert timeout > 0
        data = next(responses)
        response = io.BytesIO(data)
        response.headers = {"Content-Length": str(len(data))} if known_size else {}
        return response

    monkeypatch.setattr(pipeline, "urlopen", download, raising=False)
    with pytest.raises(ValueError, match="incomplete ZIP"):
        pipeline.ensure_taobao_csv(raw)
    assert not list(tmp_path.iterdir())
    pipeline.ensure_taobao_csv(raw)
    output = capsys.readouterr().out
    assert "Downloading archive:" in output
    assert "Extracting UserBehavior.csv:" in output
    download_lines = [
        line for line in output.splitlines() if line.startswith("Downloading archive:")
    ]
    assert ("100%" in download_lines[-1]) == known_size
    assert raw.read_bytes() == line
    pipeline.ensure_taobao_csv(raw)


def test_interrupt_during_download_reports_partial_progress_and_cleans_up(
    tmp_path, monkeypatch, capsys
):
    class InterruptedDownload(io.BytesIO):
        def __init__(self):
            super().__init__(bytes(1024 * 1024))
            self.headers = {"Content-Length": str(4 * 1024 * 1024)}

        def read(self, size):
            if self.tell():
                raise KeyboardInterrupt
            return super().read(size)

    ticks = iter([0, 6])
    monkeypatch.setattr(pipeline, "monotonic", lambda: next(ticks))
    monkeypatch.setattr(pipeline, "urlopen", lambda *a, **kw: InterruptedDownload())
    with pytest.raises(KeyboardInterrupt):
        pipeline.ensure_taobao_csv(tmp_path / "UserBehavior.csv")
    assert "Downloading archive: 1.0 MiB of 4.0 MiB (25%)" in capsys.readouterr().out
    assert not list(tmp_path.iterdir())

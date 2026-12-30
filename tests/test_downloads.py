from pathlib import Path

import polars as pl
import pytest

from pinnerformer import download_yambda
from pinnerformer.datasets import PinnerFormerTrainDataset
from pinnerformer.evaluation import evaluation_frames, model_columns
from pinnerformer.events import read_spec, scan_sources

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("size", ["50m", "500m"])
def test_full_release_history_and_targets(tmp_path, monkeypatch, size):
    tables = ["listens", "likes", "dislikes", "unlikes", "undislikes", "multi_event"]
    paths = [f"flat/{size}/{table}.parquet" for table in tables]
    root = tmp_path / "data/raw/yambda" / size
    info = {
        "sha": "fixed",
        "siblings": [
            {"rfilename": path}
            for path in [
                *paths,
                "flat/5b/likes.parquet",
                "sequential/50m/listens.parquet",
            ]
        ],
    }
    monkeypatch.setattr(download_yambda, "repository_info", lambda: info)
    requested = []

    def fetch(revision, path, destination):
        assert revision == "fixed"
        requested.append(str(path))
        i = tables.index(path.stem) + 1
        if path.stem == "dislikes" and requested.count(str(path)) == 1:
            destination.write_bytes(b"partial")
            raise OSError("interrupted")
        data = {"uid": [1, 1], "timestamp": [i, i + 10], "item_id": [i, i + 10]}
        if path.stem == "listens":
            data.update(played_ratio_pct=[5, 5], track_length_seconds=[60, 60])
        pl.DataFrame(data).write_parquet(destination)

    monkeypatch.setattr(download_yambda, "fetch", fetch)
    with pytest.raises(OSError, match="interrupted"):
        download_yambda.download_flat_release(size, root)
    assert not list((root / "dislikes").iterdir())
    download_yambda.download_flat_release(size, root)
    download_yambda.download_flat_release(size, root)
    assert sorted(requested) == sorted([*paths, f"flat/{size}/dislikes.parquet"])

    config = Path(f"configs/yambda-{size}.json")
    target = tmp_path / config
    target.parent.mkdir()
    target.write_bytes((ROOT / config).read_bytes())
    events = scan_sources(read_spec(target)).with_columns(pl.lit(1).alias("user_index"))
    assert events.select(pl.len()).collect().item() == 10
    tracks = events.select(
        "track_id", pl.col("track_id").cast(pl.Int32).alias("track_index")
    ).collect()
    vocab = {"track_group": [], "is_organic": []}
    history, truth = evaluation_frames(events, tracks, 10, 1, vocab)
    assert history.sort("timestamp")["event_type_id"].to_list() == [1, 2, 3, 4, 5]
    assert set(truth["targets"][0]) == {"11", "12"}
    indexed = model_columns(events.join(tracks.lazy(), on="track_id"), vocab).collect()
    for mode in ("aa", "daa"):
        dataset = PinnerFormerTrainDataset(
            indexed,
            observed_until=30 * 86400,
            max_seq_len=5,
            mode=mode,
            deterministic=True,
        )
        dataset.cutoffs_list[0] = [4]
        row = dataset[0]
        assert row["event_type_ids"].tolist() == [[1, 2, 3, 4, 5]]
        labels = set(row["targets"][row["targets_mask"]].tolist())
        if mode == "aa":
            assert labels == {11, 12}
        else:
            assert labels and labels <= {11, 12}

    likes = root / "likes/likes.parquet"
    old = pl.DataFrame({"uid": [42], "item_id": [1], "timestamp": [1]})
    old.write_parquet(likes)

    def bad_fetch(revision, path, destination):
        pl.DataFrame({"uid": [42]}).write_parquet(destination)

    monkeypatch.setattr(download_yambda, "fetch", bad_fetch)
    with pytest.raises(ValueError, match="missing columns"):
        download_yambda.download_flat_release(size, root, refresh=True)
    assert pl.read_parquet(likes).equals(old)
    monkeypatch.setattr(download_yambda, "fetch", fetch)
    download_yambda.download_flat_release(size, root, refresh=True)
    assert pl.read_parquet(likes)["uid"].to_list() == [1, 1]


@pytest.mark.parametrize("size", ["50m", "500m"])
def test_downloader_and_configs_share_the_same_raw_root(size, monkeypatch):
    monkeypatch.chdir(ROOT / "docs")
    monkeypatch.setattr("sys.argv", ["download-yambda", "--size", size])
    calls = []
    monkeypatch.setattr(
        download_yambda,
        "download_flat_release",
        lambda *args, **kwargs: calls.append(args),
    )
    download_yambda.main()
    spec = read_spec(ROOT / "configs" / f"yambda-{size}.json")
    assert calls == [(size, Path(spec["sources"][0]["path"]).resolve().parents[1])]


def test_optional_embedding_download_is_validated_and_reusable(tmp_path, monkeypatch):
    entry = {"rfilename": "embeddings/item_embeddings.parquet"}
    info = {"sha": "fixed", "siblings": [entry]}
    monkeypatch.setattr(download_yambda, "repository_info", lambda: info)
    requested = []

    def fetch(revision, path, destination):
        requested.append((revision, path))
        table = {"item_id": [21]}
        if len(requested) == 2:
            table["vector"] = [[0.5, -1.0]]
        pl.DataFrame(table).write_parquet(destination)

    monkeypatch.setattr(download_yambda, "fetch", fetch)
    with pytest.raises(ValueError, match="vector_column"):
        download_yambda.download_embeddings(tmp_path)
    assert list(tmp_path.iterdir()) == []
    download_yambda.download_embeddings(tmp_path)
    download_yambda.download_embeddings(tmp_path)
    assert requested == [("fixed", entry["rfilename"])] * 2
    assert pl.read_parquet(tmp_path / "embeddings.parquet").rows() == [
        (21, [0.5, -1.0])
    ]


def test_yambda_embedding_pair_download_and_selection(tmp_path, monkeypatch):
    info = {"sha": "fixed", "siblings": [{"rfilename": "embeddings.parquet"}]}
    monkeypatch.setattr(download_yambda, "repository_info", lambda: info)
    table = pl.DataFrame(
        {"item_id": [21], "embed": [[3.0, 4.0]], "normalized_embed": [[0.6, 0.8]]}
    )
    monkeypatch.setattr(
        download_yambda, "fetch", lambda revision, path, dest: table.write_parquet(dest)
    )
    download_yambda.download_embeddings(tmp_path)
    path = tmp_path / "embeddings.parquet"
    assert pl.read_parquet(path).equals(table)
    for column, expected in ((None, "normalized_embed"), ("embed", "embed")):
        source, selected = download_yambda.scan_track_embeddings(
            {"path": str(path), "id_column": "item_id", "vector_column": column}
        )
        assert selected == expected
        assert source.collect().rows() == [("21", table[expected].to_list()[0])]

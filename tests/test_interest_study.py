import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import polars as pl
import pytest

from pinnerformer import artists, download_yambda
from pinnerformer.compare import compare

ROOT = Path(__file__).resolve().parents[1]


def test_artist_file_and_collaborations(tmp_path, monkeypatch):
    path = "metadata/item_to_artist.parquet"
    monkeypatch.setattr(
        download_yambda,
        "repository_info",
        lambda: {"sha": "fixed", "siblings": [{"rfilename": path}]},
    )

    def fetch(revision, filename, destination):
        assert (revision, filename) == ("fixed", path)
        pl.DataFrame(
            {
                "item_id": [1, 1, 2, 3, 4, 5],
                "artist_ids": [[1], [1], [2], [1, 2], [], [42]],
            }
        ).write_parquet(destination)

    monkeypatch.setattr(download_yambda, "fetch", fetch)
    result = artists.artist_file(tmp_path)
    monkeypatch.setattr(
        download_yambda, "repository_info", lambda: pytest.fail("Offline file reused")
    )
    assert artists.artist_file(tmp_path) == result
    mapping, coverage = artists.catalog_artists(result, ["1", "2", "3", "4", "99"])
    assert mapping == {"1": "1", "2": "2"}
    assert coverage == {
        "catalog_tracks": 5,
        "multi_artist_tracks": 1,
        "unmapped_tracks": 2,
        "mapped_tracks": 2,
    }


def test_new_artist_requires_a_future_hit_at_same_k(tmp_path):
    groups = {"a1": "A", "a2": "A", "b": "B", "wrong": "B"}

    def save(name, rankings):
        directory = tmp_path / name
        directory.mkdir()
        (directory / "catalog.json").write_text(json.dumps(list(groups)))
        truths = [["a1", "a2", "b"], ["a1", "b"], ["a1"]]
        rows = [
            {
                "user": str(i),
                "ranking": ranking,
                "targets": {"all": truth, "recent": [], "returning": []},
            }
            for i, (ranking, truth) in enumerate(zip(rankings, truths))
        ]
        (directory / "daa.jsonl").write_text("\n".join(map(json.dumps, rows)))
        return directory

    baseline = save("single", [["a1", "a2"], ["a1", "b"], ["a1", "wrong"]])
    multi = save("multi", [["a1", "b"], ["a1", "wrong"], ["a1", "b"]])
    result = compare(
        baseline,
        "daa",
        "daa",
        "all",
        2,
        metric="relevant_groups_hit",
        second_dir=multi,
        evaluation_groups=groups,
        summary=True,
    )
    assert result["users"] == 2 and result["evaluated_users"] == 3
    assert result["multi_mean"] == result["single_mean"] == 1.5
    assert result["improved"] == result["worsened"] == 1
    assert result["delta"] == 0 and result["ci95"] == [-1, 1]


def test_make_artist_study(tmp_path, yambda_data, small_profile):
    root = tmp_path / "project"
    (root / "src/pinnerformer").mkdir(parents=True)
    (root / "src/pinnerformer/experiment.py").touch()
    (root / "pyproject.toml").touch()
    shutil.copy(ROOT / "Makefile", root)
    shutil.copytree(ROOT / "bin", root / "bin")
    shutil.copytree(ROOT / "configs", root / "configs")
    settings = json.loads(small_profile.read_text())
    settings.update(anchors_per_row=3, sample_positions=7)
    (root / "configs/pinnerformer.json").write_text(json.dumps(settings))
    raw = root / "data/raw/yambda"
    events = pl.read_parquet(yambda_data / "yambda-50m.parquet")
    # Give every held-out listener two new tracks, present in other users' histories.
    repeated = []
    for (uid,), rows in events.partition_by("uid", as_dict=True).items():
        past = rows.filter(pl.col("timestamp") < 84 * 86400)
        novel = sorted(set(range(24)) - set(past["item_id"]))[:2]
        assert len(novel) == 2
        for track in novel:
            repeated.extend((uid, track, day * 86400, 1, 80, 180) for day in (84, 91))
    events = pl.concat(
        [events, pl.DataFrame(repeated, schema=events.schema, orient="row")]
    )
    for table in download_yambda.FLAT_TABLES:
        directory = raw / "50m" / table
        directory.mkdir(parents=True)
        (events if table == "listens" else events.head(0)).write_parquet(
            directory / f"{table}.parquet"
        )
    tracks = events["item_id"].unique()
    pl.DataFrame({"item_id": tracks, "artist_id": tracks % 7}).write_parquet(
        raw / "item_artists.parquet"
    )
    state = tmp_path / "state"

    def run_make(*goals):
        return subprocess.run(
            ["make", *goals],
            cwd=root,
            env={**os.environ, "XDG_STATE_HOME": str(state), "PYTHON": sys.executable},
            check=False,
            capture_output=True,
            text=True,
        )

    result = run_make("data", "interest-study", "DEVICE=cpu")
    assert result.returncode == 0, result.stdout + result.stderr
    reports = [json.loads(p.read_text()) for p in state.rglob("artist_comparison.json")]
    assert {r["mode"] for r in reports} == {"per_anchor", "query_tokens"}
    assert len(list((root / "models").rglob("*.pt"))) == 3
    for report in reports:
        metric = report["metrics"]["relevant_groups_hit"]
        assert metric["users"] == report["eligible_users"] > 0
        assert metric["multi_mean"] - metric["single_mean"] == pytest.approx(
            metric["delta"]
        )
        assert report["k"] == 20 and report["sample_positions"] == 3

    discovery_paths = sorted(state.rglob("discovery_comparison.json"))
    assert len(discovery_paths) == 2
    for path in discovery_paths:
        report = json.loads(path.read_text())
        cohort = report["cohort"]
        assert report["listeners_per_1000"]["users"] == cohort["active_listeners"] > 0
        assert cohort["users_with_reachable_target"] == cohort["active_listeners"]
        assert set(report["quality"]) == {"ndcg", "next_hit"}
        assert report["quality"]["ndcg"]["users"] == cohort["evaluated_users"]
        assert (
            report["two_exclusive_slots"]["eligible_users"]
            == cohort["users_with_target"]
        )
    expected = {path: path.read_bytes() for path in discovery_paths}
    model_times = {
        path: path.stat().st_mtime_ns for path in (root / "models").rglob("*.pt")
    }
    for path in expected:
        path.unlink()
    (raw / "item_artists.parquet").unlink()
    result = run_make("interest-report")
    assert result.returncode == 0, result.stdout + result.stderr
    assert all(path.read_bytes() == content for path, content in expected.items())
    assert all(path.stat().st_mtime_ns == stamp for path, stamp in model_times.items())

    # A report-only run must reject incomparable saved runs before publishing.
    run_path = discovery_paths[-1].parent.parent / "run.json"
    config = json.loads(run_path.read_text())
    config["lr"] *= 2
    run_path.write_text(json.dumps(config))
    result = run_make("interest-report")
    assert result.returncode != 0 and "same study settings" in result.stderr
    assert all(path.read_bytes() == content for path, content in expected.items())


def test_missing_artist_metadata_is_optional(tmp_path, monkeypatch, caplog):
    from pinnerformer import interest_study

    def unavailable(_):
        raise ValueError("No metadata")

    monkeypatch.setattr(interest_study, "artist_file", unavailable)
    assert interest_study.artist_cohort(tmp_path, tmp_path, ["a", "b"]) is None
    assert "Skipping optional artist comparison" in caplog.text

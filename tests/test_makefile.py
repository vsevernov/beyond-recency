import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import polars as pl

from pinnerformer.download_yambda import FLAT_TABLES

ROOT = Path(__file__).resolve().parents[1]


def test_make_stages_offline(tmp_path, yambda_data, small_profile):
    root = tmp_path / "project"
    (root / "src/pinnerformer").mkdir(parents=True)
    (root / "src/pinnerformer/experiment.py").touch()
    (root / "pyproject.toml").touch()
    shutil.copy(ROOT / "Makefile", root)
    shutil.copytree(ROOT / "bin", root / "bin")
    shutil.copytree(ROOT / "configs", root / "configs")
    profile = json.loads(small_profile.read_text())
    profile["variants"] = {
        "aa": {"track_embeddings": True, "interest_mode": "query_tokens"},
        "daa": {},
        "dla_time": {},
        "dla_pos": {"interest_mode": "per_anchor"},
    }
    config = root / "configs/pinnerformer.json"
    config.write_text(json.dumps(profile))
    state = tmp_path / "state"
    env = {**os.environ, "PYTHON": sys.executable, "XDG_STATE_HOME": str(state)}

    def make(*targets, success=True):
        result = subprocess.run(
            ["make", *targets, "DEVICE=cpu"],
            check=False,
            cwd=root,
            env=env,
            text=True,
            capture_output=True,
        )
        assert (result.returncode == 0) == success, result.stdout + result.stderr
        return result.stderr

    assert "make data" in make("train", success=False)
    assert "make train" in make("inference", success=False)
    assert not (root / "data").exists()
    raw = root / "data/raw/yambda"
    data = pl.read_parquet(yambda_data / "yambda-50m.parquet")
    for table in FLAT_TABLES:
        dest = raw / "50m" / table
        dest.mkdir(parents=True)
        (data if table == "listens" else data.head(0)).write_parquet(
            dest / f"{table}.parquet"
        )
    pl.DataFrame({"item_id": [0, 1], "vector": [[1.0, 0.0], [0.0, 1.0]]}).write_parquet(
        raw / "embeddings.parquet"
    )
    make("data")
    assert (root / "data/prepared/yambda-50m/len64-buckets3/preparation.json").is_file()
    assert not (root / "models").exists()
    (raw / "50m").rename(tmp_path / "raw-events")
    make("train")
    runs = sorted(state.rglob("run.json"))
    assert len(runs) == 4
    assert not list(state.rglob("inference"))
    config.unlink()
    (raw / "embeddings.parquet").unlink()

    report = runs[0].parent
    prepared = Path(json.loads(runs[0].read_text())["prepared"])
    history = next(prepared.rglob("input.parquet"))
    history.rename(tmp_path / "history")
    assert make("inference", f"OBJECTIVE={report.name.split('__')[0]}", success=False)
    assert not (report / "inference").exists()
    (tmp_path / "history").rename(history)
    make("inference")
    for run in runs:
        objective = json.loads(run.read_text())["objectives"][0]
        out = run.parent / "inference"
        items = pl.read_parquet(out / "items/*.parquet")
        users = pl.read_parquet(out / "users/*.parquet")
        catalog = (
            pl.read_parquet(prepared / "vocabulary.parquet")
            .sort("track_index")["track_id"]
            .to_list()
        )
        assert items["item_id"].to_list() == catalog
        with (run.parent / "yambda-50m" / f"{objective}.jsonl").open() as stream:
            expected = {row["user"]: row["ranking"] for row in map(json.loads, stream)}
        assert sorted(users["user_id"]) == sorted(expected)
        vectors = users["embeddings"].to_numpy()
        assert vectors.shape[1] == (4 if objective in ("aa", "dla_pos") else 1)
        np.testing.assert_allclose(np.linalg.norm(vectors, axis=-1), 1, atol=1e-5)
        scores = (vectors @ items["embedding"].to_numpy().T).max(axis=1)
        # Compare with the exact top-k written by the original in-memory model.
        for user, row in zip(users["user_id"], scores):
            chosen = [catalog.index(item) for item in expected[user]]
            np.testing.assert_allclose(
                row[chosen], np.sort(row)[::-1][: len(chosen)], atol=1e-6
            )
    run_id = report.name
    output = next((report / "inference/items").iterdir())
    modified = output.stat().st_mtime_ns
    make("inference", f"MODEL={run_id}")
    assert output.stat().st_mtime_ns == modified
    assert "run-id" in make("inference", "RUN_ID=../elsewhere", success=False)

    (tmp_path / "raw-events").rename(raw / "50m")
    config.write_text(json.dumps(profile))
    daa_report = next(
        path.parent for path in runs if path.parent.name.startswith("daa__")
    )
    (daa_report / "inference/stale").touch()
    make("run", "OBJECTIVE=daa")
    assert not (daa_report / "inference/stale").exists()
    assert len(list(state.rglob("run.json"))) == 4
    assert len(list(state.rglob("inference"))) == 4

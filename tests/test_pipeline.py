import json
import shutil
from pathlib import Path

import polars as pl
import pytest

from pinnerformer import download_yambda, experiment

ROOT = Path(__file__).resolve().parents[1]


def test_reader_command(tmp_path, yambda_data, small_profile, monkeypatch):
    root = tmp_path / "checkout"
    (root / "src/pinnerformer").mkdir(parents=True)
    (root / "src/pinnerformer/experiment.py").touch()
    (root / "pyproject.toml").touch()
    configs = root / "configs"
    configs.mkdir()
    shutil.copy(ROOT / "configs/yambda-50m.json", configs)
    profile = json.loads(small_profile.read_text())
    profile["variants"] = {
        "aa": {"track_embeddings": True},
        "daa": {"logq": True},
        "dla_time": {},
        "dla_pos": {"width": 0},
    }
    config = configs / "pinnerformer.json"
    config.write_text(json.dumps(profile))
    monkeypatch.chdir(root)
    state = tmp_path / "state"
    monkeypatch.setenv("XDG_STATE_HOME", str(state))
    monkeypatch.setattr(
        download_yambda,
        "repository_info",
        lambda: pytest.fail("Unexpected network access"),
    )
    with pytest.raises(SystemExit):
        experiment.main(["run"])
    assert not (root / "data").exists()

    profile["variants"]["dla_pos"] = {"interest_mode": "per_anchor"}
    config.write_text(json.dumps(profile))
    raw = root / "data/raw/yambda"
    listens = pl.read_parquet(yambda_data / "yambda-50m.parquet")
    for table in download_yambda.FLAT_TABLES:
        directory = raw / "50m" / table
        directory.mkdir(parents=True)
        (listens if table == "listens" else listens.head(0)).write_parquet(
            directory / f"{table}.parquet"
        )
    pl.DataFrame({"item_id": [1], "vector": [[0.5, 0.5]]}).write_parquet(
        raw / "embeddings.parquet"
    )

    for _ in range(2):
        experiment.main(["run", "--device", "cpu"])
        manifests = list((root / "data/prepared").rglob("preparation.json"))
        assert manifests == [
            root / "data/prepared/yambda-50m/len64-buckets3/preparation.json"
        ]
        assert len(list((root / "models").rglob("*.pt"))) == 4
        runs = list(state.rglob("run.json"))
        assert len(runs) == 4
        for path in runs:
            options = json.loads(path.read_text())
            (objective,) = options["objectives"]
            assert Path(options["prepared"]) == manifests[0].parent
            assert path.parent.name.startswith(objective + "__len64-")
            assert options["logq"] == (objective == "daa")
            assert bool(options["track_embeddings"]) == (objective == "aa")
            assert (options["interest_mode"] == "per_anchor") == (
                objective == "dla_pos"
            )

    profile["prepared_dir"] = "data/prepared/study"
    profile["length"] = 32
    config.write_text(json.dumps(profile))
    experiment.main(["run", "--device", "cpu"])
    assert len(list((root / "data/prepared").rglob("preparation.json"))) == 2

    # Editing a split setting omitted from its name replaces the existing split.
    profile["min_history"] = 6
    config.write_text(json.dumps(profile))
    experiment.main(["run", "--stage", "data"])
    manifests = list((root / "data/prepared").rglob("preparation.json"))
    assert len(manifests) == 2
    current = root / "data/prepared/study/yambda-50m/len32-buckets3/preparation.json"
    assert json.loads(current.read_text())["min_history"] == 6

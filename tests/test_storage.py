import json

import pytest
import torch

from pinnerformer import experiment, storage
from pinnerformer.compare import compare
from pinnerformer.model import PinnerFormer


def test_local_models_external_reports_and_frozen_preparation(
    tmp_path, yambda_data, monkeypatch, small_profile
):
    repo = tmp_path / "checkout"
    report_root = tmp_path / "state"
    (repo / "configs").mkdir(parents=True)
    # Give the simulated checkout the same discovery markers as a real install.
    (repo / "src/pinnerformer").mkdir(parents=True)
    (repo / "src/pinnerformer/experiment.py").touch()
    (repo / "pyproject.toml").touch()
    monkeypatch.chdir(repo)
    monkeypatch.setenv("XDG_STATE_HOME", str(report_root))
    source = yambda_data / "yambda-50m.json"
    spec = json.loads(source.read_text())
    spec["sources"][0]["path"] = str(yambda_data / "yambda-50m.parquet")
    config = repo / "configs/music.json"
    config.write_text(json.dumps(spec))
    original = config.read_bytes()
    profile = small_profile
    flags = ["--training-config", str(profile), "--threads", "1", "--objectives", "daa"]
    prepare = repo / "data/prepared/pilot"
    experiment.main(
        ["--dataset", str(config), "--prepare-only", "--output", str(prepare), *flags]
    )
    data = prepare / "yambda-50m"
    assert not (prepare / "run.json").exists()
    assert not (data / "dataset.json").exists()
    assert (
        json.loads((data / "preparation.json").read_text())["dataset_config"]["path"]
        == "configs/music.json"
    )
    output = repo / "models/pilot"
    train = ["--prepared", str(data), "--output", str(output), *flags]
    config.write_bytes(original + b" ")
    with pytest.raises(SystemExit):
        experiment.main(train)
    assert not output.exists() and not report_root.exists()
    config.write_bytes(original)
    experiment.main(train)
    assert config.read_bytes() == original
    model_dir = output / "yambda-50m"
    meta = json.loads((model_dir / "model.json").read_text())
    checkpoint = meta["checkpoints"]["daa"]
    assert {p.name for p in model_dir.iterdir()} == {
        "model.json",
        "feature_vocab.json",
        "catalog.json",
        checkpoint,
    }
    catalog = json.loads((model_dir / "catalog.json").read_text())
    features = json.loads((model_dir / "feature_vocab.json").read_text())
    model = PinnerFormer(
        len(catalog),
        len(meta["events"]),
        **meta["encoder"],
        num_track_groups=len(features["track_group"]),
        organic_values=features["is_organic"],
    )
    model.load_state_dict(
        torch.load(model_dir / checkpoint, weights_only=True), strict=True
    )
    reports = report_root / "beyond-recency/runs/pilot/yambda-50m"
    assert (reports / "daa.scalars.csv").is_file()
    assert compare(reports, "daa", "daa", "all", 10)["delta"] == 0
    with pytest.raises(SystemExit):
        experiment.main(train)


def test_forbidden_outputs_and_failed_publication(tmp_path, monkeypatch):
    root = tmp_path / "checkout"
    with pytest.raises(ValueError, match="outside"):
        storage.destinations(root / "results/old", False, root)
    with pytest.raises(ValueError, match="outside"):
        storage.destinations(root / "models/split", True, root)
    monkeypatch.setenv("XDG_STATE_HOME", str(root / "logs"))
    with pytest.raises(ValueError, match="outside"):
        storage.destinations(root / "models/run", False, root)
    staged, reports, model = (
        tmp_path / "staged",
        tmp_path / "report",
        root / "models/run",
    )
    staged.mkdir()
    model.mkdir(parents=True)
    (model / "user-file").write_text("keep")
    with pytest.raises(OSError):
        storage.publish_run(staged, reports, model, {}, [])
    assert not reports.exists() and staged.exists()
    assert (model / "user-file").read_text() == "keep"


def test_failed_replacement_restores_both_outputs(tmp_path):
    old_reports = tmp_path / "reports"
    old_model = tmp_path / "model"
    new_reports = tmp_path / "new-reports"
    for directory in (old_reports, old_model, new_reports):
        directory.mkdir()
        (directory / "version").write_text(directory.name)
    with pytest.raises(FileNotFoundError):
        storage.publish_directories(
            [(new_reports, old_reports), (tmp_path / "missing-bundle", old_model)],
            replace=True,
        )
    for directory in (old_reports, old_model, new_reports):
        assert (directory / "version").read_text() == directory.name

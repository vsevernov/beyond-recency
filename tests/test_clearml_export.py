import json
import sys
from unittest.mock import MagicMock, call

import pytest

from pinnerformer import clearml_export
from pinnerformer.experiment import main as experiment


def test_explicit_export_from_completed_run(
    tmp_path, monkeypatch, capsys, yambda_data, small_profile
):
    data = yambda_data
    output = tmp_path / "run"
    train_args = [
        "--dataset",
        str(data / "yambda-50m.json"),
        "--training-config",
        str(small_profile),
        "--objectives",
        "daa",
        "--output",
        str(output),
        "--device",
        "cpu",
    ]
    experiment(train_args)
    directory = output / "yambda-50m"
    sdk = MagicMock()
    session = MagicMock()
    monkeypatch.setitem(sys.modules, "clearml", sdk)
    monkeypatch.setitem(sys.modules, "clearml.backend_api.session", session)
    host = "http://localhost:8008"
    args = [str(directory), "daa", "--api-host", host]
    session.Session.get_api_server_host.return_value = "https://other.invalid"
    with pytest.raises(SystemExit):
        clearml_export.main(args)
    sdk.Task.create.assert_not_called()

    session.Session.get_api_server_host.return_value = host
    task = sdk.Task.create.return_value
    task.id = "test-task-id"
    clearml_export.main(args)
    assert capsys.readouterr().out.splitlines()[-1] == "test-task-id"
    sdk.Task.create.assert_called_once_with(
        project_name="beyond-recency",
        task_name="yambda-50m / daa / seed 42",
        detect_repository=False,
        add_task_init_call=False,
    )
    params = task.set_parameters_as_dict.call_args.args[0]["experiment"]
    assert params["sample_positions"] == 32 and params["dataset"] == "yambda-50m"
    assert len(params["catalog_sha256"]) == len(params["split_sha256"]) == 64
    assert str(tmp_path) not in json.dumps(params)
    log = task.get_logger.return_value
    scores = dict(c.args for c in log.report_single_value.call_args_list)
    assert scores["users/ndcg"] > 0 and "ndcg@20" in scores
    assert scores["users/ild"] == 0 and "ild@20" not in scores
    assert "recall_returning@20" in scores
    loss = json.loads((directory / "daa.loss.json").read_text())[0]
    history = directory / "daa.scalars.csv"
    points = list(clearml_export.read_scalars(history))
    assert log.report_scalar.call_args_list == [call(**p) for p in points]
    assert [p["value"] for p in points if p["series"] == "train_epoch"] == [loss]
    assert scores["p90_coverage@20"] > 0
    assert task.method_calls[-3:] == [
        call.flush(wait_for_uploads=True),
        call.mark_completed(ignore_errors=False),
        call.close(),
    ]
    assert clearml_export.read_summary(directory, "popularity")[2] == []
    # A live run uses the same series and final scores, one task per objective.
    live = tmp_path / "live"
    live_args = [str(live) if arg == str(output) else arg for arg in train_args]
    live_args += ["--clearml-api-host", host]
    task_type = sdk.Task
    popularity, learned = MagicMock(), MagicMock()
    task_type.create.side_effect = [popularity, learned]
    session.Session.get_api_server_host.return_value = "https://other.invalid"
    with pytest.raises(SystemExit):
        experiment(live_args)
    assert task_type.create.call_count == 1 and not live.exists()
    session.Session.get_api_server_host.return_value = host
    experiment(live_args)
    popularity.get_logger.return_value.report_scalar.assert_not_called()
    assert (
        learned.get_logger.return_value.report_scalar.call_args_list
        == log.report_scalar.call_args_list
    )
    assert (
        dict(
            c.args
            for c in learned.get_logger.return_value.report_single_value.call_args_list
        )
        == scores
    )
    assert (live / "yambda-50m" / "daa.jsonl").read_bytes() == (
        directory / "daa.jsonl"
    ).read_bytes()
    learned.mark_completed.assert_called_once()
    learned.close.assert_called_once()

    with history.open("a") as stream:
        stream.write("loss,train_epoch,2,nan\n")
    with pytest.raises(ValueError, match="Invalid training scalar"):
        clearml_export.main(args)
    assert task_type.create.call_count == 3
    history.unlink()
    with pytest.raises(FileNotFoundError):
        clearml_export.main(args)
    with (directory / "ranking_metrics.csv").open("a") as f:
        f.write("daa,ndcg,20,1,0.5\n")
    with pytest.raises(ValueError, match="Duplicate"):
        clearml_export.main(args)
    assert sdk.Task.create.call_count == 3


def test_export_failure_marks_task_failed_and_closes():
    sdk = MagicMock()
    task = sdk.create.return_value
    task.flush.side_effect = RuntimeError("flush failed")
    with pytest.raises(RuntimeError, match="flush failed"):
        clearml_export.publish(
            sdk,
            "project",
            {"dataset": "test-dataset", "objective": "popularity", "seed": 42, "k": 10},
            {},
        )
    task.mark_completed.assert_not_called()
    task.mark_failed.assert_called_once()
    task.close.assert_called_once()

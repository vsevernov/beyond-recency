"""Export a completed objective to a reader's explicitly selected ClearML server."""

import argparse
import csv
import hashlib
import json
import math
from contextlib import contextmanager
from pathlib import Path
from urllib.parse import urlsplit

from .datasets import TRAIN_MODES
from .interest_metrics import INTEREST_METRICS
from .ranking_metrics import METRICS, RECALL_SLICES
from .settings import DEFAULTS


def experiment_parameters(directory, run, dataset):
    params = {key: run[key] for key in DEFAULTS if key in run}
    params.update(
        {key: run[key] for key in ("seed", "k", "device", "recent", "test_days")}
    )
    params["dataset"] = dataset
    for name in ("catalog", "split"):
        with (directory / f"{name}.json").open("rb") as stream:
            params[f"{name}_sha256"] = hashlib.file_digest(stream, "sha256").hexdigest()

    return params


def read_summary(directory, objective):
    run = json.loads((directory.parent / "run.json").read_text())
    dataset = directory.name
    params = experiment_parameters(directory, run, dataset)
    params["objective"] = objective
    values = {}

    def add_metric(metric, row, column):
        if metric in values or int(row["k"]) != params["k"]:
            raise ValueError("Duplicate metric or inconsistent K in the results")
        users = int(row["users"])
        mean = float(row[column]) if row[column] else None
        if (
            users < 0
            or (users == 0) != (mean is None)
            or (mean is not None and not math.isfinite(mean))
        ):
            raise ValueError(f"Invalid user count or mean for {metric}")
        values[metric] = users, mean

    allowed = set(METRICS)
    if params.get("interest_mode", "off") != "off":
        allowed.update(INTEREST_METRICS)
        allowed.update(
            f"slot_{i + 1}_exclusive_hit" for i in range(params["num_interests"])
        )
    with (directory / "ranking_metrics.csv").open(newline="") as stream:
        for row in csv.DictReader(stream):
            if row["objective"] != objective:
                continue
            metric = row["metric"]
            if metric not in allowed:
                raise ValueError("Unexpected metric in ranking_metrics.csv")
            add_metric(metric, row, "mean")
    if not values:
        raise ValueError(f"No ranking metrics for objective {objective}")

    # Include each slice from the original Recall report.
    with (directory.parent / "metrics.csv").open(newline="") as stream:
        for row in csv.DictReader(stream):
            if (
                row["dataset"] == dataset
                and row["objective"] == objective
                and row["slice"] in RECALL_SLICES
            ):
                add_metric(f"recall_{row['slice']}", row, "macro_recall")
    catalog_metrics = directory / "catalog_metrics.csv"
    if catalog_metrics.is_file():
        with catalog_metrics.open(newline="") as stream:
            for row in csv.DictReader(stream):
                if row["objective"] == objective:
                    add_metric("p90_coverage", row, "p90_coverage")
    losses = (
        []
        if objective == "popularity" or objective.endswith(".initial")
        else json.loads((directory / f"{objective}.loss.json").read_text())
    )
    if any(not math.isfinite(loss) for loss in losses):
        raise ValueError("Epoch losses must be finite")
    return params, values, losses


@contextmanager
def reporting_task(task_type, project, params):
    name = f"{params['dataset']} / {params['objective']}"
    if params.get("interest_mode", "off") != "off":
        name += f" / {params['interest_mode']} K={params['num_interests']}"
    task = task_type.create(
        project_name=project,
        task_name=f"{name} / seed {params['seed']}",
        detect_repository=False,
        add_task_init_call=False,
    )
    try:
        task.mark_started()
        task.set_parameters_as_dict({"experiment": params})
        yield task
        task.flush(wait_for_uploads=True)
        task.mark_completed(ignore_errors=False)
    except BaseException:
        task.mark_failed(status_reason="Experiment reporting failed")
        raise
    finally:
        task.close()


def report_results(logger, values, k):
    for metric, (users, mean) in values.items():
        logger.report_single_value(f"users/{metric}", users)
        if mean is not None:
            logger.report_single_value(f"{metric}@{k}", mean)


def read_scalars(path):
    with path.open(newline="") as stream:
        rows = csv.DictReader(stream)
        if rows.fieldnames != ["title", "series", "iteration", "value"]:
            raise ValueError("Unexpected training scalar columns")
        for row in rows:
            title, series = row["title"], row["series"]
            step, value = int(row["iteration"]), float(row["value"])
            if not title or not series or step < 0 or not math.isfinite(value):
                raise ValueError(f"Invalid training scalar at row {rows.line_num}")
            yield {"title": title, "series": series, "iteration": step, "value": value}


def publish(task_type, project, params, values, history=None):
    with reporting_task(task_type, project, params) as task:
        logger = task.get_logger()
        if history is not None:
            for point in read_scalars(history):
                logger.report_scalar(**point)
        report_results(logger, values, params["k"])
    return task.id


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "dataset_dir", type=Path, help="Dataset directory of a completed run"
    )
    parser.add_argument(
        "objective",
        choices=("popularity", *TRAIN_MODES, *(x + ".initial" for x in TRAIN_MODES)),
    )
    parser.add_argument("--project", default="beyond-recency")
    parser.add_argument(
        "--api-host",
        default="http://127.0.0.1:8008",
        help="Expected API endpoint in the ClearML SDK configuration",
    )
    args = parser.parse_args(argv)
    params, values, _ = read_summary(args.dataset_dir, args.objective)
    history = args.dataset_dir / f"{args.objective}.scalars.csv"
    if args.objective in TRAIN_MODES:
        for _ in read_scalars(history):
            pass
    task_type = configured_task(parser, args.api_host, args.project)
    print(
        publish(
            task_type,
            args.project,
            params,
            values,
            history if history.is_file() else None,
        )
    )


def configured_task(parser, api_host, project):
    endpoint = urlsplit(api_host)
    if (
        endpoint.scheme not in ("http", "https")
        or not endpoint.hostname
        or endpoint.username is not None
        or endpoint.query
        or endpoint.fragment
    ):
        parser.error(
            "--api-host must be an HTTP(S) endpoint without credentials, query or fragment"
        )
    if not project.strip():
        parser.error("--project must be nonempty")
    try:
        from clearml import Task
        from clearml.backend_api.session import Session
    except ImportError as error:
        parser.error(
            f"Install the optional clearml extra to export results ({error.name})"
        )
    if Session.get_api_server_host().rstrip("/") != api_host.rstrip("/"):
        parser.error(
            "The configured ClearML API host differs from --api-host. Check CLEARML_CONFIG_FILE and CLEARML_API_HOST."
        )
    return Task


if __name__ == "__main__":
    main()

"""Download Yambda, prepare one temporal split and compare four objectives."""

import argparse
import fcntl
import hashlib
import json
import re
import shutil
import tempfile
from glob import glob
from pathlib import Path

import polars as pl
import torch

from . import experiment
from .download_yambda import SIZES, download_embeddings, download_flat_release
from .inference import export_vectors
from .prepared import convert_staged_split
from .storage import checkout_root, data_destination, destinations, publish_directories
from .track_embeddings import scan_track_embeddings


def split_fingerprint(dataset, spec, settings):
    """Invalidate the split when its definition, settings or source files change."""
    paths = [
        path for source in spec["sources"] for path in sorted(glob(source["path"]))
    ]
    if "groups" in spec:
        paths.append(spec["groups"]["path"])
    sources = []
    for path in paths:
        stat = Path(path).stat()
        sources.append((path, stat.st_size, stat.st_mtime_ns))
    keys = ("length", "seed", *experiment.SPLIT_SETTINGS)
    values = [getattr(settings, key) for key in keys]
    # Original Make runs serialized the full user fraction as the integer 1.
    if settings.user_fraction == 1:
        values[keys.index("user_fraction")] = 1
    signature = [dataset.read_text(), values, sources]
    return hashlib.sha256(json.dumps(signature).encode()).hexdigest()[:16]


OBJECTIVES = ("aa", "daa", "dla_time", "dla_pos")


def model_name(objective, settings, spec):
    items = "pretrained" if "track_embeddings" in spec else "id"
    if settings.hashed_embeddings:
        items += "-hashed"
    interests = (
        "single"
        if settings.interest_mode == "off"
        else f"{settings.interest_mode}-k{settings.num_interests}"
    )
    if settings.interest_mode == "query_tokens":
        interests += f"-a{settings.anchors_per_row}"
    logq = "logq" if settings.logq and settings.lambda_logq else "no-logq"
    return (
        f"{objective}__len{settings.length}-w{settings.width}-l{settings.num_layers}"
        f"-bs{settings.batch_size}-ep{settings.epochs}-{items}-{logq}-{interests}"
    )


def select_model(models, name, objective, run_id):
    if run_id:
        candidates = [models / run_id, models / run_id / objective]
    else:
        candidates = [
            *models.glob(f"{objective}__*"),
            *models.glob(f"[0-9]*Z/{objective}"),
        ]
    matches = []
    for candidate in candidates:
        manifest = candidate / name / "model.json"
        if (
            manifest.is_file()
            and objective in json.loads(manifest.read_text())["checkpoints"]
        ):
            matches.append((manifest.stat().st_mtime_ns, candidate))
    if not matches:
        raise ValueError(
            f"No trained {objective} model for {name}. Run make train first."
        )
    return max(matches)[1]


def training_split(prepared, settings):
    manifest_path = prepared / "preparation.json"
    if not manifest_path.is_file():
        raise ValueError(f"No prepared split at {prepared}. Run make data first.")
    manifest = json.loads(manifest_path.read_text())
    if any(
        manifest[key] != getattr(settings, key)
        for key in ("length", "seed", *experiment.SPLIT_SETTINGS)
    ):
        raise ValueError(
            "Split settings changed. Run make data for this release first."
        )


def prepare_split(prepared, dataset, spec, settings, profile):
    fingerprint = split_fingerprint(dataset, spec, settings)
    if prepared.exists():
        manifest = json.loads((prepared / "preparation.json").read_text())
        if manifest.get("input_fingerprint") == fingerprint:
            if manifest["version"] == 2:
                with tempfile.TemporaryDirectory(dir=prepared.parent) as tmp:
                    staged = Path(tmp) / "split"
                    shutil.copytree(prepared, staged)
                    convert_staged_split(staged)
                    publish_directories([(staged, prepared)], replace=True)
            elif manifest["version"] != 3:
                raise ValueError("Unsupported prepared data version")
            return
    prepared.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=prepared.parent) as tmp:
        output = Path(tmp) / "split"
        experiment.main(
            [
                *profile,
                "--dataset",
                str(dataset),
                "--prepare-only",
                "--output",
                str(output),
            ]
        )
        staged = output / spec["name"]
        manifest_path = staged / "preparation.json"
        manifest = json.loads(manifest_path.read_text())
        experiment.dump(manifest_path, {**manifest, "input_fingerprint": fingerprint})
        publish_directories([(staged, prepared)], replace=True)


def run(argv):
    parser = argparse.ArgumentParser(prog="beyond-recency run", description=__doc__)
    parser.add_argument("size", choices=SIZES, nargs="?", default="50m")
    parser.add_argument(
        "--stage", choices=("data", "train", "inference", "all", "study", "study-report")
    )
    parser.add_argument(
        "--objective", choices=OBJECTIVES, help="Default: all four objectives"
    )
    parser.add_argument(
        "--run-id", help="Select a model directory by name for inference"
    )
    parser.add_argument(
        "--device",
        choices=("cpu", "cuda"),
        help="Default: CUDA if available, otherwise CPU",
    )
    args = parser.parse_args(argv)
    if args.run_id is not None and (
        args.stage != "inference"
        or not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*", args.run_id)
    ):
        parser.error("--run-id requires --stage inference and a model directory name")
    root = checkout_root()
    if root is None:
        parser.error("Run from the beyond-recency checkout.")
    device = (
        "cpu"
        if args.stage in ("data", "study-report")
        else args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    )
    if device == "cuda" and not torch.cuda.is_available():
        parser.error("--device cuda requires an available CUDA device")
    name = f"yambda-{args.size}"
    dataset = root / "configs" / f"{name}.json"
    try:
        # Serialize operations on this release so a reader sees one complete generation.
        with dataset.open("rb") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            run_stages(args, root, dataset, name, device)
    except (OSError, ValueError, pl.exceptions.PolarsError) as exc:
        parser.exit(1, f"Yambda experiment failed: {exc}\n")


def run_stages(args, root, dataset, name, device):
    objectives = (
        [args.objective]
        if args.objective
        else (("daa",) if args.stage in ("study", "study-report") else OBJECTIVES)
    )
    models = root / "models" / name
    if args.stage == "inference":
        if (
            args.run_id
            and not args.objective
            and args.run_id.partition("__")[0] in OBJECTIVES
        ):
            objectives = [args.run_id.partition("__")[0]]
        selected = {
            obj: select_model(models, name, obj, args.run_id) for obj in objectives
        }
        for obj, model in selected.items():
            export_vectors(root, model, name, obj, device)
        return

    profile = ["--training-config", str(root / "configs/pinnerformer.json")]
    raw = root / "data/raw/yambda"
    shared_vectors = raw / "embeddings.parquet"
    need_shared = False
    variants = {}
    for obj in objectives:
        flags = [*profile, "--objectives", obj, "--device", device]
        _, settings, (spec,), _, _ = experiment.parse_experiment(
            [*flags, "--dataset", str(dataset), "--output", str(models / obj)],
            replace=True,
        )
        model = models / model_name(obj, settings, spec)
        report, _ = destinations(model, False, root)
        for directory, marker in (
            (model, Path(name) / "model.json"),
            (report, Path("run.json")),
        ):
            if directory.exists() and not (directory / marker).is_file():
                raise ValueError(
                    f"Directory already exists without {marker}: {directory}"
                )
        variants[obj] = (model, [*flags, "--output", str(model)])
        if vectors := spec.get("track_embeddings"):
            if Path(vectors["path"]).resolve() == shared_vectors:
                need_shared = True
            elif args.stage != "study-report":
                scan_track_embeddings(vectors)
    # The config parser requires these split settings to be shared by all variants.
    prepared = (
        root
        / settings.prepared_dir
        / name
        / f"len{settings.length}-buckets{settings.num_buckets}"
    )
    if not settings.prepared_dir.strip():
        raise ValueError("prepared_dir must be a directory path")
    prepared = data_destination(prepared, "prepared")
    if args.stage in ("train", "study", "study-report"):
        training_split(prepared, settings)
        if args.stage != "study-report" and need_shared and not shared_vectors.is_file():
            raise ValueError(
                f"Shared vectors are missing. Run make data SIZE={args.size} first."
            )
    else:
        if need_shared:
            download_embeddings(raw)
        download_flat_release(args.size, raw / args.size)
        prepare_split(prepared, dataset, spec, settings, profile)
    print(f"Prepared split: {prepared}", flush=True)
    if args.stage == "data":
        return
    if args.stage in ("study", "study-report"):
        from .interest_study import run_study

        run_study(
            root, dataset, prepared, objectives[0], profile, settings, device,
            report_only=args.stage == "study-report",
        )
        return
    for _, flags in variants.values():
        experiment.main(["--prepared", str(prepared), *flags], replace=True)
    if args.stage == "all":
        for obj, (model, _) in variants.items():
            export_vectors(root, model, name, obj, device)

"""Prepare a temporal split and compare training objectives on Yambda or Taobao."""

import argparse
import fcntl
import hashlib
import json
import re
import shutil
import tempfile
import zipfile
from glob import glob
from pathlib import Path
from time import monotonic
from urllib.error import URLError
from urllib.request import Request, urlopen

import polars as pl
import torch

from . import experiment
from .download_yambda import SIZES, download_embeddings, download_flat_release
from .inference import export_vectors
from .prepared import convert_staged_split
from .storage import checkout_root, data_destination, destinations, publish_directories
from .track_embeddings import scan_track_embeddings


def copy_with_progress(reader, writer, label, total):
    copied = 0

    def report():
        size = f"{copied / 2**20:.1f} MiB"
        if total:
            size += f" of {total / 2**20:.1f} MiB ({copied * 100 // total}%)"
        print(f"{label}: {size}", flush=True)

    report()
    next_report = monotonic() + 5
    while chunk := reader.read(1024 * 1024):
        writer.write(chunk)
        copied += len(chunk)
        now = monotonic()
        if now >= next_report and copied != total:
            report()
            next_report = now + 5
    if total is not None and copied != total:
        raise ValueError(f"{label}: expected {total} bytes, received {copied}")
    report()


def ensure_taobao_csv(source):
    if source.is_file():
        return
    archive = source.with_suffix(source.suffix + ".zip")
    source.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=source.parent) as tmp:
        if not archive.is_file():
            archive = Path(tmp) / archive.name
            request = Request(
                "https://api.kaggle.com/v1/datasets.DatasetApiService/DownloadDataset",
                method="POST",
                data=json.dumps(
                    {
                        "ownerSlug": "marwa80",
                        "datasetSlug": "userbehavior",
                        "datasetVersionNumber": 1,
                    }
                ).encode(),
                headers={"Content-Type": "application/json"},
            )
            print(
                "Downloading Taobao User Behavior from Kaggle (marwa80/userbehavior v1)…",
                flush=True,
            )
            try:
                with (
                    urlopen(request, timeout=60) as reader,
                    archive.open("wb") as writer,
                ):
                    length = reader.headers.get("Content-Length", "")
                    total = int(length) if length.isdecimal() else None
                    copy_with_progress(reader, writer, "Downloading archive", total)
            except URLError as exc:
                raise ValueError(
                    f"Kaggle download failed ({exc}). To use an authenticated Kaggle CLI, run "
                    f"kaggle datasets download -d marwa80/userbehavior --unzip -p '{source.parent}'"
                ) from exc
        try:
            with zipfile.ZipFile(archive) as packed:
                matches = [
                    entry
                    for entry in packed.infolist()
                    if not entry.is_dir() and Path(entry.filename).name == source.name
                ]
                if len(matches) != 1 or not matches[0].file_size:
                    raise ValueError(
                        f"{archive.name}: expected exactly one nonempty {source.name}"
                    )
                staged = Path(tmp) / source.name
                with packed.open(matches[0]) as reader, staged.open("wb") as writer:
                    copy_with_progress(
                        reader,
                        writer,
                        f"Extracting {source.name}",
                        matches[0].file_size,
                    )
                # Publish only after the full archive member has passed its CRC check.
                source.hardlink_to(staged)
        except zipfile.BadZipFile as exc:
            raise ValueError(
                f"{archive.name}: invalid or incomplete ZIP archive"
            ) from exc


def split_fingerprint(dataset, spec, settings):
    """Invalidate the split when its definition, settings or source files change."""
    paths = [
        path for source in spec["sources"] for path in sorted(glob(source["path"]))
    ]
    if "path" in spec.get("groups", {}):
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


def reuse_split(prepared, dataset, spec, fingerprint):
    if not prepared.exists():
        return False
    manifest = json.loads((prepared / "preparation.json").read_text())
    if manifest.get("input_fingerprint") != fingerprint:
        return False
    version = manifest["version"]
    if version not in (2, 3):
        raise ValueError("Unsupported prepared data version")
    events = prepared / "events.parquet"
    if (
        version == 3
        and events.is_file()
        and {"dataset", "surface"} <= set(pl.read_parquet_schema(events))
    ):
        return True

    with tempfile.TemporaryDirectory(dir=prepared.parent) as tmp:
        table = Path(tmp) / "events.parquet"
        experiment.write_event_table(dataset, spec, table)
        # Legacy shards did not encode surfaces. Rebuild if there is one to learn.
        if (
            pl.scan_parquet(table)
            .select(pl.col("surface").is_not_null().any())
            .collect()
            .item()
        ):
            return False
        if version == 2:
            staged = Path(tmp) / "split"
            shutil.copytree(prepared, staged)
            convert_staged_split(staged)
            table.replace(staged / "events.parquet")
            publish_directories([(staged, prepared)], replace=True)
        else:
            table.replace(events)
    return True


def prepare_split(prepared, dataset, spec, settings, profile):
    fingerprint = split_fingerprint(dataset, spec, settings)
    if reuse_split(prepared, dataset, spec, fingerprint):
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
    parser.add_argument(
        "dataset",
        choices=(*SIZES, *(f"yambda-{size}" for size in SIZES), "taobao"),
        nargs="?",
        default="50m",
    )
    parser.add_argument(
        "--stage",
        choices=("data", "train", "inference", "all", "study", "study-report"),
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
    name = f"yambda-{args.dataset}" if args.dataset in SIZES else args.dataset
    dataset = root / "configs" / f"{name}.json"
    try:
        # Serialize operations on this release so a reader sees one complete generation.
        with dataset.open("rb") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            run_stages(args, root, dataset, name, device)
    except KeyboardInterrupt:
        parser.exit(130, f"{name} experiment interrupted.\n")
    except (OSError, ValueError, pl.exceptions.PolarsError) as exc:
        parser.exit(1, f"{name} experiment failed: {exc}\n")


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
    if name == "taobao":
        profile.extend(
            ["--test-days", "2", "--horizon-days", "1", "--no-use-listen-duration"]
        )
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
        if (
            args.stage != "study-report"
            and need_shared
            and not shared_vectors.is_file()
        ):
            raise ValueError(
                f"Shared vectors are missing. Run make data DATASET={name} first."
            )
    else:
        if need_shared:
            download_embeddings(raw)
        if name == "taobao":
            ensure_taobao_csv(Path(spec["sources"][0]["path"]).resolve())
        else:
            size = name.removeprefix("yambda-")
            download_flat_release(size, raw / size)
        prepare_split(prepared, dataset, spec, settings, profile)
    print(f"Prepared split: {prepared}", flush=True)
    if args.stage == "data":
        return
    if args.stage in ("study", "study-report"):
        from .interest_study import run_study

        run_study(
            root,
            dataset,
            prepared,
            objectives[0],
            profile,
            settings,
            device,
            report_only=args.stage == "study-report",
        )
        return
    for _, flags in variants.values():
        experiment.main(["--prepared", str(prepared), *flags], replace=True)
    if args.stage == "all":
        for obj, (model, _) in variants.items():
            export_vectors(root, model, name, obj, device)

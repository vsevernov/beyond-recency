"""Download a complete Yambda flat event release or shared item vectors."""

import argparse
import json
import shutil
import tempfile
from pathlib import Path, PurePosixPath
from urllib.parse import quote
from urllib.request import urlopen

import polars as pl

from pinnerformer.storage import checkout_root, data_destination
from pinnerformer.track_embeddings import scan_track_embeddings

HOST = "https://huggingface.co"
REPO = "yandex/yambda"
SIZES = ("50m", "500m")
REQUIRED_COLUMNS = {"uid", "item_id", "timestamp"}
FLAT_TABLES = ("likes", "dislikes", "unlikes", "undislikes", "multi_event", "listens")


def repository_info():
    with urlopen(f"{HOST}/api/datasets/{REPO}", timeout=60) as response:
        return json.load(response)


def fetch(revision, path, destination):
    url = (
        f"{HOST}/datasets/{REPO}/resolve/{quote(revision, safe='')}/{quote(str(path))}"
    )
    with urlopen(url, timeout=60) as response, destination.open("wb") as target:
        shutil.copyfileobj(response, target, length=1024 * 1024)


def download_embeddings(output):
    destination = output / "embeddings.parquet"
    schema = {"path": str(destination), "id_column": "item_id", "vector_column": None}
    if destination.is_file():
        scan_track_embeddings(schema)
        return
    info = repository_info()
    paths = [
        entry["rfilename"]
        for entry in info["siblings"]
        if "embed" in entry["rfilename"].lower()
        and entry["rfilename"].endswith(".parquet")
    ]
    if len(paths) != 1:
        raise ValueError(
            f"Expected one embedding Parquet in {REPO}, found {paths}. "
            "Supply a local file with --track-embeddings PARQUET."
        )
    output.mkdir(parents=True, exist_ok=True)
    print(f"{REPO} @ {info['sha']}: {paths[0]}", flush=True)
    with tempfile.TemporaryDirectory(dir=output) as directory:
        staged = Path(directory) / destination.name
        fetch(info["sha"], paths[0], staged)
        scan_track_embeddings({**schema, "path": str(staged)})
        destination.hardlink_to(staged)


def download_flat_release(size, output, *, refresh=False):
    local_tables = [output / name / f"{name}.parquet" for name in FLAT_TABLES]
    if not refresh and all(path.is_file() for path in local_tables):
        for path in local_tables:
            validate_table(path)
        return
    info = repository_info()
    revision = info["sha"]
    available = {entry["rfilename"] for entry in info["siblings"]}
    paths = [PurePosixPath("flat", size, f"{name}.parquet") for name in FLAT_TABLES]
    missing = [str(path) for path in paths if str(path) not in available]
    if missing:
        raise ValueError(
            f"Incomplete flat/{size} release at {revision}: missing {missing}"
        )
    print(f"{REPO} @ {revision}", flush=True)
    for path in paths:
        destination = output / path.stem / path.name
        if destination.is_file() and not refresh:
            validate_table(destination)
            continue
        print(path, flush=True)
        destination.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=destination.parent) as directory:
            staged = Path(directory) / path.name
            fetch(revision, path, staged)
            validate_table(staged)
            if refresh:
                staged.replace(destination)
            else:
                destination.hardlink_to(staged)


def validate_table(path):
    required = REQUIRED_COLUMNS
    if path.stem == "listens":
        required = required | {"played_ratio_pct", "track_length_seconds"}
    if absent := required - set(pl.read_parquet_schema(path)):
        raise ValueError(f"{path}: missing columns {sorted(absent)}")


def main():
    parser = argparse.ArgumentParser(prog="download-yambda", description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--size", choices=SIZES, default="50m")
    source.add_argument(
        "--embeddings", action="store_true", help="Fetch shared item vectors"
    )
    parser.add_argument(
        "--all-events", action="store_true", help="Fetch all six flat event Parquets"
    )
    parser.add_argument(
        "--refresh",
        action="store_true",
        help="With --all-events, replace each existing table after validating its new copy",
    )
    parser.add_argument(
        "--output", type=Path, help="Override the destination directory"
    )
    args = parser.parse_args()
    if args.embeddings and args.all_events:
        parser.error("--embeddings and --all-events select different inputs")
    if args.embeddings and args.refresh:
        parser.error("--refresh applies to event tables")
    data_root = (checkout_root() or Path.cwd()) / "data/raw/yambda"
    default_output = data_root / args.size
    if args.embeddings:
        default_output = data_root
    output = args.output or default_output
    try:
        output = data_destination(output, "raw")
        if args.embeddings:
            download_embeddings(output)
        else:
            download_flat_release(args.size, output, refresh=args.refresh)
    except (OSError, ValueError, pl.exceptions.PolarsError) as exc:
        parser.exit(1, f"Yambda download failed: {exc}\n")
    print(output)


if __name__ == "__main__":
    main()

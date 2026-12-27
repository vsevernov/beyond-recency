"""On-disk tables for a reusable split and snapshots for portable experiment reports."""

import json
from pathlib import Path

import polars as pl


def read_json(path):
    return json.loads(path.read_text())


def read_targets(bucket):
    path = bucket / "targets.parquet"
    if path.is_file():
        for row in pl.read_parquet(path).iter_rows(named=True):
            yield row.pop("user_index"), row.pop("user_id"), row
    else:
        with (bucket / "targets.jsonl").open() as stream:
            yield from map(json.loads, stream)


def read_snapshot(root, name):
    """Expose the same logical split for version 2, version 3 and saved reports."""
    info = read_json(root / "preparation.json")
    if info["version"] == 2:
        return read_json(root / name)
    if info["version"] != 3:
        raise ValueError("Unsupported prepared data version")
    if name == "preparation.json":
        return {
            **{
                k: v
                for k, v in info.items()
                if k not in ("features", "training_shards")
            },
            "version": 2,
        }
    if name == "feature_vocab.json":
        return info["features"]
    if name == "split.json":
        table = pl.read_parquet(root / "users.parquet")
        return {
            **{
                role: table.filter(pl.col("split") == role)["user_id"].to_list()
                for role in ("train", "validation", "evaluation")
            },
            "cutoff": info["cutoff"],
        }
    table = pl.read_parquet(root / "vocabulary.parquet").sort("track_index")
    if not table["track_index"].equals(
        pl.int_range(1, table.height + 1, dtype=pl.UInt32, eager=True)
    ):
        raise ValueError("Track tokens must be consecutive and start at one")
    if name == "catalog.json":
        return table["track_id"].to_list()
    if name == "catalog_groups.json":
        return dict(table.select("track_id", "track_group").drop_nulls().iter_rows())
    raise ValueError(f"Unknown split snapshot: {name}")


def write_targets(bucket, rows):
    schema = {
        "user_index": pl.UInt32,
        "user_id": pl.String,
        **{
            k: pl.List(pl.String)
            for k in ("all", "recent", "returning", "new", "unknown", "next")
        },
    }
    pl.DataFrame(
        ({"user_index": idx, "user_id": uid, **truth} for idx, uid, truth in rows),
        schema=schema,
    ).write_parquet(bucket / "targets.parquet")


def write_tables(root, info, catalog, groups, split, features):
    """Write metadata in a private staging directory; the caller publishes the split."""
    vocabulary = pl.DataFrame(
        {"track_id": catalog}, schema={"track_id": pl.String}
    ).with_row_index("track_index", offset=1)
    if groups is not None:
        vocabulary = vocabulary.with_columns(
            pl.col("track_id")
            .replace_strict(groups, default=None, return_dtype=pl.String)
            .alias("track_group")
        )
    vocabulary.write_parquet(root / "vocabulary.parquet")
    pl.concat(
        [
            pl.DataFrame(
                {"user_id": split[role]}, schema={"user_id": pl.String}
            ).with_columns(pl.lit(role).alias("split"))
            for role in ("train", "validation", "evaluation")
        ]
    ).write_parquet(root / "users.parquet")
    shards = root / "training-shards/manifest.json"
    info = {
        **info,
        "version": 3,
        "features": features,
        "training_shards": read_json(shards),
    }
    (root / "preparation.json").write_text(json.dumps(info, indent=2) + "\n")
    shards.unlink()


def convert_staged_split(root: Path):
    """Upgrade a private copy of a version 2 prepared dataset."""
    info = read_json(root / "preparation.json")
    if info["version"] != 2:
        raise ValueError("Expected a version 2 split for conversion")
    if any((root / name).exists() for name in ("users.parquet", "vocabulary.parquet")):
        raise ValueError("A destination table already exists in the previous split")
    group_file = root / "catalog_groups.json"
    groups = read_json(group_file) if group_file.is_file() else None
    for bucket in info["evaluation_buckets"]:
        part = root / "evaluation-shards" / f"bucket={bucket}"
        source = part / "targets.jsonl"
        if (part / "targets.parquet").exists():
            raise ValueError(f"Target table already exists in {part}")
        with source.open() as stream:
            original = [tuple(row) for row in map(json.loads, stream)]
        write_targets(part, original)
        if list(read_targets(part)) != original:
            raise ValueError(f"Target labels changed during conversion of {part}")
        source.unlink()
    write_tables(
        root,
        info,
        read_json(root / "catalog.json"),
        groups,
        read_json(root / "split.json"),
        read_json(root / "feature_vocab.json"),
    )
    for name in ("split.json", "feature_vocab.json", "catalog.json"):
        (root / name).unlink()
    group_file.unlink(missing_ok=True)

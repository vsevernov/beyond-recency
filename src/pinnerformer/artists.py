"""Load evaluation-only item-to-artist metadata for Yambda."""

import tempfile
from pathlib import Path

import polars as pl

from . import download_yambda


def artist_pairs(path):
    frame = pl.scan_parquet(path)
    schema = frame.collect_schema()
    columns = [c for c in ("artist_id", "artist_ids") if c in schema]
    if "item_id" not in schema or len(columns) != 1:
        raise ValueError(f"{path}: expected item_id and artist_id or artist_ids")
    artist = columns[0]
    if isinstance(schema[artist], (pl.Array, pl.List)):
        frame = frame.explode(artist, empty_as_null=True)
    dtype = frame.collect_schema()[artist]
    if not all(t == pl.String or t.is_integer() for t in (schema["item_id"], dtype)):
        raise ValueError(f"{path}: item IDs and artist IDs must be strings or integers")
    return frame.select(
        pl.col("item_id").cast(pl.String),
        pl.col(artist).cast(pl.String).alias("artist"),
    )


def artist_file(raw):
    path = raw / "item_artists.parquet"
    if path.is_file():
        return path
    try:
        info = download_yambda.repository_info()
        candidates = [
            row["rfilename"]
            for row in info["siblings"]
            if "artist" in Path(row["rfilename"]).stem.lower()
            and row["rfilename"].endswith(".parquet")
        ]
        if len(candidates) != 1:
            raise ValueError(
                f"Expected one artist metadata Parquet, found {candidates}"
            )
        raw.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=raw) as temp:
            staged = Path(temp) / path.name
            download_yambda.fetch(info["sha"], candidates[0], staged)
            artist_pairs(staged)
            try:
                path.hardlink_to(staged)
            except FileExistsError:
                # The other release may have published this shared table first.
                artist_pairs(path)
    except (OSError, ValueError, pl.exceptions.PolarsError) as exc:
        raise ValueError(
            f"Cannot load Yambda artist metadata. Supply {path} with item_id and artist_id (or artist_ids). {exc}"
        ) from exc
    return path


def catalog_artists(path, catalog):
    # Credit each hit to at most one artist. Exclude ambiguous collaborations.
    by_track = (
        artist_pairs(path)
        .join(pl.LazyFrame({"item_id": catalog}), on="item_id", how="semi")
        .filter(pl.col("artist").is_not_null() & (pl.col("artist") != ""))
        .group_by("item_id")
        .agg(pl.col("artist").first(), pl.col("artist").n_unique().alias("count"))
        .collect(engine="streaming")
    )
    mapping = dict(
        by_track.filter(pl.col("count") == 1).select("item_id", "artist").iter_rows()
    )
    if len(set(mapping.values())) < 2:
        raise ValueError("Fewer than two mapped artists in the training catalog")
    return mapping, {
        "catalog_tracks": len(catalog),
        "mapped_tracks": len(mapping),
        "multi_artist_tracks": by_track.height - len(mapping),
        "unmapped_tracks": len(catalog) - by_track.height,
    }

"""Align frozen track vectors with the experiment's training catalog."""

import numpy as np
import polars as pl
import torch


def resolve_embedding_spec(settings, base):
    if not isinstance(settings, dict):
        raise TypeError("track_embeddings must be a JSON object")
    path = settings.get("path")
    id_column = settings.get("id_column", "item_id")
    vector_column = settings.get("vector_column")
    if not isinstance(path, str) or not path.endswith(".parquet"):
        raise ValueError("track_embeddings.path must be a Parquet path or glob")
    if (
        not isinstance(id_column, str)
        or not id_column
        or (
            vector_column is not None
            and (
                not isinstance(vector_column, str)
                or not vector_column
                or vector_column == id_column
            )
        )
    ):
        raise ValueError(
            "track_embeddings requires distinct ID and vector column names"
        )
    return {
        "path": str(base / path),
        "id_column": id_column,
        "vector_column": vector_column,
    }


def scan_track_embeddings(spec):
    path = spec["path"]
    frame = pl.scan_parquet(path)
    schema = frame.collect_schema()
    id_column = spec["id_column"]
    id_type = schema.get(id_column)
    if id_type is None or (id_type != pl.String and not id_type.is_integer()):
        raise ValueError(
            f"{path}: expected a string or integer track ID column {id_column!r}"
        )
    vector_columns = [
        name
        for name, dtype in schema.items()
        if isinstance(dtype, (pl.Array, pl.List)) and dtype.inner.is_numeric()
    ]
    vector_column = spec["vector_column"]
    if vector_column is None:
        if len(vector_columns) == 1:
            vector_column = vector_columns[0]
        elif id_column == "item_id" and set(vector_columns) == {
            "embed",
            "normalized_embed",
        }:
            vector_column = "normalized_embed"
    if vector_column not in vector_columns:
        raise ValueError(
            f"{path}: set track_embeddings.vector_column to a numeric list or array column. "
            f"Available vector columns: {vector_columns}"
        )
    return frame.select(
        pl.col(id_column).cast(pl.String).alias("track_id"),
        pl.col(vector_column).alias("vector"),
    ), vector_column


def align_track_embeddings(source, tracks):
    matched = (
        source.join(tracks.lazy(), on="track_id", how="inner")
        .sort("track_index")
        .collect(engine="streaming")
    )
    if matched["track_index"].n_unique() != matched.height:
        raise ValueError(
            "Track embeddings contain duplicate IDs in the training catalog"
        )
    matched_count = matched.height
    matched = matched.with_columns(pl.col("vector").cast(pl.List(pl.Float32))).filter(
        pl.col("vector").list.len() > 0
    )
    widths = matched.select(pl.col("vector").list.len().unique())["vector"].to_list()
    if not widths:
        raise ValueError("No nonempty pretrained vectors match the training catalog")
    if len(widths) != 1:
        raise ValueError(
            f"Pretrained vectors have inconsistent dimensions: {sorted(widths)}"
        )
    width = widths[0]
    vectors = matched["vector"].cast(pl.Array(pl.Float32, width)).to_numpy()
    usable = np.isfinite(vectors).all(axis=1) & np.any(vectors != 0, axis=1)
    covered_tracks = matched["track_index"].to_numpy()[usable]
    if not covered_tracks.size:
        raise ValueError(
            "No finite, nonzero pretrained vectors match the training catalog"
        )

    # Positive indices point into the frozen table. Negative ones select a
    # trainable fallback row. Zero is padding in both tables.
    embedding_indices = torch.zeros(tracks.height + 1, dtype=torch.long)
    embedding_indices[torch.from_numpy(covered_tracks.astype(np.int64))] = torch.arange(
        1, len(covered_tracks) + 1
    )
    missing = embedding_indices == 0
    missing[0] = False
    missing_count = tracks.height - len(covered_tracks)
    embedding_indices[missing] = -torch.arange(1, missing_count + 1)
    frozen_vectors = torch.from_numpy(np.ascontiguousarray(vectors[usable]))
    return (embedding_indices, frozen_vectors), {
        "dimension": width,
        "catalog_tracks": tracks.height,
        "pretrained_tracks": len(covered_tracks),
        "trainable_fallback_tracks": missing_count,
        "invalid_vectors": matched_count - len(covered_tracks),
    }

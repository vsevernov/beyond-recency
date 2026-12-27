"""Map Yambda Parquet files to the study's event schema."""

import json
import re

import polars as pl

from .track_embeddings import resolve_embedding_spec

EVENT_ATTRIBUTES = {
    "played_ratio_pct": pl.UInt16,
    "track_length_seconds": pl.UInt32,
}


def read_spec(path):
    spec = json.loads(path.read_text())
    if not isinstance(spec, dict):
        raise TypeError("Dataset configuration must be a JSON object")
    for key in ("name", "user", "item", "time"):
        if not isinstance(spec.get(key), str) or not spec[key]:
            raise ValueError(f"Dataset requires a nonempty {key}")
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", spec["name"]):
        raise ValueError(
            "Dataset name must contain only letters, digits, underscores or hyphens"
        )
    if len({spec["user"], spec["item"], spec["time"]}) != 3:
        raise ValueError("User, item and time columns must be distinct")
    if spec.get("time_unit") != "seconds":
        raise ValueError("Yambda time_unit must be seconds")
    if spec.get("cutoff") is not None and type(spec["cutoff"]) is not int:
        raise ValueError("cutoff must be integer seconds in the dataset time scale")
    if "track_embeddings" in spec:
        spec["track_embeddings"] = resolve_embedding_spec(
            spec["track_embeddings"], path.parent.resolve()
        )
    if "groups" in spec:
        group = spec["groups"]
        if (
            not isinstance(group, dict)
            or not all(
                isinstance(group.get(k), str) and group[k]
                for k in ("item", "group", "path")
            )
            or group["item"] == group["group"]
            or not group["path"].endswith((".csv", ".parquet"))
            or type(group.get("as_feature", False)) is not bool
        ):
            raise ValueError(
                "groups requires distinct item/group columns and a CSV or Parquet path"
            )
        group["path"] = str(path.parent.resolve() / group["path"])
    events = spec.get("events")
    if (
        not isinstance(events, dict)
        or not all(k and type(v) is bool for k, v in events.items())
        or not any(events.values())
    ):
        raise ValueError(
            "events must map event names to booleans with at least one positive target"
        )
    if not isinstance(spec.get("sources"), list) or not spec["sources"]:
        raise ValueError("Dataset requires a nonempty sources list")
    for source in spec["sources"]:
        if (
            not isinstance(source, dict)
            or not isinstance(source.get("path"), str)
            or not source["path"].endswith(".parquet")
        ):
            raise ValueError("Each Yambda source requires a Parquet file path or glob")
        if ("event" in source) == ("event_column" in source):
            raise ValueError("Specify exactly one of event or event_column per source")
        if "event" in source and (
            not isinstance(source["event"], str) or source["event"] not in events
        ):
            raise ValueError("Source event must be declared in events")
        if "event_column" in source and (
            not isinstance(source["event_column"], str)
            or not source["event_column"]
            or source["event_column"] in (spec["user"], spec["item"], spec["time"])
        ):
            raise ValueError("event_column must name a distinct event column")
        attributes = source.get("attributes", [])
        reserved = (
            spec["user"],
            spec["item"],
            spec["time"],
            source.get("event_column"),
        )
        if (
            not isinstance(attributes, list)
            or any(
                not isinstance(name, str)
                or name not in EVENT_ATTRIBUTES
                or name in reserved
                for name in attributes
            )
            or len(set(attributes)) != len(attributes)
        ):
            raise ValueError(
                f"attributes must be distinct source columns from {sorted(EVENT_ATTRIBUTES)}"
            )
        source["path"] = str(path.parent.resolve() / source["path"])
    return spec


def scan_sources(spec, user_fraction=1.0):
    user, track, timestamp = (spec[k] for k in ("user", "item", "time"))
    event_ids = {name: i for i, name in enumerate(spec["events"], start=1)}
    frames = []
    for source in spec["sources"]:
        path = source["path"]
        kind = source.get("event_column")
        attributes = source.get("attributes", [])
        required = [user, track, timestamp] + ([kind] if kind else [])
        frame = pl.scan_parquet(path)
        schema = frame.collect_schema()
        missing = set(required).difference(schema.names())
        if missing:
            raise ValueError(f"{path}: missing columns {sorted(missing)}")
        columns = required + [
            c for c in ["is_organic", *attributes] if c in schema and c not in required
        ]
        frame = frame.select(columns)
        if user_fraction < 1:
            bucket = pl.col(user).cast(pl.String).hash(seed=42) % 1_000_000
            frame = frame.filter(bucket < user_fraction * 1_000_000)
        lists = [c for c in columns if isinstance(schema[c], pl.List)]
        if lists:
            if user in lists or track not in lists or timestamp not in lists:
                raise ValueError(
                    f"{path}: expected scalar users and aligned track/timestamp lists"
                )
            frame = frame.explode(lists, empty_as_null=False)
        dtype = schema[timestamp].inner if timestamp in lists else schema[timestamp]
        if not dtype.is_integer():
            raise ValueError(f"{path}: {timestamp} must contain integer seconds")
        if kind:
            label = pl.col(kind).cast(pl.String)
            token = label.replace_strict(event_ids, return_dtype=pl.Int32)
            positive = label.replace_strict(spec["events"], return_dtype=pl.Boolean)
        else:
            token = pl.lit(event_ids[source["event"]], dtype=pl.Int32)
            positive = pl.lit(spec["events"][source["event"]])
        frames.append(
            frame.select(
                pl.col(user).cast(pl.String).alias("user_id"),
                pl.col(track).cast(pl.String).alias("track_id"),
                pl.col(timestamp).cast(pl.Int64).alias("timestamp"),
                token.alias("event_type_id"),
                positive.cast(pl.Int8).alias("is_positive"),
                (
                    pl.col("is_organic").replace_strict(
                        {0: 0, 1: 1}, return_dtype=pl.UInt8
                    )
                    if "is_organic" in columns
                    else pl.lit(None, dtype=pl.UInt8)
                ).alias("is_organic"),
                *(
                    (
                        pl.col(name)
                        if name in attributes and name in columns
                        else pl.lit(None)
                    )
                    .cast(dtype)
                    .alias(name)
                    for name, dtype in EVENT_ATTRIBUTES.items()
                ),
            )
        )
    return pl.concat(frames)

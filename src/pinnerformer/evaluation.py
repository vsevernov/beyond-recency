"""Temporal holdout and returning-interest cohorts."""

from dataclasses import dataclass

import polars as pl

from .events import model_event_columns
from .shards import assign_buckets

DAY = 86400


@dataclass
class History:
    tracks: list
    times: list
    events: list
    positive: list


def split_events(events, cutoff, seed, test_days=14, *, use_track_group=False):
    """In-memory single-bucket split for callers that consume model frames directly."""
    train, hist, targets, tracks, held, cutoff, vocab, _ = prepare_split(
        events, cutoff, seed, test_days, use_track_group=use_track_group
    )
    return (
        train.drop("user_id", "bucket", "validation").collect(engine="streaming"),
        hist,
        targets,
        tracks,
        held,
        cutoff,
        vocab,
    )


def prepare_split(
    events,
    cutoff,
    seed,
    test_days=14,
    *,
    use_track_group=False,
    workdir=None,
    num_buckets=1,
    validation_fraction=0.0,
    min_history=5,
    max_train_actions=None,
):
    indexed, tracks, held, cutoff, vocab, members = prepare_training(
        events,
        cutoff,
        seed,
        test_days,
        use_track_group=use_track_group,
        workdir=workdir,
        num_buckets=num_buckets,
        validation_fraction=validation_fraction,
        min_history=min_history,
        max_train_actions=max_train_actions,
        bucket_method="modulo",
    )
    raw = (
        _event_types(events.lazy())
        .join(held.lazy(), on="user_id")
        .collect(engine="streaming")
    )
    hist, targets = evaluation_frames(raw, tracks, cutoff, test_days, vocab)
    if targets.is_empty():
        raise ValueError(
            "No held-out users with both an in-vocabulary history and future positives"
        )
    return indexed, hist, targets, tracks, held, cutoff, vocab, members


def _event_types(events):
    events = model_event_columns(events)
    schema = events.collect_schema()
    if "event_type_id" not in schema and "is_positive" not in schema:
        return events.with_columns(
            pl.lit(1).alias("event_type_id"), pl.lit(1).alias("is_positive")
        )
    return events


def prepare_training(
    events,
    cutoff,
    seed,
    test_days,
    *,
    workdir,
    num_buckets,
    bucket_method,
    validation_fraction,
    min_history,
    max_train_actions,
    use_track_group,
):
    events = _event_types(events.lazy())
    schema = events.collect_schema()
    required = ("user_id", "track_id", "timestamp", "event_type_id", "is_positive")
    n, missing, lo, hi, positive = (
        events.select(
            pl.len(),
            pl.any_horizontal(pl.col(required).is_null()).any().alias("missing"),
            pl.col("timestamp").min().alias("lo"),
            pl.col("timestamp").max().alias("hi"),
            (pl.col("is_positive") == 1).any().alias("positive"),
        )
        .collect(engine="streaming")
        .row(0)
    )
    if not n or missing:
        raise ValueError("Empty events or missing required event values")
    if not positive:
        raise ValueError("Dataset contains no positive events")
    if lo < 0 or hi > 100_000_000_000:
        raise ValueError("Expected non-negative timestamps in seconds")
    if cutoff is None:
        cutoff = (hi // DAY - test_days) * DAY
    if not lo < cutoff or hi < cutoff + test_days * DAY:
        raise ValueError(
            "Need history before cutoff and observed time through the end of the evaluation window"
        )
    past = events.filter(pl.col("timestamp") < cutoff)
    users = (
        past.group_by("user_id")
        .len()
        .filter(pl.col("len") >= min_history)
        .select("user_id")
        .sort("user_id")
        .collect(engine="streaming")
    )
    if users.height < 2:
        raise ValueError(
            f"Need at least two users with {min_history} or more historical events"
        )
    # Select the held-out cohort before sorting numeric user IDs.
    held_ids = users.sample(n=max(1, users.height // 10), seed=seed)
    uid = pl.col("user_id")
    users = users.sort(uid.cast(pl.UInt64, strict=False), "user_id").with_row_index(
        "user_index", 1
    )
    held = users.join(held_ids, on="user_id", how="semi")
    members = users.join(held, on="user_id", how="anti")
    if bucket_method == "balanced":
        # Sampling precedes storage partitioning so changing the shard count is a pure I/O choice.
        val = members.sample(fraction=validation_fraction, seed=seed)
        train_users = members.join(val, on="user_id", how="anti")
        members = pl.concat(
            [
                assign_buckets(part, num_buckets, bucket_method, seed).with_columns(
                    pl.lit(is_val).alias("validation")
                )
                for part, is_val in ((train_users, False), (val, True))
            ]
        )
    else:
        members = assign_buckets(members, num_buckets, bucket_method, seed)
        val = pl.concat(
            [
                part.sort("user_index").sample(
                    fraction=validation_fraction, seed=seed + bucket
                )
                for (bucket,), part in members.partition_by(
                    "bucket", as_dict=True
                ).items()
            ]
        )
        members = members.with_columns(
            pl.col("user_index").is_in(val["user_index"].implode()).alias("validation")
        )
    train = events.filter(pl.col("timestamp") < cutoff).join(
        members.lazy(), on="user_id"
    )
    columns = [
        "user_index",
        "user_id",
        "bucket",
        "validation",
        "track_id",
        "timestamp",
        "event_type_id",
        "is_positive",
    ]
    train = train.select(
        *columns,
        *(
            c
            for c in ("is_organic", "track_group", "listen_seconds", "surface")
            if c in schema
        ),
    )
    if workdir is not None:
        # Bound the sort for the most recent N actions to one physical user bucket.
        train.sink_parquet(
            pl.PartitionBy(workdir / "raw", key="bucket", include_key=False),
            mkdir=True,
            engine="streaming",
        )
        capped = workdir / "capped"
        capped.mkdir()
        for partition in sorted((workdir / "raw").iterdir()):
            bucket = int(partition.name.split("=")[1])
            shard = pl.scan_parquet(partition / "*.parquet")
            if max_train_actions is not None:
                order = [
                    "user_index",
                    "timestamp",
                    "track_id",
                    "event_type_id",
                ] + (["is_organic"] if "is_organic" in schema else [])
                shard = shard.sort(order).group_by("user_index").tail(max_train_actions)
            shard.with_columns(pl.lit(bucket).alias("bucket")).sink_parquet(
                capped / f"{bucket}.parquet", engine="streaming"
            )
            for path in partition.glob("*.parquet"):
                path.unlink()
        train = pl.scan_parquet(capped / "*.parquet")
    optimization = train.filter(~pl.col("validation"))
    tracks = (
        optimization.select("track_id")
        .unique()
        .sort("track_id")
        .with_row_index("track_index", 1)
        .collect(engine="streaming")
    )
    vocab = {
        column: optimization.select(pl.col(column).drop_nulls().unique().sort())
        .collect(engine="streaming")[column]
        .to_list()
        if column in schema and (column != "track_group" or use_track_group)
        else []
        for column in ("track_group", "is_organic")
    }
    if "surface" in schema:
        surfaces = optimization.select(
            pl.col("surface").drop_nulls().unique().sort()
        ).collect(engine="streaming")
        if surfaces.height:
            vocab["surface"] = surfaces["surface"].to_list()
    indexed = train.join(tracks.lazy(), on="track_id")
    return (
        model_columns(indexed, vocab, "user_id", "bucket", "validation"),
        tracks,
        held,
        cutoff,
        vocab,
        members,
    )


def evaluation_frames(
    raw, tracks, cutoff, test_days, vocab, length=None, *, include_next=False
):
    raw = raw.lazy()
    future = raw.filter(
        (pl.col("is_positive") == 1)
        & pl.col("timestamp").is_between(
            cutoff, cutoff + test_days * DAY, closed="left"
        )
    )
    track = pl.col("track_id")
    aggregations = [track.unique().alias("targets")]
    if include_next:
        at_first_time = pl.col("timestamp") == pl.col("timestamp").min()
        aggregations.append(track.filter(at_first_time).unique().sort().alias("next"))
    targets = future.group_by("user_index").agg(*aggregations)
    hist = (
        raw.filter(pl.col("timestamp") < cutoff)
        .join(tracks.lazy(), on="track_id")
        .join(targets.select("user_index"), on="user_index", how="semi")
    )
    hist = model_columns(hist, vocab)
    if length is not None:
        hist = (
            hist.sort(
                "user_index", "timestamp", "track_index", "event_type_id", "is_organic"
            )
            .group_by("user_index")
            .tail(length)
        )
    hist = hist.collect(engine="streaming")
    targets = targets.join(
        hist.lazy().select("user_index").unique(), on="user_index", how="semi"
    )
    return hist, targets.collect(engine="streaming")


def model_columns(frame, vocab, *extra):
    track_groups = vocab["track_group"]
    group_index = (
        pl.col("track_group").replace_strict(
            track_groups,
            list(range(1, len(track_groups) + 1)),
            default=0,
            return_dtype=pl.Int32,
        )
        if track_groups
        else pl.lit(0, dtype=pl.Int32)
    )
    is_organic = (
        pl.col("is_organic").cast(pl.Int8).fill_null(-1)
        if "is_organic" in frame.collect_schema()
        else pl.lit(-1, dtype=pl.Int8)
    )

    surface_columns = []
    if surfaces := vocab.get("surface"):
        surface_columns.append(
            pl.col("surface")
            .replace_strict(
                surfaces,
                list(range(1, len(surfaces) + 1)),
                default=0,
                return_dtype=pl.Int32,
            )
            .alias("surface_index")
        )
    return frame.select(
        *extra,
        *surface_columns,
        "user_index",
        "track_index",
        "timestamp",
        "event_type_id",
        group_index.alias("track_group_index"),
        is_organic.alias("is_organic"),
        "is_positive",
        *(["listen_seconds"] if "listen_seconds" in frame.collect_schema() else []),
    )


def target_slices(h, future, groups, recent):
    # Include the whole timestamp group at the recency boundary.
    positive = [(t, track) for t, track, p in zip(h.times, h.tracks, h.positive) if p]
    boundary = positive[-min(recent, len(positive))][0] if positive else None
    if groups is None:
        groups = {track: track for track in future}
    seen = {groups[i] for _, i in positive if i in groups}
    last = {groups[i] for t, i in positive if t >= boundary and i in groups}
    slices = {s: set() for s in ("recent", "returning", "new", "unknown")}
    for track in future:
        group = groups.get(track)
        if group is None:
            key = "unknown"
        elif group in last:
            key = "recent"
        elif group in seen:
            key = "returning"
        else:
            key = "new"
        slices[key].add(track)
    return {"all": future, **slices}


def prepare_evaluation(
    events, held, tracks, cutoff, test_days, vocab, groups, args, root
):
    """Spool full held-out histories once, then retain only encoder inputs and truth per shard."""
    raw_dir = root / "evaluation-shards"
    users = assign_buckets(held, args.num_buckets, "balanced", args.seed)
    (
        events.filter(pl.col("timestamp") < cutoff + test_days * DAY)
        .join(users.lazy(), on="user_id")
        .select(
            "user_id",
            "user_index",
            "bucket",
            "timestamp",
            "track_id",
            "event_type_id",
            "is_positive",
            "is_organic",
            "track_group",
            *(["surface"] if vocab.get("surface") else []),
            *(
                ["listen_seconds"]
                if "listen_seconds" in events.collect_schema()
                else []
            ),
        )
        .sink_parquet(
            pl.PartitionBy(raw_dir, key="bucket", include_key=False),
            mkdir=True,
            engine="streaming",
        )
    )
    shards = []
    eligible = []
    returning = 0
    for part in sorted(raw_dir.iterdir()):
        raw_files = sorted(part.glob("*.parquet"))
        raw = pl.scan_parquet(raw_files, hive_partitioning=False)
        hist, targets = evaluation_frames(
            raw, tracks, cutoff, test_days, vocab, args.length, include_next=True
        )
        if targets.height:
            hist.write_parquet(part / "input.parquet")
            truth = classify_targets(
                raw,
                targets.select("user_index", "targets"),
                cutoff,
                groups,
                args.recent,
            )
            truth = truth.join(
                targets.select("user_index", "next"), on="user_index"
            ).sort("user_index")
            track = pl.element().struct.field("track_id")
            label = pl.element().struct.field("slice")
            targets = truth.select(
                "user_index",
                "user_id",
                pl.col("labels").list.eval(track).alias("all"),
                *(
                    pl.col("labels").list.eval(track.filter(label == key)).alias(key)
                    for key in ("recent", "returning", "new", "unknown")
                ),
                "next",
            )
            targets.write_parquet(part / "targets.parquet")
            eligible.extend(targets["user_id"].to_list())
            returning += (targets["returning"].list.len() > 0).sum()
            shards.append(part)
        for path in raw_files:
            path.unlink()
        if not targets.height:
            part.rmdir()
    if not eligible:
        raise ValueError(
            "No held-out users with both an in-vocabulary history and future positives"
        )
    return shards, sorted(eligible), returning


def classify_targets(raw, targets, cutoff, groups, recent):
    # Returning is determined by the latest positive for the target's interest
    # and the timestamp of the Nth most recent positive, including boundary ties.
    interest = pl.col("track_group" if groups is not None else "track_id")
    positives = raw.filter(
        (pl.col("timestamp") < cutoff) & (pl.col("is_positive") == 1)
    )
    boundary = positives.group_by("user_index").agg(
        pl.col("timestamp").top_k(recent).min().alias("boundary")
    )
    labels = (
        targets.lazy()
        .explode("targets", empty_as_null=False)
        .rename({"targets": "track_id"})
    )
    target_interest = (
        pl.col("track_id").replace_strict(groups, default=None, return_dtype=pl.String)
        if groups is not None
        else pl.col("track_id")
    )
    labels = labels.with_columns(target_interest.alias("interest"))
    keys = ["user_index", "interest"]
    last = (
        positives.with_columns(interest.alias("interest"))
        .join(labels.select(keys).unique(), on=keys, how="semi")
        .group_by(keys)
        .agg(pl.col("timestamp").max().alias("last"))
    )
    slice_name = (
        pl.when(pl.col("interest").is_null())
        .then(pl.lit("unknown"))
        .when(pl.col("last").is_null())
        .then(pl.lit("new"))
        .when(pl.col("last") >= pl.col("boundary"))
        .then(pl.lit("recent"))
        .otherwise(pl.lit("returning"))
    )
    return (
        labels.join(last, on=keys, how="left")
        .join(boundary, on="user_index", how="left")
        .with_columns(slice_name.alias("slice"))
        .group_by("user_index")
        .agg(pl.struct("track_id", "slice").sort_by("track_id").alias("labels"))
        .join(raw.select("user_index", "user_id").unique(), on="user_index")
        .select("user_index", "user_id", "labels")
        .sort("user_index")
        .collect(engine="streaming")
    )

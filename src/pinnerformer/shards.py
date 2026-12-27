"""Physical user partitions and single- or multi-rank access to prepared training data."""

import json
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl


def assign_buckets(users, num_buckets, method, seed):
    """Assign complete user histories. Break hash ties by the original ID."""
    uid = pl.col("user_id")
    if method == "modulo":
        key = pl.coalesce(uid.cast(pl.UInt64, strict=False), uid.hash(seed=0))
        return users.with_columns((key % num_buckets).alias("bucket"))
    if method != "balanced":
        raise ValueError(f"Unknown bucket method {method!r}")
    return (
        users.sort(uid.hash(seed=seed), "user_id")
        .with_row_index("_order")
        .with_columns((pl.col("_order") % num_buckets).alias("bucket"))
        .drop("_order")
    )


@dataclass(frozen=True)
class TrainingShards:
    root: Path
    num_buckets: int
    train_users: dict[int, int]

    @classmethod
    def write(cls, root, indexed, members, num_buckets):
        # A consecutive ordinal per training user makes rank ownership independent
        # of Parquet row groups, filenames, and the user's raw event count.
        slots = (
            members.filter(~pl.col("validation"))
            .sort("user_index")
            .select(
                "user_index",
                (pl.col("user_index").cum_count().over("bucket") - 1).alias(
                    "user_slot"
                ),
            )
        )
        if root.exists():
            raise FileExistsError(root)
        with tempfile.TemporaryDirectory(dir=root.parent) as tmp:
            staged = Path(tmp) / "shards"
            indexed.join(slots.lazy(), on="user_index", how="left").drop(
                "user_id"
            ).sink_parquet(
                pl.PartitionBy(staged, key="bucket", include_key=False),
                mkdir=True,
                engine="streaming",
            )
            counts = dict(
                members.filter(~pl.col("validation"))
                .group_by("bucket")
                .len()
                .iter_rows()
            )
            (staged / "manifest.json").write_text(
                json.dumps(
                    {"version": 1, "num_buckets": num_buckets, "train_users": counts},
                    sort_keys=True,
                )
                + "\n"
            )
            staged.rename(root)
        return cls.open(root)

    @classmethod
    def open(cls, root):
        root = Path(root)
        path = root / "manifest.json"
        data = (
            json.loads(path.read_text())
            if path.is_file()
            else json.loads((root.parent / "preparation.json").read_text())[
                "training_shards"
            ]
        )
        if data["version"] != 1:
            raise ValueError("Unsupported training shard manifest version")
        return cls(
            root,
            data["num_buckets"],
            {int(k): v for k, v in data["train_users"].items()},
        )

    def batch_counts(self, args, *, world_size=1):
        if world_size < 1:
            raise ValueError("world_size must be positive")
        counts = {}
        for bucket, users in self.train_users.items():
            examples = (users // world_size) * args.sequences_per_user
            complete, tail = divmod(examples, args.batch_size)
            counts[bucket] = complete + int(bool(tail) and not args.drop_last)
        if not any(counts.values()):
            raise ValueError(
                "No training batches fit the user buckets. Reduce --num-buckets or "
                "--batch-size, or pass --no-drop-last."
            )
        return counts

    def epoch_order(self, seed, epoch):
        return (
            np.random.default_rng(seed + epoch).permutation(self.num_buckets).tolist()
        )

    def read_train(self, bucket, *, rank=0, world_size=1, epoch=0):
        if world_size < 1 or not 0 <= rank < world_size or epoch < 0:
            raise ValueError(
                "Expected world_size >= 1, 0 <= rank < world_size, and epoch >= 0"
            )
        frame = self._scan(bucket).filter(~pl.col("validation"))
        if world_size > 1:
            users = self.train_users[bucket]
            # Rotate the indivisible remainder across epochs. Each rank gets the
            # same number of complete histories, including all replicas of a user.
            slot = (pl.col("user_slot").cast(pl.Int64) - epoch % users) % users
            frame = frame.filter(
                (slot < users - users % world_size) & (slot % world_size == rank)
            )
        return frame.drop("user_slot", "validation").collect(engine="streaming")

    def read_validation(self, bucket):
        return (
            self._scan(bucket)
            .filter(pl.col("validation"))
            .drop("user_slot", "validation")
            .collect(engine="streaming")
        )

    def _scan(self, bucket):
        return pl.scan_parquet(
            self.root / f"bucket={bucket}" / "*.parquet", hive_partitioning=False
        )

import json
from pathlib import Path

import polars as pl
import pytest


@pytest.fixture
def yambda_data(tmp_path):
    """Create small flat and sequence-form event tables in a private test directory."""
    data = tmp_path / "yambda"
    data.mkdir()
    columns = [
        "uid",
        "item_id",
        "timestamp",
        "is_organic",
        "played_ratio_pct",
        "track_length_seconds",
    ]
    music = []
    for user in range(80):
        tracks, stamps, organic, ratios, durations = [], [], [], [], []
        for day in range(0, 100, 2):
            item = (user + day // 10 + (day % 6 == 0) * 4) % 24
            if day < 12 or 84 <= day < 90:
                item = user % 3
            elif day == 90:
                item = 99
            elif day >= 70:
                item = 12 + user % 6
            tracks.append(item)
            stamps.append(86400 * day)
            organic.append((user + day // 2) % 2)
            ratios.append(60 + item % 24)
            durations.append(120 + item)
        music.append((user, tracks, stamps, organic, ratios, durations))
    nested = pl.DataFrame(music, schema=columns, orient="row")
    flat = nested.explode(columns[1:], empty_as_null=False)
    for size, frame in [("50m", flat), ("500m", nested)]:
        name = f"yambda-{size}"
        filename = f"{name}.parquet"
        frame.write_parquet(data / filename)

        config = Path(__file__).resolve().parents[1] / "configs" / f"{name}.json"
        spec = json.loads(config.read_text())
        spec["events"] = {"listen": True}
        spec["sources"] = spec["sources"][:1]
        spec["sources"][0]["path"] = filename
        (data / config.name).write_text(json.dumps(spec))
    return data


@pytest.fixture
def small_profile(tmp_path):
    settings = {
        "width": 32,
        "length": 64,
        "num_layers": 2,
        "track_emb_dim": 32,
        "num_buckets": 3,
        "batch_size": 8,
        "num_workers": 0,
        "drop_last": False,
        "validation_fraction": 0.05,
        "validation_batch_size": 16,
        "negatives": 128,
        "inbatch_negatives": 64,
        "grad_accum_steps": 1,
    }
    profile = tmp_path / "training.json"
    profile.write_text(json.dumps(settings))
    return profile

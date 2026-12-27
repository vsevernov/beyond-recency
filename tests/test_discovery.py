import json

import polars as pl
import pytest

from pinnerformer.discovery import (
    discovery_comparison,
    discovery_targets,
    score_discoveries,
)
from pinnerformer.evaluation import DAY


def test_discovery_window_history_and_active_listeners(tmp_path):
    start = 100 * DAY
    # Use a large ID to guard against rounding item identifiers during joins.
    fresh = 2**54 + 1
    rows = [
        (1, fresh, 0, 80),
        (1, fresh, 7 * DAY, 80),
        (1, 2, 0, 101),
        (1, 2, 7 * DAY, 80),  # previously disliked
        (1, 3, 0, 79),
        (1, 3, 8 * DAY, 100),
        (1, 4, 0, 90),
        (1, 4, 7 * DAY - 1, 90),
        (1, 5, 7 * DAY, 90),
        (1, 5, 14 * DAY, 90),  # right endpoint
        (1, 6, 5, 90),
        (1, 6, 5, 90),  # duplicate
        (2, 1, 1, None),  # active even without a qualifying listen
        (4, 7, 0, 80),
        (4, 7, 8 * DAY, 80),  # user outside the split
    ]
    schema = ["uid", "item_id", "timestamp", "played_ratio_pct"]
    paths = {}
    for name, data in (
        ("listen", rows),
        ("dislike", [(1, 2, -80 * DAY, None), (2, fresh, -1, None)]),
        ("like", [(3, 1, 1, None)]),
    ):
        path = tmp_path / f"{name}.parquet"
        pl.DataFrame(data, schema=schema, orient="row").with_columns(
            pl.col("timestamp") + start
        ).write_parquet(path)
        paths[name] = str(path)
    spec = {
        "user": "uid",
        "item": "item_id",
        "time": "timestamp",
        "events": {"dislike": False, "like": True, "listen": True},
        "sources": [
            {"event": name, "path": path, "attributes": ["played_ratio_pct"]}
            for name, path in paths.items()
        ],
    }
    split = {"cutoff": start, "evaluation": ["1", "2", "3"]}
    active, cohort = discovery_targets(spec, split, 14)
    assert active == {"1": {str(fresh)}, "2": set()}
    assert cohort["evaluated_users"] == 3 and cohort["active_listeners"] == 2
    assert cohort["listens_missing_ratio"] == 1
    with pytest.raises(ValueError, match="seven days"):
        discovery_targets(spec, split, 7)
    spec["sources"][0]["attributes"] = []
    with pytest.raises(ValueError, match="played_ratio_pct"):
        discovery_targets(spec, split, 14)


def test_exclusive_discovery_and_paired_denominator(tmp_path):
    active = {
        "1": {"a", "b"},
        "2": {"a", "b"},
        "3": {"outside"},
        "4": set(),
        "5": {"a", "b"},
    }
    catalog = {"a", "b", "x", "y"}
    users = set(active) | {"likes-only"}

    def save(mode, rankings, slots):
        rows = []
        for user, ranking, lists in zip(sorted(users), rankings, slots, strict=True):
            rows.append(
                json.dumps(
                    {
                        "user": user,
                        "ranking": list(ranking),
                        "targets": {"all": sorted(active.get(user, set()) | {"x"})},
                        "interests": {"slot_rankings": lists},
                    }
                )
            )
        path = tmp_path / mode
        path.write_text("\n".join(reversed(rows)))
        return path

    split_slots = [["a", "x"], ["b", "y"]]
    merged_slots = [["a", "b"], ["b", "y"]]
    slots = [
        split_slots,
        merged_slots,
        split_slots,
        split_slots,
        split_slots,
        split_slots,
    ]
    multi = save("multi", ["ab", "ab", "xy", "xy", "ax", "xy"], slots)
    single = save("single", ["xy"] * len(users), slots)
    single_hits, _ = score_discoveries(single, active, catalog, users, 2, multi=False)
    multi_hits, contribution = score_discoveries(
        multi, active, catalog, users, 2, multi=True
    )
    # Shared slot hits and exclusive hits outside the served list earn no two-slot credit.
    assert contribution == {
        "eligible_users": 3,
        "users_with_hits_from_two_slots": 1,
        "fraction": 1 / 3,
    }
    paired = discovery_comparison(single_hits, multi_hits, 42)
    assert paired["users"] == 5 and paired["unchanged"] == 2
    assert paired["single_mean"] == 0 and paired["multi_mean"] == paired["delta"] == 600
    assert paired["ci95"][0] <= 600 <= paired["ci95"][1]
    with pytest.raises(ValueError, match="users disagree"):
        score_discoveries(multi, active, catalog, users | {"missing"}, 2, multi=True)

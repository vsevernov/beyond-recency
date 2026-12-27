"""Evaluate previously unseen tracks that listeners play substantially a week apart."""

import polars as pl

from .compare import paired_summary, ranking_records
from .evaluation import DAY
from .events import scan_sources
from .interest_metrics import exclusive_items

MIN_PERCENT = 80
MIN_GAP_DAYS = 7


def discovery_targets(spec, split, test_days):
    """Use every pre-cutoff event for novelty and retain all active evaluated listeners."""
    if test_days <= MIN_GAP_DAYS:
        raise ValueError("Repeat discovery needs a test window longer than seven days")
    if "listen" not in spec["events"] or not spec["events"]["listen"]:
        raise ValueError("Repeat discovery requires listen events as positive targets")
    users = pl.Series("user_id", split["evaluation"], dtype=pl.String)
    events = scan_sources(spec).filter(pl.col("user_id").is_in(users.implode()))
    listen_id = list(spec["events"]).index("listen") + 1
    cutoff = split["cutoff"]
    timestamp = pl.col("timestamp")
    keys = ["user_id", "track_id"]
    listens = (
        events.filter(
            timestamp.is_between(cutoff, cutoff + test_days * DAY, closed="left"),
            pl.col("event_type_id") == listen_id,
        )
        .select(*keys, "timestamp", "played_ratio_pct")
        .collect(engine="streaming")
    )
    if listens.height and listens["played_ratio_pct"].null_count() == listens.height:
        raise ValueError("Repeat discovery requires played_ratio_pct on test listens")
    active = {uid: set() for uid in listens["user_id"].unique()}
    repeats = (
        listens.filter(pl.col("played_ratio_pct") >= MIN_PERCENT)
        .group_by(keys)
        .agg((timestamp.max() - timestamp.min()).alias("span"))
        .filter(pl.col("span") >= MIN_GAP_DAYS * DAY)
        .select(keys)
    )
    if not repeats.is_empty():
        seen = (
            events.filter(timestamp < cutoff)
            .select(keys)
            .join(repeats.lazy(), on=keys, how="semi")
            .unique()
        )
        novel = (
            repeats.lazy().join(seen, on=keys, how="anti").collect(engine="streaming")
        )
        for uid, track in novel.iter_rows():
            active[uid].add(track)
    return active, {
        "cutoff": cutoff,
        "test_days": test_days,
        "min_played_ratio_pct": MIN_PERCENT,
        "min_gap_days": MIN_GAP_DAYS,
        "evaluated_users": len(users),
        "active_listeners": len(active),
        "listens": listens.height,
        "listens_missing_ratio": listens["played_ratio_pct"].null_count(),
    }


def score_discoveries(path, active, catalog, users, k, *, multi):
    hits = {}
    eligible = two_slots = 0
    seen = set()
    for uid, ranking, truth, details in ranking_records(path, k, catalog):
        seen.add(uid)
        if uid not in active:
            continue
        targets = active[uid]
        if not targets.issubset(truth["all"]):
            raise ValueError(
                "Raw discovery targets disagree with saved future positives"
            )
        matched = targets.intersection(ranking)
        hits[uid] = 1000 * bool(matched)
        if multi and len(targets & catalog) >= 2:
            if not details or len(details.get("slot_rankings", [])) < 2:
                raise ValueError("Repeat discovery requires saved per-slot rankings")
            lists = [set(items[:k]) for items in details["slot_rankings"]]
            exclusive = exclusive_items(lists, matched)
            eligible += 1
            two_slots += sum(bool(items) for items in exclusive) >= 2
    if seen != users:
        raise ValueError(
            "Saved ranking users disagree with the prepared evaluation split"
        )
    return hits, {
        "eligible_users": eligible,
        "users_with_hits_from_two_slots": two_slots,
        "fraction": two_slots / eligible if eligible else None,
    }


def discovery_comparison(baseline, multi, seed):
    return paired_summary(
        [(baseline[u], multi[u]) for u in sorted(baseline)], len(baseline), seed
    )

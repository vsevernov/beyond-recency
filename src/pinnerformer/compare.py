"""Paired comparison from saved recommendations, without retraining."""

import argparse
import json
import random
from pathlib import Path
from statistics import fmean

from .datasets import TRAIN_MODES as OBJECTIVES
from .interest_metrics import INTEREST_METRICS, interest_scores
from .ranking_metrics import (
    DEFAULT_TOP_K,
    GROUP_METRICS,
    JOINT_METRICS,
    METRICS,
    RECALL_SLICES,
    RETURN_SLICES,
    ranking_scores,
)


def _snapshot(directory, name):
    path = directory / name
    return json.loads(path.read_text()) if path.is_file() else None


def ranking_records(path, k, catalog):
    users = set()
    with path.open() as f:
        for line in f:
            row = json.loads(line)
            uid, ranking = row["user"], row["ranking"]
            if uid in users:
                raise ValueError("Duplicate user in saved rankings")
            users.add(uid)
            if len(set(ranking)) != len(ranking):
                raise ValueError("Duplicate track in saved ranking")
            if catalog is not None and any(t not in catalog for t in ranking):
                raise ValueError("Saved ranking contains a track outside its catalog")
            if len(ranking) < k and (
                not ranking or catalog is None or len(ranking) != len(catalog)
            ):
                raise ValueError("Requested k exceeds the saved ranking length")
            yield uid, ranking[:k], row["targets"], row.get("interests")


def recalls(path, key, k):
    catalog = _snapshot(path.parent, "catalog.json")
    catalog = set(catalog) if catalog is not None else None
    result = {}
    for uid, ranking, targets, _ in ranking_records(path, k, catalog):
        truth = frozenset(targets[key])
        result[uid] = (truth, len(truth.intersection(ranking)))
    return result


def _paired_scores(path, metric, key, k, catalog, groups):
    if metric == "recall":
        target_keys = (key,)
    elif metric.startswith("next_"):
        target_keys = ("next",)
    elif metric in JOINT_METRICS:
        target_keys = ("recent", "returning")
    elif metric in RETURN_SLICES:
        target_keys = (metric,)
    else:
        target_keys = ("all",)
    result = {}
    for uid, ranking, truth, details in ranking_records(path, k, catalog):
        if any(field not in truth for field in target_keys):
            raise ValueError(
                f"Saved ranking lacks targets for {metric}; regenerate with the current preparation"
            )
        labels = tuple(frozenset(truth[field]) for field in target_keys)
        if metric == "recall":
            targets = labels[0]
            value = (
                len(targets.intersection(ranking)) / len(targets) if targets else None
            )
        elif metric in INTEREST_METRICS:
            if details is None:
                raise ValueError(
                    f"{metric} requires per-slot rankings from both models"
                )
            value = interest_scores(details, ranking, truth, catalog, groups).get(
                metric
            )
        else:
            value = ranking_scores(ranking, truth, catalog, groups).get(metric)
        result[uid] = labels, value
    return result


def compare(
    root,
    first,
    second,
    key,
    k,
    seed=42,
    *,
    metric="recall",
    second_dir=None,
    evaluation_groups=None,
    summary=False,
):
    if k <= 0:
        raise ValueError("k must be positive")
    if metric not in (*METRICS, *INTEREST_METRICS):
        raise ValueError(f"Unknown ranking metric: {metric}")
    other = root if second_dir is None else second_dir
    catalog = _snapshot(root, "catalog.json")
    if root != other and (
        catalog is None or catalog != _snapshot(other, "catalog.json")
    ):
        raise ValueError("Paired comparison requires matching saved catalogs")
    if catalog is None and metric != "recall":
        raise ValueError("Ranking metrics require the saved catalog.json")
    catalog = set(catalog) if catalog is not None else None
    groups = None
    if metric in GROUP_METRICS or metric == "two_relevant_slots_groups":
        groups = (
            evaluation_groups
            if evaluation_groups is not None
            else _snapshot(root, "catalog_groups.json")
        )
        if groups is None or (
            evaluation_groups is None
            and root != other
            and groups != _snapshot(other, "catalog_groups.json")
        ):
            raise ValueError(
                "Group metrics require matching saved catalog_groups.json files"
            )
    a = _paired_scores(root / f"{first}.jsonl", metric, key, k, catalog, groups)
    b = _paired_scores(other / f"{second}.jsonl", metric, key, k, catalog, groups)
    if a.keys() != b.keys() or any(a[u][0] != b[u][0] for u in a):
        raise ValueError("Paired comparison requires matching users and targets")
    paired = [
        (value, b[u][1])
        for u, (_, value) in a.items()
        if value is not None and b[u][1] is not None
    ]
    return paired_summary(paired, len(a), seed, summary=summary)


def paired_summary(paired, evaluated_users, seed, *, summary=True):
    """Paired user-bootstrap interval in the units of the supplied scores."""
    diffs = [second - first for first, second in paired]
    result = {"users": len(diffs), "delta": None, "ci95": None}
    if diffs:
        rng = random.Random(seed)
        means = sorted(fmean(rng.choices(diffs, k=len(diffs))) for _ in range(1000))
        result.update(delta=fmean(diffs), ci95=[means[24], means[974]])
    if summary:
        result.update(
            evaluated_users=evaluated_users,
            single_mean=fmean(x for x, _ in paired) if paired else None,
            multi_mean=fmean(y for _, y in paired) if paired else None,
            improved=sum(d > 0 for d in diffs),
            unchanged=sum(d == 0 for d in diffs),
            worsened=sum(d < 0 for d in diffs),
        )
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dataset_dir", type=Path)
    for name in ["first", "second"]:
        p.add_argument(
            name,
            choices=("popularity", *OBJECTIVES, *(x + ".initial" for x in OBJECTIVES)),
        )
    p.add_argument(
        "--second-dir", type=Path, help="Dataset output directory of the second run"
    )
    p.add_argument("--metric", choices=(*METRICS, *INTEREST_METRICS), default="recall")
    p.add_argument(
        "--slice", choices=RECALL_SLICES, help="Recall slice (default: returning)"
    )
    p.add_argument(
        "--k",
        type=int,
        default=DEFAULT_TOP_K,
        help="Number of saved recommendations to compare per user (default: %(default)s)",
    )
    args = p.parse_args()
    if args.slice and args.metric != "recall":
        p.error("--slice applies only to recall")
    result = compare(
        args.dataset_dir,
        args.first,
        args.second,
        args.slice or "returning",
        args.k,
        metric=args.metric,
        second_dir=args.second_dir,
    )
    print(json.dumps(result))


if __name__ == "__main__":
    main()

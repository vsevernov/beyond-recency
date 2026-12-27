"""Per-user full-catalog ranking metrics. Absent scores have no eligible denominator."""

from collections import Counter
from functools import lru_cache
from math import log, log2

DEFAULT_TOP_K = 20

RECALL_SLICES = ("all", "recent", "returning", "new", "unknown")
RETURN_SLICES = ("returning_visible", "returning_catalog_only", "returning_unavailable")
JOINT_METRICS = ("joint_hit", "recent_only", "returning_only", "neither_hit")
GROUP_METRICS = (
    "ranking_group_coverage",
    "target_group_coverage",
    "ild",
    "interest_entropy",
    "subtopic_recall",
    "single_group_recall",
    "two_group_hit",
    "relevant_groups_hit",
    "alpha_ndcg",
)
METRICS = (
    "recall",
    "precision",
    "ndcg",
    "next_hit",
    "next_mrr",
    *JOINT_METRICS,
    *RETURN_SLICES,
    *GROUP_METRICS,
)


def p90_coverage(exposures, catalog_size):
    """Fraction of the full catalog accounting for at least 90% of top-K slots."""
    total = exposures.total()
    if not total or not catalog_size:
        return None
    cumulative = 0
    for size, count in enumerate(sorted(exposures.values(), reverse=True), 1):
        cumulative += count
        if 10 * cumulative >= 9 * total:
            return size / catalog_size


@lru_cache(maxsize=32)
def discounts(k):
    return tuple(1 / log2(rank + 1) for rank in range(1, k + 1))


def group_scores(ranking, relevant, groups, weights):
    scores = {}
    ranked_counts = Counter(groups[t] for t in ranking if t in groups)
    mapped = ranked_counts.total()
    scores["ranking_group_coverage"] = mapped / len(ranking)
    if groups:
        # Parent evaluation ignores unknown groups and assigns an unmapped list zero.
        scores["interest_entropy"] = sum(
            (n / mapped) * log(mapped / n) for n in ranked_counts.values()
        )
    if mapped >= 2:
        same_pairs = sum(n * (n - 1) for n in ranked_counts.values())
        scores["ild"] = 1 - same_pairs / (mapped * (mapped - 1))

    target_counts = Counter(groups[t] for t in relevant if t in groups)
    if relevant:
        scores["target_group_coverage"] = target_counts.total() / len(relevant)
    if not target_counts:
        return scores

    seen = Counter()
    dcg = 0.0
    for item, weight in zip(ranking, weights):
        if item in relevant and item in groups:
            group = groups[item]
            dcg += weight * 0.5 ** seen[group]
            seen[group] += 1
    if len(target_counts) == 1:
        scores["single_group_recall"] = float(bool(seen))
        return scores

    scores["relevant_groups_hit"] = len(seen)
    scores["subtopic_recall"] = len(seen) / len(target_counts)
    scores["two_group_hit"] = float(len(seen) >= 2)
    # One group per item: the ideal takes one item from each group before any
    # second item, then one from each group with two targets, and so on.
    remaining = list(target_counts.values())
    start = 0
    gain = 1.0
    ideal = 0.0
    while remaining and start < len(weights):
        end = min(start + len(remaining), len(weights))
        ideal += gain * sum(weights[start:end])
        remaining = [count - 1 for count in remaining if count > 1]
        start = end
        gain *= 0.5
    scores["alpha_ndcg"] = dcg / ideal
    return scores


def ranking_scores(ranking, truth, catalog, groups=None):
    """Score one nonempty, unique top-K. Catalog and groups are shared across users."""
    if not ranking or len(set(ranking)) != len(ranking):
        raise ValueError("Expected a nonempty ranking of distinct items")
    relevant = set(truth["all"])
    if not relevant:
        raise ValueError("Expected at least one future positive")
    hits = relevant.intersection(ranking)
    weights = discounts(len(ranking))
    dcg = sum(w for t, w in zip(ranking, weights) if t in hits)
    scores = {
        "recall": len(hits) / len(relevant),
        "precision": len(hits) / len(ranking),
        "ndcg": dcg / sum(weights[: len(relevant)]),
    }
    if "next" in truth:
        nearest = set(truth["next"])
        if not nearest or not nearest <= relevant:
            raise ValueError(
                "Nearest targets must be a nonempty subset of future positives"
            )
        rank = next((r for r, t in enumerate(ranking, 1) if t in nearest), None)
        scores["next_hit"] = float(rank is not None)
        scores["next_mrr"] = 1 / rank if rank is not None else 0.0

    recent, returning = set(truth["recent"]), set(truth["returning"])
    if not recent.isdisjoint(catalog) and not returning.isdisjoint(catalog):
        found_recent = not hits.isdisjoint(recent)
        found_returning = not hits.isdisjoint(returning)
        scores.update(
            joint_hit=float(found_recent and found_returning),
            recent_only=float(found_recent and not found_returning),
            returning_only=float(found_returning and not found_recent),
            neither_hit=float(not found_recent and not found_returning),
        )
    for key in RETURN_SLICES:
        if truth.get(key):
            targets = set(truth[key])
            scores[key] = len(hits & targets) / len(targets)
    if groups is not None:
        scores.update(
            group_scores(ranking, relevant.intersection(catalog), groups, weights)
        )
    return scores

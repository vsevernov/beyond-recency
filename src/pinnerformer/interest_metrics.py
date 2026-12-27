"""Evidence for within-user slot collapse and complementary held-out retrieval."""

import json
import random
from dataclasses import dataclass
from itertools import combinations
from math import sqrt
from statistics import fmean

NEAR_DUPLICATE_COSINE = 0.99
INTEREST_METRICS = (
    "slot_mean_cosine",
    "slot_max_cosine",
    "near_duplicate_pairs",
    "all_slots_collapsed",
    "slot_topk_jaccard",
    "best_slot_recall",
    "gain_over_best_slot",
    "two_relevant_slots",
    "two_relevant_slots_groups",
)


def different_groups(themes):
    return any(a and b and len(a | b) >= 2 for a, b in combinations(themes, 2))


def exclusive_items(lists, served):
    return [
        served.intersection(items).difference(*lists[:i], *lists[i + 1 :])
        for i, items in enumerate(lists)
    ]


def interest_scores(details, ranking, truth, catalog, groups):
    """All lists have the same item budget. Credit exclusive hits only in the served list."""
    k = len(ranking)
    lists = [set(items[:k]) for items in details["slot_rankings"]]
    cosine = details["pair_cosines"]
    relevant = set(truth["all"])
    served_hits = relevant.intersection(ranking)
    best = max(len(items & relevant) for items in lists) / len(relevant)
    scores = {
        "slot_mean_cosine": fmean(cosine),
        "slot_max_cosine": max(cosine),
        "near_duplicate_pairs": fmean(c >= NEAR_DUPLICATE_COSINE for c in cosine),
        "all_slots_collapsed": float(min(cosine) >= NEAR_DUPLICATE_COSINE),
        "slot_topk_jaccard": fmean(
            len(a & b) / len(a | b) for a, b in combinations(lists, 2)
        ),
        "best_slot_recall": best,
        "gain_over_best_slot": len(served_hits) / len(relevant) - best,
    }
    exclusive = exclusive_items(lists, served_hits)
    for i, hits in enumerate(exclusive):
        scores[f"slot_{i + 1}_exclusive_hit"] = float(bool(hits))
    reachable = relevant & catalog
    if len(reachable) >= 2:
        scores["two_relevant_slots"] = float(sum(map(bool, exclusive)) >= 2)
    if groups is not None and len({groups[t] for t in reachable if t in groups}) >= 2:
        themes = [{groups[t] for t in hits if t in groups} for hits in exclusive]
        scores["two_relevant_slots_groups"] = float(different_groups(themes))
    return scores


def wilson_interval(hits, users):
    if not users:
        return None
    z = 1.959963984540054
    p = hits / users
    den = 1 + z * z / users
    center = (p + z * z / (2 * users)) / den
    radius = z * sqrt(p * (1 - p) / users + z * z / (4 * users * users)) / den
    return [max(0.0, center - radius), min(1.0, center + radius)]


@dataclass
class _UserAudit:
    user: str
    truth: set
    multiple_items: bool
    multiple_groups: bool
    ranking: set
    exclusive: list


def alignment_control(path, catalog, groups, seed):
    """Keep outputs fixed, assign another held-out user's outputs to each target set."""
    users = []
    with path.open() as stream:
        for line in stream:
            row = json.loads(line)
            ranking = set(row["ranking"])
            lists = [set(items) for items in row["interests"]["slot_rankings"]]
            truth = set(row["targets"]["all"])
            reachable = truth & catalog
            groups_present = (
                {groups[t] for t in reachable if t in groups} if groups else set()
            )
            users.append(
                _UserAudit(
                    row["user"],
                    truth,
                    len(reachable) >= 2,
                    len(groups_present) >= 2,
                    ranking,
                    exclusive_items(lists, ranking),
                )
            )
    users.sort(key=lambda user: user.user)
    rng = random.Random(seed)
    rng.shuffle(users)
    n = len(users)
    # Each nonzero offset pairs every user exactly once with a different history.
    offsets = rng.sample(range(1, n), min(32, max(n - 1, 0)))
    counts = {
        "recall": n,
        "two_relevant_slots": sum(u.multiple_items for u in users),
        "two_relevant_slots_groups": sum(u.multiple_groups for u in users),
    }
    matched = dict.fromkeys(counts, 0.0)
    mismatched = dict.fromkeys(counts, 0.0)
    for shift in [0, *offsets]:
        totals = matched if shift == 0 else mismatched
        for i, actual in enumerate(users):
            donor = users[(i + shift) % n]
            totals["recall"] += len(actual.truth & donor.ranking) / len(actual.truth)
            if actual.multiple_items:
                hits = [actual.truth & items for items in donor.exclusive]
                totals["two_relevant_slots"] += sum(map(bool, hits)) >= 2
                if actual.multiple_groups:
                    themes = [
                        {groups[t] for t in items if t in groups} for items in hits
                    ]
                    totals["two_relevant_slots_groups"] += different_groups(themes)
    result = {"seed": seed, "mismatched_assignments": len(offsets)}
    for name, count in counts.items():
        observed = matched[name] / count if count else None
        null = mismatched[name] / (count * len(offsets)) if count and offsets else None
        result[name] = {
            "users": count,
            "matched": observed,
            "mismatched_mean": null,
            "delta": observed - null if null is not None else None,
        }
        if name != "recall":
            result[name]["matched_users_with_hit"] = (
                int(matched[name]) if count else None
            )
            result[name]["matched_wilson_ci95"] = wilson_interval(matched[name], count)
    return result

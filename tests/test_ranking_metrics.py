import csv
import json
from collections import Counter
from fractions import Fraction
from math import log, log2

import polars as pl
import pytest

from pinnerformer.compare import compare
from pinnerformer.evaluation import DAY, evaluation_frames
from pinnerformer.experiment import main
from pinnerformer.ranking_metrics import p90_coverage, ranking_scores


def test_rank_order_and_tied_next_targets():
    catalog = set("EFXY")
    truth = {"all": ["E", "F", "F"], "recent": ["E"], "returning": ["F"], "next": ["E"]}
    scores = ranking_scores(list("XYFE"), truth, catalog)
    assert scores["recall"] == 1
    assert scores["precision"] == 0.5
    assert scores["ndcg"] == pytest.approx((0.5 + 1 / log2(5)) / (1 + 1 / log2(3)))
    assert scores["next_hit"] == 1
    assert scores["next_mrr"] == 0.25
    assert scores["joint_hit"] == 1
    assert "ild" not in scores
    truth["next"] = ["F", "E"]
    assert ranking_scores(list("XYFE"), truth, catalog)["next_mrr"] == 1 / 3


def test_diversity_requires_relevant_items_and_uses_distinct_groups():
    groups = {"a": "pots", "b": "pots", "c": "pots", "d": "shoes", "x": "shoes"}
    catalog = set(groups)
    truth = {"all": list("abcd") + ["unavailable"], "recent": ["a"], "returning": ["d"]}
    scores = ranking_scores(list("abcx"), truth, catalog, groups)
    assert scores["recall"] == 3 / 5
    assert scores["interest_entropy"] == pytest.approx(
        -0.75 * log(0.75) - 0.25 * log(0.25)
    )
    assert scores["ild"] == Fraction(3, 6)
    assert scores["subtopic_recall"] == 0.5
    assert scores["two_group_hit"] == 0
    assert scores["recent_only"] == 1
    ideal = 1 + 1 / log2(3) + 0.5 / 2 + 0.25 / log2(5)
    assert scores["alpha_ndcg"] == pytest.approx((1 + 0.5 / log2(3) + 0.25 / 2) / ideal)
    better = ranking_scores(list("adbc"), truth, catalog, groups)
    assert better["alpha_ndcg"] == pytest.approx(1)
    assert better["subtopic_recall"] == better["two_group_hit"] == 1


def test_unreachable_unknown_and_missing_next_targets():
    truth = {
        "all": ["missing"],
        "recent": ["missing"],
        "returning": [],
        "next": ["missing"],
    }
    scores = ranking_scores(["a"], truth, {"a"}, {})
    assert scores["ndcg"] == scores["next_mrr"] == 0
    assert scores["ranking_group_coverage"] == 0
    assert {"joint_hit", "subtopic_recall", "ild", "alpha_ndcg"}.isdisjoint(scores)
    del truth["next"]
    assert "next_hit" not in ranking_scores(["a"], truth, {"a"})


def test_next_targets_at_positive_timestamp_in_half_open_window():

    rows = [
        (1, "a", 5, 1),
        (1, "a", 10, 0),
        (1, "z", 12, 1),
        (1, "z", 12, 1),
        (1, "out", 12, 1),
        (1, "a", 13, 1),
        (1, "late", 10 + DAY, 1),
        (2, "a", 9, 1),
        (2, "out", 10, 1),
    ]
    raw = pl.DataFrame(
        rows,
        schema=["user_index", "track_id", "timestamp", "is_positive"],
        orient="row",
    ).with_columns(pl.lit(1).alias("event_type_id"))
    catalog = pl.DataFrame({"track_id": ["a"], "track_index": [1]})
    _, truth = evaluation_frames(
        raw.reverse(), catalog, 10, 1, {"track_group": []}, include_next=True
    )
    actual = {
        idx: (set(all_items), nearest) for idx, all_items, nearest in truth.iter_rows()
    }
    assert actual == {1: ({"a", "z", "out"}, ["out", "z"]), 2: ({"out"}, ["out"])}


def test_replay_metrics_without_original_events_or_group_table(
    tmp_path, yambda_data, small_profile
):

    data = yambda_data
    config = data / "yambda-50m.json"
    spec = json.loads(config.read_text())
    spec["groups"] = {"path": "groups.csv", "item": "track", "group": "artist"}
    config.write_text(json.dumps(spec))
    mapping = data / "groups.csv"
    mapping.write_text("track,artist\n" + "".join(f"{i},{i % 4}\n" for i in range(24)))
    prepared = tmp_path / "prep" / "yambda-50m"
    profile = [
        "--training-config",
        str(small_profile),
        "--objectives",
        "aa",
        "--threads",
        "1",
    ]
    main(
        [
            "--dataset",
            str(config),
            "--output",
            str(prepared.parent),
            "--prepare-only",
            *profile,
        ]
    )
    mapping.unlink()
    (data / "yambda-50m.parquet").unlink()
    out = tmp_path / "trained"
    main(["--prepared", str(prepared), "--output", str(out), "--length", "3", *profile])
    result = out / "yambda-50m"
    groups = (
        pl.read_parquet(prepared / "vocabulary.parquet")
        .select("track_id", "track_group")
        .drop_nulls()
    )
    assert dict(groups.iter_rows()) == json.loads(
        (result / "catalog_groups.json").read_text()
    )
    with (result / "ranking_metrics.csv").open() as f:
        summary = {(r["objective"], r["metric"]): r for r in csv.DictReader(f)}
    for method in ("aa", "popularity"):
        rows = [
            json.loads(line)
            for line in (result / f"{method}.jsonl").read_text().splitlines()
        ]
        for r in rows:
            # The test user's first future item is user_id % 3. Later unseen item 99
            # remains a target, but is never included in the earliest timestamp.
            assert r["targets"]["next"] == [str(int(r["user"]) % 3)]
            assert "99" in r["targets"]["all"]
            scores = r["metrics"]
            ranking = r["ranking"]
            nearest = r["targets"]["next"][0]
            rr = 1 / (ranking.index(nearest) + 1) if nearest in ranking else 0
            assert scores["next_mrr"] == rr
            assert scores["ranking_group_coverage"] == 1
        for name in (
            "ndcg",
            "next_hit",
            "next_mrr",
            "joint_hit",
            "ild",
            "subtopic_recall",
            "alpha_ndcg",
            "interest_entropy",
        ):
            values = [r["metrics"][name] for r in rows if name in r["metrics"]]
            report = summary[method, name]
            assert len(values) == int(report["users"])
            assert float(report["mean"]) == pytest.approx(sum(values) / len(values))
    paired = compare(result, "aa", "aa", "all", 3, metric="alpha_ndcg")
    assert paired["users"] > 0 and paired["delta"] == 0

    # Recreate the old preparation contract (no nearest labels, no frozen group map).
    manifest = prepared / "preparation.json"
    manifest.write_text(json.dumps({**json.loads(manifest.read_text()), "version": 1}))
    output = tmp_path / "unsupported-version"
    with pytest.raises(SystemExit):
        main(["--prepared", str(prepared), "--output", str(output), *profile])
    assert not output.exists()


def test_comparison_recomputes_at_k_and_rejects_mismatched_truth(tmp_path):

    other = tmp_path / "second"
    other.mkdir()
    truth = {"all": ["A", "B"], "next": ["B"], "recent": ["A"], "returning": ["B"]}
    for path, ranking in [(tmp_path, ["A", "B"]), (other, ["B", "A"])]:
        (path / "catalog.json").write_text(json.dumps(["A", "B"]))
        (path / "daa.jsonl").write_text(
            json.dumps({"user": "u", "ranking": ranking, "targets": truth})
        )
    assert (
        compare(tmp_path, "daa", "daa", "all", 1, metric="next_mrr", second_dir=other)[
            "delta"
        ]
        == 1
    )
    assert (
        compare(tmp_path, "daa", "daa", "all", 2, metric="next_mrr", second_dir=other)[
            "delta"
        ]
        == 0.5
    )
    truth["next"] = ["A"]
    (other / "daa.jsonl").write_text(
        json.dumps({"user": "u", "ranking": ["B", "A"], "targets": truth})
    )
    with pytest.raises(ValueError, match="matching users and targets"):
        compare(tmp_path, "daa", "daa", "all", 1, metric="next_hit", second_dir=other)


def test_partial_metadata_and_return_visibility_use_the_evaluated_input(tmp_path):
    from types import SimpleNamespace

    from pinnerformer.experiment import ranked_users

    hist = pl.DataFrame(
        {
            "user_index": [7] * 3,
            "timestamp": [1, 3, 3],
            "track_index": [1, 3, 2],
            "event_type_id": [1] * 3,
            "is_organic": [0] * 3,
        }
    )
    hist.write_parquet(tmp_path / "input.parquet")
    truth = {"all": list("abcy"), "returning": list("abcy"), "recent": []}
    (tmp_path / "targets.jsonl").write_text(json.dumps([7, "u", truth]))
    catalog = list("abc")
    [(uid, items, truth)] = ranked_users(
        [tmp_path], None, catalog, list("ca"), SimpleNamespace(length=1)
    )
    assert uid == "u"
    assert truth["returning_visible"] == ["c"]
    assert truth["returning_catalog_only"] == ["a", "b"]
    assert truth["returning_unavailable"] == ["y"]
    scores = ranking_scores(items, truth, set(catalog), {"a": "g", "b": "g"})
    assert scores["returning_visible"] == 1
    assert scores["returning_catalog_only"] == 0.5
    assert scores["returning_unavailable"] == 0
    assert scores["single_group_recall"] == 1
    assert scores["target_group_coverage"] == 2 / 3
    assert scores["ranking_group_coverage"] == 0.5
    assert "ild" not in scores and "subtopic_recall" not in scores


def test_parent_catalog_and_entropy_conventions():
    assert p90_coverage(Counter(a=9, b=1), 20) == 1 / 20
    assert p90_coverage(Counter(a=8, b=1, c=1), 20) == 2 / 20
    assert p90_coverage(Counter(), 20) is None
    truth = {"all": ["a"], "recent": [], "returning": []}
    for mapping, expected in [({"a": "g", "b": "h"}, log(2)), ({"c": "g"}, 0.0)]:
        assert ranking_scores(list("abz"), truth, set("abcz"), mapping)[
            "interest_entropy"
        ] == pytest.approx(expected)

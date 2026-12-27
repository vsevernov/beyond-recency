import json
from types import SimpleNamespace

import pytest
import torch
from torch.nn import functional as F

from pinnerformer.clearml_export import read_summary
from pinnerformer.compare import compare
from pinnerformer.diagnostics import ValidationRanking
from pinnerformer.experiment import catalog_rankings, main
from pinnerformer.interest_metrics import alignment_control, interest_scores
from pinnerformer.loss import sampled_softmax
from pinnerformer.model import PinnerFormer
from pinnerformer.multi_interest import supervised_anchors
from pinnerformer.training import encode


def history(ids):
    items = torch.tensor([ids])
    times = torch.arange(1, len(ids) + 1).mul(10)[None]
    return {
        "track_indices": items,
        "track_group_indices": torch.zeros_like(items),
        "is_organic": torch.full_like(items, -1),
        "event_type_ids": items.ne(0).long(),
        "seq_mask": items.ne(0),
        "timestamps": times,
        "time_since_previous": times.clamp_max(10),
    }


@pytest.mark.parametrize("mode", ["query_tokens", "per_anchor"])
@pytest.mark.parametrize("training", [False, True])
def test_prefix_equivalence_group_isolation_padding_and_shared_weights(mode, training):
    torch.manual_seed(41)
    m = PinnerFormer(
        9,
        1,
        8,
        8,
        num_layers=2,
        num_heads=2,
        dropout=0,
        interest_mode=mode,
        num_interests=3,
    ).train(training)
    batch = history([1, 2, 3, 4, 5, 0])
    # Include a trained (nonidentity) per-anchor branch in the causality check.
    with torch.no_grad():
        if mode == "per_anchor":
            m.interest_head.prefix_attention.out_proj.weight.normal_(std=0.2)
        anchors = torch.tensor([[3, 1]])
        combined = encode(m, batch, anchors=anchors)
        assert combined.shape == (1, 2, 3, 8)
        for i, anchor in enumerate(anchors[0].tolist()):
            prefix = {key: value[:, : anchor + 1] for key, value in batch.items()}
            torch.testing.assert_close(
                combined[:, i], encode(m, prefix)[:, 0], atol=2e-6, rtol=1e-5
            )
        changed = encode(m, history([1, 2, 8, 6, 9, 0]), anchors=anchors)
        torch.testing.assert_close(combined[:, 1], changed[:, 1])
        assert not torch.allclose(combined[:, 0], changed[:, 0])
    out = encode(m, batch, anchors=anchors)
    out[..., 0].sum().backward()
    queries = m.interest_queries if mode == "query_tokens" else m.interest_head.probes
    assert queries.shape == (3, 8) and queries.grad.norm(dim=1).min() > 0


def test_anchor_cap_keeps_latest_valid_label_and_all_aa_targets():
    mask = torch.zeros(3, 7, 2, dtype=torch.bool)
    mask[0, [0, 2, 4, 6], :] = True
    mask[1, 3, 1] = True
    anchors, valid = supervised_anchors(mask, 2, 55)
    assert set(anchors[0].tolist()) <= {0, 2, 4, 6} and 6 in anchors[0].tolist()
    assert anchors[1][valid[1]].tolist() == [3]
    assert not valid[2].any()
    assert supervised_anchors(mask, 1, 55)[0][0].tolist() == [6]
    for a, b in zip((anchors, valid), supervised_anchors(mask, 2, 55)):
        assert torch.equal(a, b)
    all_anchors, live = supervised_anchors(mask, None, 55)
    assert all_anchors[0][live[0]].tolist() == [0, 2, 4, 6]


def test_max_loss_uses_independent_winner_for_each_candidate_and_aa_label():
    lookup = torch.tensor(
        [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [-1.0, 0.0], [0.0, -1.0]]
    )
    model = SimpleNamespace(
        num_tracks=4,
        log_temp=torch.tensor(0.0),
        get_track_embeddings=lambda ids: lookup[ids],
    )
    q = torch.eye(2).reshape(1, 1, 2, 2).requires_grad_()
    batch = {
        "targets": torch.tensor([[[1, 2]]]),
        "targets_mask": torch.tensor([[[True, True]]]),
        "user_index": torch.tensor([4]),
        "negatives": torch.tensor([1, 3, 4]),
        "user_positives": torch.tensor([[1, 2]]),
    }
    loss = sampled_softmax(model, q, batch, 0, inbatch_negatives=0)
    torch.testing.assert_close(
        loss, -F.log_softmax(torch.tensor([1.0, 0.0, 0.0]), dim=0)[0]
    )
    loss.backward()
    assert q.grad.isfinite().all() and (q.grad.abs().sum(-1) > 0).all()
    batch["targets_mask"].zero_()
    assert sampled_softmax(model, q, batch, 0).item() == 0


def test_stable_max_retrieval_across_blocks_and_duplicate_slots():
    table = torch.tensor(
        [[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [0.0, 1.0], [1.0, 0.0], [-1.0, 0.0]]
    )
    model = SimpleNamespace(get_track_embeddings=lambda ids: table[ids])
    q = torch.eye(2)[None]
    for block in (1, 2, 5):
        ids = catalog_rankings(model, q, 5, 3, block)
        assert ids.tolist() == [[[1, 3, 0], [0, 2, 1], [0, 1, 2]]]
        single = catalog_rankings(model, q[:, 0], 5, 3, block)
        duplicated = catalog_rankings(model, q[:, [0, 0]], 5, 3, block)
        assert torch.equal(single[:, 0], duplicated[:, -1])


def test_geometry_and_relevance_have_independent_negative_controls():
    catalog = set("abcdef")
    groups = {"a": "A", "b": "B", "c": "C"}
    truth = {"all": ["a", "b", "out"]}
    collapsed = {"slot_rankings": [["a", "b"], ["a", "b"]], "pair_cosines": [1.0]}
    hits = interest_scores(collapsed, ["a", "b"], truth, catalog, groups)
    assert hits["slot_topk_jaccard"] == hits["all_slots_collapsed"] == 1
    assert hits["two_relevant_slots_groups"] == hits["gain_over_best_slot"] == 0
    details = {"slot_rankings": [["a", "d"], ["b", "e"]], "pair_cosines": [0.0]}
    hits = interest_scores(details, ["a", "b"], truth, catalog, groups)
    assert hits["two_relevant_slots_groups"] == hits["two_relevant_slots"] == 1
    assert hits["gain_over_best_slot"] == pytest.approx(1 / 3)
    assert hits["all_slots_collapsed"] == hits["slot_topk_jaccard"] == 0
    irrelevant = interest_scores(details, ["d", "e"], truth, catalog, groups)
    assert irrelevant["two_relevant_slots_groups"] == 0
    same_theme = interest_scores(
        details, ["a", "b"], {"all": ["a", "b", "c"]}, catalog, dict(groups, b="A")
    )
    assert same_theme["two_relevant_slots_groups"] == 0
    partial = interest_scores(details, ["a", "b"], truth, catalog, {"a": "A"})
    assert "two_relevant_slots_groups" not in partial


def test_alignment_control_preserves_budget_and_never_reuses_same_user(tmp_path):
    path = tmp_path / "rankings.jsonl"

    def record(user, a, b):
        return json.dumps(
            {
                "user": user,
                "ranking": [a, b],
                "targets": {"all": [a, b]},
                "interests": {"slot_rankings": [[a, "x"], [b, "y"]]},
            }
        )

    path.write_text(record("u", "a", "b") + "\n" + record("v", "c", "d") + "\n")
    groups = {k: k for k in "abcd"}
    control = alignment_control(path, set(groups), groups, 42)
    for metric in ("two_relevant_slots_groups", "recall"):
        assert (
            control[metric]["matched"] == 1 and control[metric]["mismatched_mean"] == 0
        )
    path.write_text(record("u", "a", "b") + "\n")
    assert (
        alignment_control(path, set(groups), None, 42)["recall"]["mismatched_mean"]
        is None
    )


def test_validation_tied_winners_are_split_equally():
    ranking = ValidationRanking()
    q = torch.eye(2).repeat(2, 1, 1)
    ranking.update_interests(q, torch.tensor([[1.0, 1.0], [0.0, 1.0]]))
    metrics = ranking.values()
    assert metrics["positive_winner_tie_rate"] == 0.5
    assert metrics["positive_slot_1_share"] == 0.25
    assert metrics["dominant_positive_slot_share"] == 0.75


@pytest.mark.parametrize("mechanism", ["query_tokens", "per_anchor"])
def test_cli_checkpoint_and_evidence_for_all_objectives(
    tmp_path, mechanism, yambda_data, small_profile
):

    data = yambda_data
    out = tmp_path / "results"
    main(
        [
            "--dataset",
            str(data / "yambda-50m.json"),
            "--output",
            str(out),
            "--training-config",
            str(small_profile),
            "--num-interests",
            "2",
            "--anchors-per-row",
            "1",
            "--interest-mode",
            mechanism,
            "--logq",
            "--k",
            "3",
        ]
    )
    directory = out / "yambda-50m"
    for objective, file in json.loads(
        (directory / "checkpoints.json").read_text()
    ).items():
        state = torch.load(directory / file, weights_only=True)
        key = (
            "interest_queries"
            if mechanism == "query_tokens"
            else "interest_head.probes"
        )
        assert state[key].shape == (2, 32)
        rows = [
            json.loads(line)
            for line in (directory / f"{objective}.jsonl").read_text().splitlines()
        ]
        assert all(len(r["interests"]["slot_rankings"]) == 2 for r in rows)
        audit = json.loads((directory / f"{objective}.interests.json").read_text())
        assert audit["metrics"]["two_relevant_slots_groups"] == {
            "users": 0,
            "mean": None,
        }
        assert audit["change_since_initialization"]["metric"] == "two_relevant_slots"
        _, metrics, _ = read_summary(directory, objective + ".initial")
        if mechanism == "per_anchor":
            assert metrics["all_slots_collapsed"][1] == 1
        assert compare(
            directory,
            objective + ".initial",
            objective,
            "all",
            2,
            metric="slot_topk_jaccard",
        )["users"] == len(rows)

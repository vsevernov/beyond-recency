import json

import polars as pl
import pytest
import torch
from torch.nn import functional as F

from pinnerformer.compare import compare
from pinnerformer.datasets import PinnerFormerInferenceDataset
from pinnerformer.evaluation import DAY, split_events
from pinnerformer.loss import sampled_softmax
from pinnerformer.model import PinnerFormer


def test_candidate_normalization_uses_raw_vector_width():
    raw = torch.tensor([[1.0, -2.0, 4.0], [11.0, 8.0, 14.0]])
    model = PinnerFormer(2, 1, width=8, pretrained_tracks=(torch.arange(3), raw))
    ids = torch.tensor([1, 2])
    torch.testing.assert_close(model.lookup_tracks(ids), raw)
    candidates = model.get_track_embeddings(ids)
    # LayerNorm removes the per-track offset before the two linear layers.
    torch.testing.assert_close(candidates[0], candidates[1])


def test_candidate_mlp_checkpoint_preserves_scores():
    raw = torch.tensor([[1.0, 2.0, 3.0], [2.0, 3.0, 4.0]])
    pretrained = (torch.arange(3), raw)
    params = {
        "width": 8,
        "pretrained_tracks": pretrained,
    }
    model = PinnerFormer(2, 1, **params)
    restored = PinnerFormer(2, 1, **params)
    restored.load_state_dict(model.state_dict())
    expected = F.normalize(model.candidate_mlp(model.candidate_input_norm(raw)), dim=-1)
    torch.testing.assert_close(
        restored.get_track_embeddings(torch.tensor([1, 2])), expected
    )


def test_scalar_pretrained_feature_reaches_candidate_mlp():
    raw = torch.tensor([[1.0], [2.0]])
    model = PinnerFormer(2, 1, width=8, pretrained_tracks=(torch.arange(3), raw))
    assert model.candidate_input_norm is None
    torch.testing.assert_close(
        model.get_track_embeddings(torch.tensor([1, 2])),
        F.normalize(model.candidate_mlp(raw), dim=-1),
    )


def test_loss_groups_repeated_user_rows_and_masks_their_other_labels():
    model = PinnerFormer(5, 1, width=4)
    with torch.no_grad():
        model.track_embeddings.weight[1:].copy_(
            torch.tensor(
                [[1, 0, 0, 0], [0, 1, 0, 0], [-1, 0, 0, 0], [0, -1, 0, 0], [0, 0, 1, 0]]
            )
        )
    q = torch.tensor(
        [[[1.0, 0.0, 0.0, 0.0]], [[0.0, 1.0, 0.0, 0.0]], [[0.0, 1.0, 0.0, 0.0]]]
    )
    batch = {
        "user_index": torch.tensor([17, 17, 23]),
        "targets": torch.tensor([[1], [2], [3]]),
        "targets_mask": torch.ones(3, 1, dtype=torch.bool),
        "negatives": torch.tensor([2, 4, 5]),
        "user_positives": torch.tensor([[4], [0], [5]]),
    }
    # Users 17 and 23 each get half the weight. Counts include duplicate
    # negatives. For row 0, track 4 is a known positive only in its history.
    row_logits = [[1.0, 0.0, -1.0], [1.0, -1.0, 0.0, 0.0], [0.0, 1.0, -1.0, 0.0, 1.0]]
    rows = [-F.log_softmax(torch.tensor(row), 0)[0] for row in row_logits]
    expected = ((rows[0] + rows[1]) / 2 + rows[2]) / 2
    torch.testing.assert_close(sampled_softmax(model, q, batch, 0), expected)


def test_empty_target_batch_has_differentiable_zero_loss():
    model = PinnerFormer(3, 1, width=4)
    query = torch.randn(1, 1, 4, requires_grad=True)
    batch = {
        "user_index": torch.tensor([3]),
        "targets": torch.zeros(1, 1, dtype=torch.long),
        "targets_mask": torch.zeros(1, 1, dtype=torch.bool),
        "negatives": torch.tensor([2]),
        "user_positives": torch.tensor([[0]]),
    }
    loss = sampled_softmax(model, query, batch, 0)
    assert loss.item() == 0
    loss.backward()
    assert query.grad.abs().sum() == 0


def test_native_yambda_timestamp_seconds_survive_model_dataset():
    frame = pl.DataFrame(
        {
            "user_index": [1, 1],
            "timestamp": pl.Series([100_000, 100_013], dtype=pl.UInt32),
            "track_index": [1, 2],
            "event_type_id": [1, 1],
            "is_positive": [1, 1],
            "is_organic": [0, 1],
            "track_group_index": [0, 0],
        }
    )
    row = PinnerFormerInferenceDataset(frame, max_seq_len=2)[0]
    assert row["timestamps"].tolist() == [[100_000, 100_013]]
    assert row["time_since_previous"].tolist() == [[0, 13]]


@pytest.mark.parametrize("cutoff", [6 * DAY, None])
def test_evaluation_coverage_includes_observed_nonpositive_events(cutoff):
    rows = [
        (u, "a", d * DAY, 1 if d < 8 else 2, int(d < 8))
        for u in ["x", "y"]
        for d in (1, 2, 3, 4, 5, 7, 8)
    ]
    frame = pl.DataFrame(
        rows,
        schema=["user_id", "track_id", "timestamp", "event_type_id", "is_positive"],
        orient="row",
    )
    _, _, targets, _, _, actual_cutoff, _ = split_events(
        frame, cutoff, seed=42, test_days=2
    )
    assert actual_cutoff == 6 * DAY
    assert targets["targets"].to_list() == [["a"]]


def test_compare_accepts_full_small_catalog_and_detects_duplicate_users(tmp_path):
    (tmp_path / "catalog.json").write_text(json.dumps(["a", "b"]))
    row = json.dumps({"user": "u", "ranking": ["a", "b"], "targets": {"all": ["b"]}})
    for method in ["aa", "daa"]:
        (tmp_path / f"{method}.jsonl").write_text(row + "\n")
    assert compare(tmp_path, "aa", "daa", "all", 10)["delta"] == 0
    (tmp_path / "daa.jsonl").write_text((row + "\n") * 2)
    with pytest.raises(ValueError, match="uplicate"):
        compare(tmp_path, "aa", "daa", "all", 1)

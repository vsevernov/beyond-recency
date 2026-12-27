import json
from pathlib import Path

import polars as pl
import pytest
import torch

from pinnerformer.datasets import PinnerFormerInferenceDataset
from pinnerformer.evaluation import split_events
from pinnerformer.experiment import main
from pinnerformer.model import PinnerFormer
from pinnerformer.track_embeddings import align_track_embeddings, scan_track_embeddings
from pinnerformer.training import encode


def test_frozen_features_and_independent_candidate_encoder():
    tracks = pl.DataFrame({"track_id": ["10", "2", "3", "4"]}).with_row_index(
        "track_index", 1
    )
    vectors = pl.DataFrame(
        {
            "track_id": ["4", "3", "10", "2", "9"],
            "vector": [None, [0.0, 0.0], [2.0, -1.0], [float("nan"), 1.0], [9.0, 3.0]],
        }
    )
    pretrained, info = align_track_embeddings(vectors.lazy(), tracks)
    indices, frozen = pretrained
    assert indices.tolist() == [0, 1, -1, -2, -3]
    torch.testing.assert_close(frozen, torch.tensor([[2.0, -1.0]]))
    assert info == {
        "dimension": 2,
        "catalog_tracks": 4,
        "pretrained_tracks": 1,
        "trainable_fallback_tracks": 3,
        "invalid_vectors": 3,
    }

    torch.manual_seed(42)
    model = PinnerFormer(4, 1, 4, pretrained_tracks=pretrained)
    ids = torch.tensor([0, 1, 2])
    with torch.no_grad():
        model.track_embeddings.weight[1].copy_(torch.tensor([0.0, 1.0]))
    raw = model.lookup_tracks(ids)
    torch.testing.assert_close(raw, torch.tensor([[0.0, 0.0], [2.0, -1.0], [0.0, 1.0]]))
    model.eval()
    history = torch.tensor([[1, 2]])
    zeros = torch.zeros_like(history)

    def query():
        return model.get_users_embeddings(
            history, zeros, zeros + 1, zeros - 1, history > 0, zeros, zeros
        )

    before = query()
    before[..., 0].sum().backward()
    assert model.input_projection.weight.grad.abs().sum() > 0
    assert all(p.grad is None for p in model.candidate_mlp.parameters())
    assert model.track_embeddings.weight.grad.coalesce().indices().tolist() == [[1]]
    assert model.pretrained_track_embeddings.weight.grad is None

    model.zero_grad()
    candidates = model.get_track_embeddings(ids)
    torch.testing.assert_close(candidates.norm(dim=-1), torch.tensor([0.0, 1.0, 1.0]))
    candidates[:, 0].sum().backward()
    assert all(p.grad.abs().sum() > 0 for p in model.candidate_mlp.parameters())
    assert model.input_projection.weight.grad is None
    assert model.pretrained_track_embeddings.weight.grad is None
    with torch.no_grad():
        model.candidate_mlp[-1].bias[0].add_(2.0)
    torch.testing.assert_close(query(), before)
    assert not torch.allclose(model.get_track_embeddings(ids), candidates)


@pytest.mark.parametrize(
    ("ids", "vectors", "message"),
    [
        (["a", "a"], [[1.0], [1.0]], "duplicate"),
        (["a", "b"], [[1.0], [1.0, 2.0]], "inconsistent dimensions"),
        (["x"], [[1.0]], "No nonempty"),
        (["a"], [[0.0]], "No finite, nonzero"),
    ],
)
def test_invalid_embedding_alignment(ids, vectors, message):
    tracks = pl.DataFrame({"track_id": ["a", "b"]}).with_row_index("track_index", 1)
    source = pl.LazyFrame({"track_id": ids, "vector": vectors})
    with pytest.raises(ValueError, match=message):
        align_track_embeddings(source, tracks)


def test_pretrained_study_and_checkpoint_ranking(tmp_path, yambda_data, small_profile):
    data = yambda_data
    vectors = tmp_path / "vectors.parquet"
    pl.DataFrame(
        {
            "item_id": [23, 99, 0],
            "audio_vector": [[1.0, 2.0, -1.0], [8.0] * 3, [-3.0, 4.0, 0.5]],
        },
        schema_overrides={"audio_vector": pl.Array(pl.Float32, 3)},
    ).write_parquet(vectors)
    result = tmp_path / "run"
    main(
        [
            "--dataset",
            str(data / "yambda-50m.json"),
            "--output",
            str(result),
            "--track-embeddings",
            str(vectors),
            "--training-config",
            str(small_profile),
            "--epochs",
            "1",
            "--width",
            "8",
            "--negatives",
            "16",
            "--threads",
            "1",
            "--save-events",
        ]
    )
    output = result / "yambda-50m"
    info = json.loads((output / "track_embeddings.json").read_text())
    assert info["source_vectors_frozen"] is True
    assert info["candidate_encoder"] == "mlp"
    assert (
        info["pretrained_tracks"],
        info["trainable_fallback_tracks"],
        info["vector_column"],
    ) == (2, 22, "audio_vector")
    assert len(list(output.glob("*.pt"))) == 4
    catalog = json.loads((output / "catalog.json").read_text())
    assert "99" not in catalog
    checkpoints = json.loads((output / "checkpoints.json").read_text())
    assert "_pretrained3_" in checkpoints["aa"]
    state = torch.load(output / checkpoints["aa"], weights_only=True)
    frozen = state["pretrained_track_embeddings.weight"]
    torch.testing.assert_close(
        frozen[1:], torch.tensor([[-3.0, 4.0, 0.5], [1.0, 2.0, -1.0]]), rtol=0, atol=0
    )
    indices = state["track_embedding_indices"]
    assert indices[catalog.index("0") + 1] == 1
    assert indices[catalog.index("23") + 1] == 2
    assert indices[catalog.index("22") + 1] < 0

    # Reconstruction uses the checkpoint, catalog and feature metadata alone.
    vectors.unlink()
    events = pl.read_parquet(output / "events.parquet")
    split = json.loads((output / "split.json").read_text())
    _, hist, _, _, held, _, vocab = split_events(events, split["cutoff"], 42)
    restored = PinnerFormer(
        len(catalog),
        1,
        8,
        max_seq_len=64,
        num_layers=2,
        organic_values=vocab["is_organic"],
        pretrained_tracks=(indices, frozen[1:]),
    ).eval()
    restored.load_state_dict(state)
    dataset = PinnerFormerInferenceDataset(hist, max_seq_len=64)
    users = dict(held.select("user_index", "user_id").iter_rows())
    rankings = {
        row["user"]: row["ranking"]
        for row in map(json.loads, (output / "aa.jsonl").read_text().splitlines())
    }
    with torch.inference_mode():
        candidate_vectors = restored.get_track_embeddings(
            torch.arange(1, len(catalog) + 1)
        )
        for sample in dataset:
            query = encode(restored, sample)[0, sample["seq_mask"].sum() - 1]
            top_indices = (candidate_vectors @ query).argsort(
                descending=True, stable=True
            )[:20]
            assert rankings[users[sample["user_index"].item()]] == [
                catalog[i] for i in top_indices
            ]


def test_embedding_schema_rejects_ambiguous_vector_columns(tmp_path, capsys):
    path = tmp_path / "vectors.parquet"
    pl.DataFrame({"item_id": [1], "audio": [[1.0]], "other": [[2.0]]}).write_parquet(
        path
    )
    with pytest.raises(ValueError, match="vector_column"):
        scan_track_embeddings(
            {"path": str(path), "id_column": "item_id", "vector_column": None}
        )
    config = Path(__file__).resolve().parents[1] / "configs" / "yambda-50m.json"
    result = tmp_path / "run"
    with pytest.raises(SystemExit, match="2"):
        main(
            [
                "--dataset",
                str(config),
                "--track-embeddings",
                str(path),
                "--output",
                str(result),
            ]
        )
    assert "vector_column" in capsys.readouterr().err
    assert not result.exists()

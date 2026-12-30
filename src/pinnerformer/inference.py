"""Export retrieval vectors from published checkpoints on their held-out histories."""

import json
import tempfile
from pathlib import Path

import polars as pl
import torch

from .experiment import user_vectors
from .model import PinnerFormer
from .prepared import read_snapshot, read_targets
from .storage import destinations


@torch.inference_mode()
def export_vectors(root, model_dir, name, objective, device):
    reports, _ = destinations(model_dir, False, root)
    output = reports / "inference"
    if output.is_dir():
        print(output, flush=True)
        return
    bundle = model_dir / name
    meta = json.loads((bundle / "model.json").read_text())
    run = json.loads((reports / "run.json").read_text())
    prepared = Path(run["prepared"])
    # Indexed histories are meaningful only with the training catalog and vocabulary.
    for filename, snapshot in (
        ("catalog.json", bundle),
        ("feature_vocab.json", bundle),
        ("preparation.json", reports / name),
    ):
        if read_snapshot(prepared, filename) != json.loads(
            (snapshot / filename).read_text()
        ):
            raise ValueError(
                f"Prepared data differs from the trained model: {filename}"
            )
    catalog = json.loads((bundle / "catalog.json").read_text())
    vocab = json.loads((bundle / "feature_vocab.json").read_text())
    manifest = json.loads((prepared / "preparation.json").read_text())
    weights = torch.load(
        bundle / meta["checkpoints"][objective],
        map_location="cpu",
        weights_only=True,
        mmap=True,
    )
    pretrained = None
    if "track_embedding_indices" in weights:
        pretrained = (
            weights["track_embedding_indices"],
            weights["pretrained_track_embeddings.weight"][1:],
        )
    model = PinnerFormer(
        len(catalog),
        len(meta["events"]),
        **meta["encoder"],
        num_track_groups=len(vocab["track_group"]),
        organic_values=vocab["is_organic"],
        num_surfaces=len(vocab.get("surface", [])),
        pretrained_tracks=pretrained,
    )
    model.load_state_dict(weights, assign=True)
    model.to(device).eval()
    del weights, pretrained
    torch.set_num_threads(run["threads"])
    with tempfile.TemporaryDirectory(dir=reports) as tmp:
        staged = Path(tmp) / "inference"
        (staged / "items").mkdir(parents=True)
        (staged / "users").mkdir()
        for start in range(0, len(catalog), 4096):
            ids = catalog[start : start + 4096]
            indices = torch.arange(start + 1, start + len(ids) + 1, device=device)
            vectors = model.get_track_embeddings(indices).cpu().numpy()
            pl.DataFrame({"item_id": ids, "embedding": vectors}).write_parquet(
                staged / "items" / f"{start}.parquet"
            )
        for bucket in manifest["evaluation_buckets"]:
            part = prepared / "evaluation-shards" / f"bucket={bucket}"
            users = {idx: uid for idx, uid, _ in read_targets(part)}
            history = pl.read_parquet(part / "input.parquet")
            rows = []
            for ids, vectors in user_vectors(
                model, history, users, run["length"], run["batch_size"]
            ):
                if vectors.ndim == 2:
                    vectors = vectors.unsqueeze(1)
                rows.append(
                    pl.DataFrame({"user_id": ids, "embeddings": vectors.cpu().numpy()})
                )
            pl.concat(rows).write_parquet(staged / "users" / f"{bucket}.parquet")
        staged.rename(output)
    print(output, flush=True)

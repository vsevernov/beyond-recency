# Data layout

After [setting up the environment](../README.md#set-up-a-fresh-clone), run `make data` from the repository root to download Yambda 50M and prepare the split. To download only the raw files, run `download-yambda --size 50m`. For 500M, use `make data SIZE=500m` or `download-yambda --size 500m`. The downloader keeps each release under its own directory in `data/raw/yambda/`.

```text
data/
  raw/yambda/
    {50m,500m}/{listens,likes,dislikes,unlikes,undislikes}/*.parquet
    {50m,500m}/multi_event/multi_event.parquet
    embeddings.parquet          # optional, keyed by item_id
    item_artists.parquet        # optional track-to-artist map for evaluation
  prepared/yambda-50m/len256-buckets4/
    preparation.json                       # effective split settings, feature values, bucket counts
    vocabulary.parquet                     # track_index (1-based), track_id, optional track_group
    users.parquet                          # user_id and split (train, validation, evaluation)
    training-shards/bucket=*/              # indexed event histories in Parquet
    evaluation-shards/bucket=*/            # input.parquet and targets.parquet
models/<dataset>/<objective>__<settings>/  # inference bundle
```

The downloader creates the requested directories. For manual imports, preserve the release and file layout above. Listen files contain `uid`, `item_id` and integer `timestamp` in seconds. The optional embeddings file contains `item_id` and a numeric vector column. A file with several vector columns requires an explicit `vector_column` in the dataset configuration. The trainer writes the number of covered tracks and the number using learned fallback vectors into each pretrained run.

Choose `configs/yambda-50m.json` or `configs/yambda-500m.json`. Both include all five event types. Set the shared `prepared_dir` in `configs/pinnerformer.json` (relative paths start at the repository root). The vocabulary is generated from training data. Token 0 is reserved for padding. Each positive token is the row index used by the model’s track embeddings. Use the explicit `track_index` column when joining tracks. The directory name records history length and bucket count. Changes to other split inputs trigger a rebuild in place on the next `make data`. Use the same prepared directory to compare model architectures and track representations. The standard commands are in the [project README](../README.md#run-a-yambda-experiment).

The checkout stores static experiment definitions in `configs/`. A prepared split references its definition by path and digest. Model bundles include the catalog and feature vocabulary used by their checkpoints. Evaluation reports are stored under `$XDG_STATE_HOME/beyond-recency/runs/` (default `~/.local/state/beyond-recency/runs/`).

On an existing split with the same inputs, `make data` converts the old JSON tables in a staging directory before publishing the new layout. Training and inference can still read the previous layout. Portable model bundles and external reports carry their own vocabulary snapshots.

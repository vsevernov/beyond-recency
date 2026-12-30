# Data layout

After [setting up the environment](../README.md#set-up-a-fresh-clone), run `make data` from the repository root to download Yambda 50M and prepare the split. To download only the raw files, run `download-yambda --size 50m`. For 500M, use `make data SIZE=500m` or `download-yambda --size 500m`. The downloader keeps each release under its own directory in `data/raw/yambda/`.

```text
data/
  raw/yambda/
    {50m,500m}/{listens,likes,dislikes,unlikes,undislikes}/*.parquet
    {50m,500m}/multi_event/multi_event.parquet
    embeddings.parquet          # optional, keyed by item_id
    item_artists.parquet        # optional track-to-artist map for evaluation
  raw/taobao/UserBehavior.csv               # headerless original release
  prepared/<dataset>/len256-buckets4/
    events.parquet                         # one row per original action
    preparation.json                       # effective split settings, feature values, bucket counts
    vocabulary.parquet                     # track_index (1-based), track_id, optional track_group
    users.parquet                          # user_id and split (train, validation, evaluation)
    training-shards/bucket=*/              # indexed event histories in Parquet
    evaluation-shards/bucket=*/            # input.parquet and targets.parquet
models/<dataset>/<objective>__<settings>/  # inference bundle
```

The downloader creates the requested directories. For manual imports, preserve the release and file layout above. Listen files contain `uid`, `item_id` and integer `timestamp` in seconds. The optional embeddings file contains `item_id` and a numeric vector column. For the Yambda pair `embed` and `normalized_embed`, the trainer uses `normalized_embed` by default. Set `track_embeddings.vector_column` to `embed` in the dataset configuration to use the original vectors. Other files with multiple vector columns require an explicit selection. The trainer writes the number of covered tracks and the number using learned fallback vectors into each pretrained run.

Choose `configs/yambda-50m.json` or `configs/yambda-500m.json`. Both include all five event types. Set the shared `prepared_dir` in `configs/pinnerformer.json` (relative paths start at the repository root). The vocabulary is generated from training data. Token 0 is reserved for padding. Each positive token is the row index used by the model’s track embeddings. Use the explicit `track_index` column when joining tracks. The directory name records history length and bucket count. Changes to other split inputs trigger a rebuild in place on the next `make data`. Use the same prepared directory to compare model architectures and track representations. The standard commands are in the [project README](../README.md#run-a-yambda-experiment).

The checkout stores static experiment definitions in `configs/`. A prepared split references its definition by path and digest. Model bundles include the catalog and feature vocabulary used by their checkpoints. Evaluation reports are stored under `$XDG_STATE_HOME/beyond-recency/runs/` (default `~/.local/state/beyond-recency/runs/`).

On an existing split with the same inputs, `make data` converts the old JSON tables in a staging directory before publishing the new layout. Training and inference can still read the previous layout. Portable model bundles and external reports carry their own vocabulary snapshots.


## Shared event table

| Column | Meaning |
|---|---|
| `dataset`, `user_id`, `item_id` | Dataset name and source identifiers as strings. The dataset scopes both IDs and event-type indices. |
| `category_id` | Nullable group ID. Taobao supplies a product category. Standard Yambda supplies no genre. A configured item-to-group mapping can supply a group with a documented meaning. |
| `timestamp` | Integer seconds on the source time scale. Taobao uses Unix time. Yambda uses its own time origin. |
| `event_type`, `event_type_id`, `is_positive` | Original action name, dataset-local embedding index and configured target eligibility. Context-only actions have their own embeddings. |
| `surface`, `is_organic` | Optional interaction surface and separate native Yambda organic flag. A source may set `surface_column` in its dataset JSON when its surface field has another name. |
| `played_ratio_pct`, `track_length_seconds`, `listen_seconds` | Original Yambda measurements plus derived played seconds. Missing values stay null in Parquet. |
| `source__<name>` | Additional source columns outside the configured fields retain their values and source types. |

The split indexes the full table for the existing encoder. Item, category and optional surface vocabularies are fitted on pre-cutoff optimization histories. Missing or unseen categories and surfaces use embedding row zero. A real surface seen in training activates a separate learned embedding in the history encoder. Model bundles save its vocabulary and weights for inference. The supplied Taobao release has no surface or playback measurements. Standard Yambda uses its organic flag to represent whether an interaction was organic.

For inline categories, the encoder receives the category recorded on each action. An item with conflicting recorded categories stays eligible for item retrieval and receives no item-level category credit. Category metrics count exact future item hits with known categories. The original raw tables, auxiliary metadata and optional source item vectors stay in their source directories.

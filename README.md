# Beyond Recency

Compare four PinnerFormer training objectives on Yambda 50M or 500M. Each run uses the same five action types in history. Future listens and likes are eligible targets. Dislikes, unlikes and undislikes provide context.

## Set up a fresh clone

On macOS or Linux, install Git, Make and [uv](https://docs.astral.sh/uv/getting-started/installation/). Clone the repository, then run the remaining commands from its root.

```bash
git clone https://github.com/vsevernov/beyond-recency.git
cd beyond-recency
```

Create a Python 3.11 environment and install the project with its dependencies (NumPy, Polars and PyTorch).

```bash
uv venv --python 3.11 "$HOME/.venvs/beyond-recency"
source "$HOME/.venvs/beyond-recency/bin/activate"
uv pip install -e .
download-yambda --help
```

The last command prints the downloader options. In a new terminal, activate the same environment again before running project commands.

## Download and prepare Yambda

For a first experiment, run the following command. It downloads the six flat Parquet tables for the 50M release from [Yambda on Hugging Face](https://huggingface.co/datasets/yandex/yambda) and prepares the training and evaluation split on CPU.

```bash
make data
```

The original tables go in `data/raw/yambda/50m/`. With the default config, the command prints `Prepared split:` followed by the path to `data/prepared/yambda-50m/len256-buckets4/`. The split settings are recorded there in `preparation.json`.

If you only want the original Parquet files, use the downloader directly. You can run `make data` later to prepare the split from those files.

```bash
download-yambda --size 50m
```

After an interrupted download, rerun the same command. It validates completed tables and downloads the missing ones. For the 500M release, use `make data SIZE=500m` or `download-yambda --size 500m`. Both releases have their own directories. See the [data layout](data/README.md) for individual files and optional track embeddings.

## Run a Yambda experiment

After `make data`, run `make train` and then `make inference`. To execute all three stages in one command, use `make run`.

| Stage | Command | Result |
|---|---|---|
| Data | `make data` | Downloads missing Yambda files and prepares a shared temporal split. Reuses a matching split on subsequent runs. |
| Training | `make train` | Trains AA, DAA, DLA-time and DLA-pos on the prepared split and evaluates them on the same held-out users. |
| Inference | `make inference` | Loads the saved checkpoints and exports track vectors and held-out user vectors at the split cutoff. |

Use `SIZE=500m` for the larger release, for example `make run SIZE=500m`. To run a single variant, use `OBJECTIVE=daa`. Training and inference use one CUDA GPU when available, otherwise CPU. Override with `DEVICE=cpu` or `DEVICE=cuda`.

Set `prepared_dir`, `length`, `num_buckets`, `seed`, `test_days`, and `recent` in [configs/pinnerformer.json](configs/pinnerformer.json). The release config selects the raw event tables. The four objectives share one split, for example `data/prepared/yambda-50m/len256-buckets4/` for 256 events and four buckets. If the source data or other split settings change, `make data` rebuilds that directory.

Each model has a readable directory, for example `models/yambda-50m/daa__len256-w768-l6-bs8-ep1-id-logq-single/`. Its name records the objective, history length, width, layers, batch size, epochs, track representation, logQ and interest mode. Repeating training with the same name replaces the checkpoint and report after successful training and clears the previous inference export. The report’s `run.json` records the full settings, including those omitted from the name.

Inference uses the most recently trained model for each requested objective. To select a particular model, pass its directory name as `MODEL`, for example `make inference MODEL=daa__len256-w768-l6-bs8-ep1-id-logq-single`. The terminal prints the output paths. Under each objective’s report directory, `inference/items/` contains Parquet rows with a track ID and its retrieval vector. In `inference/users/`, each row contains a user ID and an array of vectors, one per interest slot (one vector in single-interest mode). A repeat export for the same checkpoint reuses the completed directory. Reports and exports live under `${XDG_STATE_HOME:-~/.local/state}/beyond-recency/runs/`.

### Configure the models

Edit [configs/pinnerformer.json](configs/pinnerformer.json). Top-level settings define the common architecture and training conditions. Each entry in `variants` overrides training settings for one objective:

| Variant | Which state predicts which target |
|---|---|
| `aa` | The last input state predicts sampled positive events in the following time window. |
| `daa` | Each sampled history state predicts one positive from the time window after the entire input. |
| `dla_time` | Each sampled state predicts a positive within a time window measured from that position. |
| `dla_pos` | Each sampled state predicts a positive among the next N events after that position's timestamp. |

For example, to use four interests, frozen track features and logQ for DAA, edit its existing entry:

```json
"daa": {
  "track_embeddings": true,
  "logq": true,
  "interest_mode": "query_tokens",
  "num_interests": 4
}
```

- `track_embeddings` accepts `false` for learned track IDs, `true` for the shared Yambda vectors, or a Parquet path relative to this config. The pipeline downloads the shared vectors when a variant uses them.
- `logq` controls sampling-frequency correction. `interest_mode` accepts `off`, `query_tokens` and `per_anchor`. Model width, learning rate and other training settings can also be overridden by objective.
- The supplied comparison uses six transformer layers, width 768, a 256-dimensional retrieval vector, one user vector, learned track IDs and logQ for all four objectives. The common position and time origin is the oldest input event. DLA requires this origin to avoid leaking future information.
- Split settings and maximum prepared history length belong at the top level. Changing model settings can reuse the same split. CLI flags override the selected variant.

### Can multiple embeddings retrieve new tracks that listeners return to?

After `make data`, run `make interest-study`. This trains three DAA models (`off`, `query_tokens` and `per_anchor`) on the same prepared split with the same seed, track representation, negative sampling and supervised-position budget. Use `OBJECTIVE=dla_time` or another objective to repeat the comparison. Each model serves one ranked list of 20 tracks per user by default.

The primary result is the number of listeners per 1,000 whose top-20 contains a previously unseen track they play at least 80% of twice, at least seven full days apart in the 14-day test window. Any event on that track in the listener’s full pre-cutoff history disqualifies it. Every evaluated listener with a test-window listen counts, including listeners with zero qualifying tracks, unreachable tracks or zero hits. The test labels are derived from the raw event tables during evaluation.

Each multi-vector run writes `discovery_comparison.json` in its external report directory and prints the path. Read `listeners_per_1000.delta` and its paired 95% user-bootstrap interval for the change against the single-vector model. The report also counts users for whom two different slots each exclusively retrieved a qualifying track in the served list, among listeners with at least two reachable qualifying tracks. Overall nDCG and nearest-positive HitRate use all evaluated users at the same cutoff K. This is an offline prediction of repeat listening. A causal effect on retention requires an online experiment.

After a completed study, `make interest-report` recalculates both discovery comparisons from the saved rankings, prepared split and raw events without retraining. Pass the same `SIZE` and `OBJECTIVE` as for the study.

The additional artist comparison uses `data/raw/yambda/item_artists.parquet` only for evaluation. If missing, it looks for an artist metadata Parquet in the public Yambda file listing. A local file can provide `item_id` with `artist_id` or `artist_ids`. Tracks with unknown or multiple distinct artists stay in the rankings and receive no artist credit.

When artist metadata and an eligible cohort are available, the artist metric counts distinct artists among **exactly matched future positive tracks** in the served top-20. It includes every evaluated user with at least two distinct reachable, mapped future artists, including users with zero hits. The terminal prints both means and their paired difference. Each multi-vector report contains `artist_comparison.json` with the 95% user-bootstrap interval, users improved/tied/worsened, cohort and mapping coverage, and overall track recall. The interval measures uncertainty across users for that run. Artist coverage measures one observable dimension of musical interest. Genre claims require genre metadata.

## Files

| Location | Contents |
|---|---|
| [configs/](configs/) | One model config and one event-source definition per release |
| [data/raw/yambda/](data/README.md) | Shared raw event tables and optional item vectors |
| `data/prepared/` | Reusable training and evaluation splits |
| `models/` | Inference weights, architecture, catalog and feature vocabulary |
| [src/pinnerformer/](src/pinnerformer/) | Data preparation, encoder, objectives and evaluation |
| [tests/](tests/) | CPU checks. In the active environment, run `uv pip install -e '.[dev]'` and then `python -B -m pytest -q`. |

[Experiment guide](docs/experiment-guide.md) · [Multi-interest evaluation](docs/multi-interest.md) · [PinnerFormer paper comparison](docs/pinnerformer-paper.md) · [ClearML](docs/clearml.md)

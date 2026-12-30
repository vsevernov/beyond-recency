"""Run paired offline experiments on independently configured datasets."""

import argparse
import csv
import json
import logging
import shutil
import sys
import tempfile
from collections import Counter, defaultdict
from contextlib import nullcontext
from pathlib import Path

import polars as pl
import torch
from torch.utils.data import DataLoader

from .clearml_export import (
    configured_task,
    experiment_parameters,
    report_results,
    reporting_task,
)
from .compare import compare
from .datasets import TRAIN_MODES as OBJECTIVES
from .datasets import Collators, PinnerFormerInferenceDataset
from .evaluation import prepare_evaluation, prepare_training
from .events import model_event_columns, read_spec, scan_sources
from .interest_metrics import (
    INTEREST_METRICS,
    NEAR_DUPLICATE_COSINE,
    alignment_control,
    interest_scores,
)
from .model import PinnerFormer
from .prepared import read_snapshot, read_targets, write_tables
from .ranking_metrics import (
    DEFAULT_TOP_K,
    METRICS,
    RECALL_SLICES,
    p90_coverage,
    ranking_scores,
)
from .scalars import ScalarWriter
from .settings import add_training_settings, encoder_settings, validate_training
from .shards import TrainingShards
from .storage import (
    checkout_root,
    config_reference,
    destinations,
    prepared_config,
    publish_run,
)
from .track_embeddings import (
    align_track_embeddings,
    resolve_embedding_spec,
    scan_track_embeddings,
)
from .training import encode, fit

logger = logging.getLogger(__name__)


def dump(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n")


def load_groups(spec, config_path):
    if "groups" not in spec:
        return None, "repeat_item"
    g = spec["groups"]
    path = config_path.parent / g["path"]
    cols = [g["item"], g["group"]]
    table = (
        pl.read_csv(path, columns=cols, schema_overrides=dict.fromkeys(cols, pl.String))
        if path.suffix == ".csv"
        else pl.read_parquet(path, columns=cols)
    )
    table = table.select(pl.all().cast(pl.String)).drop_nulls().unique()
    if table[cols[0]].n_unique() != table.height:
        raise ValueError("Each track must map to at most one interest group")
    return dict(table.iter_rows()), cols[1]


def catalog_rankings(model, query, catalog_size, k, block_size=4096):
    """Exact stable top-k per slot and for the max-score union. IDs are zero based."""
    multi = query.ndim == 3
    n_lists = query.size(1) + 1 if multi else 1
    best = query.new_empty((len(query), n_lists, 0))
    best_ids = torch.empty_like(best, dtype=torch.long)
    for start in range(0, catalog_size, block_size):
        ids = torch.arange(
            start, min(start + block_size, catalog_size), device=query.device
        )
        scores = query @ model.get_track_embeddings(ids + 1).T
        if multi:
            scores = torch.cat((scores, scores.amax(dim=1, keepdim=True)), dim=1)
        else:
            scores = scores.unsqueeze(1)
        indices = torch.cat((best_ids, ids.expand_as(scores)), dim=-1)
        scores = torch.cat((best, scores), dim=-1)
        order = scores.argsort(dim=-1, descending=True, stable=True)[..., :k]
        best, best_ids = scores.gather(-1, order), indices.gather(-1, order)
    if not best.isfinite().all():
        raise ValueError("Non-finite retrieval scores")
    return best_ids


@torch.inference_mode()
def user_vectors(model, hist, users, length, batch_size):
    model.eval()
    device = model.log_temp.device
    dataset = PinnerFormerInferenceDataset(hist, max_seq_len=length)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        collate_fn=Collators().get_inference_collator_fn(),
    )
    for data in loader:
        batch = [users[i] for i in data["user_index"].tolist()]
        data = {key: value.to(device) for key, value in data.items()}
        states = encode(model, data)
        if model.interest_mode == "off":
            query = states[
                torch.arange(len(batch), device=device), data["seq_mask"].sum(1) - 1
            ]
        else:
            query = states[:, 0]
        yield batch, query


@torch.inference_mode()
def predictions(model, hist, catalog, users, args, *, details=False):
    for batch, query in user_vectors(model, hist, users, args.length, args.batch_size):
        rankings = catalog_rankings(model, query, len(catalog), args.k).tolist()
        cosines = None
        if details and query.ndim == 3:
            norm = query.float().norm(dim=-1)
            if not torch.allclose(norm, torch.ones_like(norm), atol=1e-4):
                raise ValueError(
                    "Interest diagnostics require finite unit user vectors"
                )
            i, j = torch.triu_indices(
                query.size(1), query.size(1), 1, device=query.device
            )
            cosines = (
                (query.float() @ query.float().transpose(1, 2))[:, i, j]
                .clamp(-1, 1)
                .tolist()
            )
        for row, (uid, lists) in enumerate(zip(batch, rankings)):
            merged = [catalog[i] for i in lists[-1]]
            evidence = None
            if cosines is not None:
                evidence = {
                    "pair_cosines": cosines[row],
                    "slot_rankings": [[catalog[i] for i in ids] for ids in lists[:-1]],
                }
            yield (uid, merged, evidence) if details else (uid, merged)


def ranked_users(
    shards, model, catalog, popular, args, catalog_set=None, *, details=False
):
    if catalog_set is None:
        catalog_set = set(catalog)
    for part in shards:
        hist = pl.read_parquet(part / "input.parquet")
        visible = (
            hist.sort(
                "user_index", "timestamp", "track_index", "event_type_id", "is_organic"
            )
            .group_by("user_index")
            .agg(pl.col("track_index").tail(args.length).unique())
        )
        visible_by_user = dict(visible.iter_rows())
        users, targets = {}, {}
        for idx, uid, truth in read_targets(part):
            input_items = {catalog[i - 1] for i in visible_by_user.pop(idx)}
            old = set(truth["returning"])
            truth["returning_visible"] = sorted(old & input_items)
            truth["returning_catalog_only"] = sorted((old & catalog_set) - input_items)
            truth["returning_unavailable"] = sorted(old - catalog_set)
            users[idx] = uid
            targets[uid] = truth
        rankings = (
            ((uid, popular, None) for uid in users.values())
            if model is None
            else predictions(model, hist, catalog, users, args, details=True)
        )
        for uid, items, evidence in rankings:
            result = (uid, items, targets.pop(uid))
            yield (*result, evidence) if details else result


def write_event_table(config, spec, path):
    """Persist the shared, one-row-per-action input to temporal preparation."""
    frame = scan_sources(spec)
    groups, group_name = None, spec.get("groups", {}).get("event_column")
    if group_name is None:
        groups, group_name = load_groups(spec, config)
        if groups is not None:
            frame = frame.with_columns(
                pl.col("track_id")
                .replace_strict(groups, default=None, return_dtype=pl.String)
                .alias("track_group")
            )
    frame.select(
        pl.lit(spec["name"]).alias("dataset"),
        "user_id",
        pl.col("track_id").alias("item_id"),
        pl.col("track_group").alias("category_id"),
        "timestamp",
        "event_type",
        "event_type_id",
        "is_positive",
        "surface",
        "is_organic",
        "played_ratio_pct",
        "track_length_seconds",
        (
            pl.col("track_length_seconds").cast(pl.Float32)
            * pl.col("played_ratio_pct")
            / 100
        ).alias("listen_seconds"),
        pl.selectors.starts_with("source__"),
    ).sink_parquet(path, engine="streaming")
    return groups, group_name


def prepare_dataset(config, spec, args, directory, workdir):
    name = spec["name"]
    logger.info("[%s] Reading events (user fraction %g)", name, args.user_fraction)
    normalized = (
        directory if args.save_events or args.prepare_only else workdir
    ) / "events.parquet"
    groups, group_name = write_event_table(config, spec, normalized)
    frame = model_event_columns(pl.scan_parquet(normalized))
    if args.user_fraction < 1:
        bucket = pl.col("user_id").hash(seed=42) % 1_000_000
        frame = frame.filter(bucket < args.user_fraction * 1_000_000)
    if any(source.get("format") == "taobao_csv" for source in spec["sources"]):
        # Fit only on the nine published dates (2017-11-25 through 12-03, UTC+8).
        time = pl.col("timestamp")
        frame = frame.filter(
            time.is_null() | time.is_between(1511539200, 1512316800, closed="left")
        )
    inline_group = spec.get("groups", {}).get("event_column")
    if inline_group:
        # Histories keep the category observed on each event. Only unambiguous
        # item-to-category assignments can earn category credit in evaluation.
        group = pl.col("track_group")
        mapping = (
            frame.select("track_id", "track_group")
            .drop_nulls()
            .group_by("track_id")
            .agg(group.min(), group.max().alias("last_group"))
            .filter(group == pl.col("last_group"))
            .select("track_id", "track_group")
            .collect(engine="streaming")
        )
        groups = dict(mapping.iter_rows())
    logger.info(
        "[%s] Preparing temporal split and %d user buckets", name, args.num_buckets
    )
    train, tracks, held, cutoff, vocab, members = prepare_training(
        frame,
        spec.get("cutoff"),
        args.seed,
        args.test_days,
        workdir=workdir,
        num_buckets=args.num_buckets,
        bucket_method=args.bucket_method,
        validation_fraction=args.validation_fraction,
        min_history=args.min_history,
        max_train_actions=args.max_train_actions,
        use_track_group=spec.get("groups", {}).get("as_feature", False),
    )
    shard_root = directory if args.save_shards or args.prepare_only else workdir
    TrainingShards.write(
        shard_root / "training-shards",
        train,
        members,
        args.num_buckets,
    )
    catalog = tracks["track_id"].to_list()
    eval_shards, evaluation_users, returning_users = prepare_evaluation(
        frame, held, tracks, cutoff, args.test_days, vocab, groups, args, shard_root
    )
    train_users = members.filter(~pl.col("validation"))["user_id"].sort().to_list()
    val_users = members.filter(pl.col("validation"))["user_id"].sort().to_list()
    logger.info(
        "[%s] Split ready (train users=%d, validation users=%d, evaluation users=%d, returning users=%d, catalog=%d)",
        name,
        len(train_users),
        len(val_users),
        len(evaluation_users),
        returning_users,
        len(catalog),
    )
    split = {
        "train": train_users,
        "validation": val_users,
        "evaluation": evaluation_users,
        "cutoff": cutoff,
    }
    info = {
        "version": 2,
        "dataset_config": config_reference(config, checkout_root(config.resolve())),
        "seed": args.seed,
        "length": args.length,
        "group_name": group_name,
        "cutoff": cutoff,
        "evaluation_users": len(evaluation_users),
        "evaluation_buckets": [int(path.name.split("=")[1]) for path in eval_shards],
        **{k: getattr(args, k) for k in SPLIT_SETTINGS},
    }
    if args.prepare_only:
        write_tables(directory, info, catalog, groups, split, vocab)
    else:
        dump(directory / "catalog.json", catalog)
        if groups is not None:
            dump(
                directory / "catalog_groups.json",
                {item: groups[item] for item in catalog if item in groups},
            )
        dump(directory / "split.json", split)
        dump(directory / "feature_vocab.json", vocab)
        dump(directory / "preparation.json", info)
    return shard_root


SPLIT_SETTINGS = (
    "num_buckets",
    "bucket_method",
    "max_train_actions",
    "min_history",
    "validation_fraction",
    "recent",
    "user_fraction",
    "test_days",
)


def checkpoint_name(objective, args, embedding_info):
    if embedding_info is None:
        track_mode, track_dim = "id", args.track_emb_dim
    else:
        track_mode, track_dim = "pretrained", embedding_info["dimension"]
    if args.hashed_embeddings:
        track_mode += "-hash"
    logq = (
        f"{args.freq_estimator}-{args.lambda_logq:g}"
        if args.logq and args.lambda_logq
        else "off"
    )
    if args.interest_mode != "off":
        track_dim = f"{track_dim}-{args.interest_mode}-k{args.num_interests}"
        if args.interest_mode == "query_tokens":
            track_dim += f"-a{args.anchors_per_row}"
    return (
        f"{objective}__ep{args.epochs}_bs{args.batch_size}_acc{args.grad_accum_steps}"
        f"_buckets{args.num_buckets}_layers{args.num_layers}_heads{args.num_heads}"
        f"_width{args.width}_len{args.length}_{track_mode}{track_dim}"
        f"_neg{args.negatives}_ib{args.inbatch_negatives}_lr{args.lr:g}"
        f"_logq-{logq}_seed{args.seed}.pt"
    )


def write_interest_audit(directory, objective, catalog_set, groups, args, values):
    n, fraction = values["all_slots_collapsed"]
    alignment = alignment_control(
        directory / f"{objective}.jsonl", catalog_set, groups, args.seed
    )
    audit = {
        "interest_mode": args.interest_mode,
        "num_interests": args.num_interests,
        "k": args.k,
        "initial_weights": objective.endswith(".initial"),
        "collapse_cosine_threshold": NEAR_DUPLICATE_COSINE,
        "users_with_all_slots_collapsed": round(n * (fraction or 0)),
        "group_mapping_available": groups is not None,
        "metrics": {
            metric: {"users": values[metric][0], "mean": values[metric][1]}
            for metric in values
            if metric not in METRICS
        },
        "history_alignment": alignment,
    }
    if not objective.endswith(".initial"):
        endpoint = (
            "two_relevant_slots_groups" if groups is not None else "two_relevant_slots"
        )
        audit["change_since_initialization"] = {
            "metric": endpoint,
            **compare(
                directory,
                objective + ".initial",
                objective,
                "all",
                args.k,
                args.seed,
                metric=endpoint,
            ),
        }
    dump(directory / f"{objective}.interests.json", audit)
    logger.info(
        "[%s] Interest audit: all slots collapsed=%s, slot top-K Jaccard=%s, "
        "exclusive two-group hits=%s/%s",
        objective,
        values["all_slots_collapsed"][1],
        values["slot_topk_jaccard"][1],
        alignment["two_relevant_slots_groups"]["matched_users_with_hit"],
        alignment["two_relevant_slots_groups"]["users"],
    )


def train_prepared(root, spec, args, directory, embedding_source, *, task_type=None):
    name = spec["name"]
    info = json.loads((directory / "preparation.json").read_text())
    cutoff, group_name = info["cutoff"], info["group_name"]
    catalog = json.loads((directory / "catalog.json").read_text())
    catalog_set = set(catalog)
    groups = None
    if "groups" in spec:
        groups = json.loads((directory / "catalog_groups.json").read_text())
    vocab = json.loads((directory / "feature_vocab.json").read_text())
    shards = TrainingShards.open(root / "training-shards")
    if args.use_listen_duration:
        rows = pl.scan_parquet(shards.root / "*" / "*.parquet").filter(
            ~pl.col("validation")
        )
        if (
            "listen_seconds" not in rows.collect_schema()
            or not rows.select(pl.col("listen_seconds").is_not_null().any())
            .collect()
            .item()
        ):
            raise ValueError(
                "Listen duration requires new shards prepared from track_length_seconds "
                "and played_ratio_pct. Prepare Yambda again or use --no-use-listen-duration."
            )
    batches = shards.batch_counts(args)
    eval_shards = [
        root / "evaluation-shards" / f"bucket={b}" for b in info["evaluation_buckets"]
    ]
    for shard in eval_shards:
        target = (
            "targets.parquet"
            if (shard / "targets.parquet").is_file()
            else "targets.jsonl"
        )
        for filename in (target, "input.parquet"):
            if not (shard / filename).is_file():
                raise FileNotFoundError(shard / filename)
    pretrained_tracks = None
    embedding_info = None
    if embedding_source is not None:
        source, vector_column = embedding_source
        logger.info("[%s] Aligning pretrained vectors to the training catalog", name)
        tracks = pl.DataFrame({"track_id": catalog}).with_row_index("track_index", 1)
        pretrained_tracks, embedding_info = align_track_embeddings(source, tracks)
        if (
            args.hashed_embeddings
            and embedding_info["dimension"] % args.hashed_n_hashes
        ):
            raise ValueError(
                "pretrained vector dimension must be divisible by hashed_n_hashes"
            )
        embedding_info = {
            **spec["track_embeddings"],
            **embedding_info,
            "vector_column": vector_column,
            "source_vectors_frozen": True,
            "candidate_encoder": "mlp",
            "candidate_input_layer_norm": embedding_info["dimension"] > 1,
        }
        logger.info(
            "[%s] Track vectors (dimension=%d, pretrained=%d/%d, trainable fallback=%d, invalid=%d)",
            name,
            embedding_info["dimension"],
            embedding_info["pretrained_tracks"],
            embedding_info["catalog_tracks"],
            embedding_info["trainable_fallback_tracks"],
            embedding_info["invalid_vectors"],
        )
    counts = (
        pl.scan_parquet(shards.root / "*" / "*.parquet")
        .filter((pl.col("is_positive") == 1) & ~pl.col("validation"))
        .group_by("track_index")
        .len()
        .collect(engine="streaming")
    )
    popularity = {catalog[i - 1]: n for i, n in counts.iter_rows()}
    if embedding_info is not None:
        dump(directory / "track_embeddings.json", embedding_info)
    logger.info(
        "[%s] Feature vocabulary (track groups=%d, is_organic values=%s)",
        name,
        len(vocab["track_group"]),
        vocab["is_organic"],
    )
    popular = sorted(catalog, key=lambda i: -popularity.get(i, 0))[: args.k]
    metrics = []
    ranking_summary = []
    catalog_summary = []
    checkpoints = {}
    if task_type is not None:
        params = experiment_parameters(directory, vars(args), name)
    methods = ["popularity"]
    for name_of_objective in args.objectives:
        if args.interest_mode != "off":
            methods.append(name_of_objective + ".initial")
        methods.append(name_of_objective)
    for objective in methods:
        task_context = (
            reporting_task(
                task_type, args.clearml_project, {**params, "objective": objective}
            )
            if task_type is not None
            else nullcontext(None)
        )
        with task_context as task:
            clearml_logger = task.get_logger() if task is not None else None
            label = f"{name}/{objective}"
            model = None
            if objective != "popularity":
                torch.manual_seed(args.seed)
                model = PinnerFormer(
                    len(catalog),
                    len(spec["events"]),
                    **encoder_settings(vars(args)),
                    num_track_groups=len(vocab["track_group"]),
                    num_surfaces=len(vocab.get("surface", [])),
                    organic_values=vocab["is_organic"],
                    pretrained_tracks=pretrained_tracks,
                ).to(args.device)
                if not objective.endswith(".initial"):
                    checkpoint = directory / checkpoint_name(
                        objective, args, embedding_info
                    )
                    select_best = args.checkpoint_selection == "validation-hitrate10"
                    with (directory / f"{objective}.scalars.csv").open(
                        "w", newline=""
                    ) as stream:
                        losses = fit(
                            model,
                            shards,
                            batches,
                            args,
                            cutoff,
                            objective,
                            dataset_name=name,
                            writer=ScalarWriter(stream, clearml_logger),
                            best_path=checkpoint if select_best else None,
                        )
                    if not select_best:
                        torch.save(model.state_dict(), checkpoint)
                    checkpoints[objective] = checkpoint.name
                    logger.info("[%s] Saved checkpoint %s", label, checkpoint.name)
                    dump(directory / f"{objective}.loss.json", losses)
                    model.load_state_dict(
                        torch.load(
                            checkpoint, map_location=args.device, weights_only=True
                        )
                    )
            logger.info(
                "[%s] Ranking top-%d for %d users",
                label,
                args.k,
                info["evaluation_users"],
            )
            scores = defaultdict(float)
            sizes = defaultdict(int)
            exposures = Counter()
            metric_sums = defaultdict(float)
            metric_counts = defaultdict(int)
            with (directory / f"{objective}.jsonl").open("w") as f:
                for uid, items, truth, evidence in ranked_users(
                    eval_shards,
                    model,
                    catalog,
                    popular,
                    args,
                    catalog_set,
                    details=True,
                ):
                    exposures.update(items)
                    selected = set(items)
                    record = {
                        "user": uid,
                        "ranking": items,
                        "targets": truth,
                        "recall": {},
                    }
                    for key in RECALL_SLICES:
                        relevant = truth[key]
                        if relevant:
                            recall = len(selected.intersection(relevant)) / len(
                                relevant
                            )
                            scores[key] += recall
                            sizes[key] += 1
                            record["recall"][key] = recall
                    if "next" not in truth:
                        raise ValueError(
                            "Missing nearest-action targets in prepared evaluation shard"
                        )
                    values = ranking_scores(items, truth, catalog_set, groups)
                    if evidence is not None:
                        record["interests"] = evidence
                        values.update(
                            interest_scores(evidence, items, truth, catalog_set, groups)
                        )
                    record["metrics"] = values
                    for metric, value in values.items():
                        metric_sums[metric] += value
                        metric_counts[metric] += 1
                    f.write(json.dumps(record) + "\n")
            values = {}
            report_metrics = list(METRICS)
            if model is not None and model.interest_mode != "off":
                report_metrics.extend(INTEREST_METRICS)
                report_metrics.extend(
                    f"slot_{i + 1}_exclusive_hit" for i in range(args.num_interests)
                )
            for metric in report_metrics:
                n = metric_counts[metric]
                mean = metric_sums[metric] / n if n else None
                values[metric] = (n, mean)
                ranking_summary.append((objective, metric, args.k, n, mean))
            if model is not None and model.interest_mode != "off":
                write_interest_audit(
                    directory, objective, catalog_set, groups, args, values
                )
            means = {
                key: scores[key] / sizes[key] if sizes[key] else None
                for key in RECALL_SLICES
            }
            p90 = p90_coverage(exposures, len(catalog))
            catalog_summary.append((objective, args.k, sizes["all"], p90))
            if clearml_logger is not None:
                values["p90_coverage"] = (sizes["all"], p90)
                values.update(
                    {f"recall_{key}": (sizes[key], mean) for key, mean in means.items()}
                )
                report_results(clearml_logger, values, args.k)
            for key, mean in means.items():
                metrics.append(
                    (
                        name,
                        objective,
                        group_name,
                        key,
                        args.k,
                        sizes[key],
                        mean,
                    )
                )
            returning = means["returning"]
            logger.info(
                "[%s] Recall@%d all=%.5f returning=%s (users=%d)",
                label,
                args.k,
                means["all"],
                f"{returning:.5f}" if returning is not None else "n/a",
                sizes["returning"],
            )
    with (directory / "ranking_metrics.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(("objective", "metric", "k", "users", "mean"))
        writer.writerows(ranking_summary)
    with (directory / "catalog_metrics.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(("objective", "k", "users", "p90_coverage"))
        writer.writerows(catalog_summary)
    dump(directory / "checkpoints.json", checkpoints)
    return metrics


def parse_experiment(argv, *, replace=False):
    p = argparse.ArgumentParser(
        description=__doc__,
        allow_abbrev=False,
        epilog="Use beyond-recency run [50m|500m|taobao] for the standard pipeline.",
    )
    inputs = p.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--dataset", type=Path, action="append")
    inputs.add_argument(
        "--prepared",
        type=Path,
        help="Train from one saved dataset directory containing preparation.json",
    )
    p.add_argument("--output", type=Path, required=True)
    p.add_argument(
        "--clearml-api-host",
        help="Stream metrics to this explicitly selected ClearML API",
    )
    p.add_argument("--clearml-project", default="beyond-recency")
    embeddings = p.add_mutually_exclusive_group()
    embeddings.add_argument(
        "--track-embeddings",
        metavar="PARQUET",
        nargs="?",
        const="data/raw/yambda/embeddings.parquet",
        help="Use frozen item vectors (default file from the repository root: "
        "data/raw/yambda/embeddings.parquet)",
    )
    embeddings.add_argument(
        "--no-track-embeddings",
        action="store_true",
        help="Train track ID vectors from scratch even when the dataset specifies pretrained vectors",
    )
    p.add_argument(
        "--prepare-only",
        action="store_true",
        help="Write shared training and evaluation shards without training or ranking",
    )
    p.add_argument(
        "--save-shards",
        action="store_true",
        help="Keep indexed training shards, manifest, evaluation histories and targets in the dataset output",
    )
    p.add_argument(
        "--save-events",
        action="store_true",
        help="Keep the full normalized event table (always saved by --prepare-only)",
    )
    p.add_argument(
        "--objectives", nargs="+", choices=OBJECTIVES, default=list(OBJECTIVES)
    )
    p.add_argument(
        "--k",
        type=int,
        default=DEFAULT_TOP_K,
        help="Recommendations per user for full-catalog evaluation (default: %(default)s)",
    )
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    profile = add_training_settings(p, argv)
    args = p.parse_args(argv)
    root = checkout_root(args.output.resolve())
    try:
        reports, models = destinations(args.output, args.prepare_only, root)
    except ValueError as exc:
        p.error(str(exc))
    if args.no_track_embeddings:
        args.track_embeddings = None
    elif not args.prepare_only and args.track_embeddings is None:
        use_vectors = getattr(args, "profile_pretrained", None)
        if use_vectors is True:
            args.track_embeddings = str(
                (root or Path.cwd()) / "data/raw/yambda/embeddings.parquet"
            )
        elif use_vectors is False:
            args.no_track_embeddings = True
    if (
        not args.prepare_only
        and args.sequence_origin == "latest"
        and any(objective in ("dla_time", "dla_pos") for objective in args.objectives)
    ):
        p.error(
            "Local targets can fall inside the input window; use --sequence-origin oldest for DLA"
        )
    if args.prepared:
        if args.prepare_only:
            p.error("Choose --dataset for preparation or --prepared for training")
        try:
            info = json.loads((args.prepared / "preparation.json").read_text())
            if info["version"] not in (2, 3):
                raise ValueError("unsupported preparation version")
            flags = {
                word.split("=")[0] for word in (sys.argv[1:] if argv is None else argv)
            }
            for key in SPLIT_SETTINGS:
                flag = "--" + key.replace("_", "-")
                if flag in flags and getattr(args, key) != info[key]:
                    p.error(
                        f"{flag} differs from the saved split; change it during preparation"
                    )
                setattr(args, key, info[key])
            if "--length" not in flags and "length" not in profile:
                args.length = info["length"]
            if args.length > info["length"]:
                p.error("--length exceeds the saved evaluation history length")
            args.dataset = [
                prepared_config(info, checkout_root(args.prepared.resolve()))
            ]
        except (OSError, ValueError, KeyError, TypeError) as exc:
            p.error(f"Invalid prepared dataset: {exc}")
    if (
        not args.prepare_only
        and args.device == "cuda"
        and not torch.cuda.is_available()
    ):
        p.error("--device cuda requires an available CUDA device")
    if args.cms_table_size < 1 or args.cms_n_hashes < 1:
        p.error("--cms-table-size and --cms-n-hashes must be positive")
    if not 0 <= args.lambda_logq <= 1:
        p.error("--lambda-logq must be between 0 and 1")
    validate_training(p, args)
    if min(args.recent, args.k, args.test_days, args.threads) < 1 or args.seed < 0:
        p.error(
            "recent, k, test-days and threads must be positive and seed nonnegative"
        )
    if not 0 < args.user_fraction <= 1 or len(set(args.objectives)) != len(
        args.objectives
    ):
        p.error("Check user fraction and unique objectives")
    specs = [read_spec(path) for path in args.dataset]
    if args.no_track_embeddings:
        for spec in specs:
            spec.pop("track_embeddings", None)
    elif not args.prepare_only and args.track_embeddings is None:
        default_vectors = getattr(args, "profile_track_embeddings", None)
        if default_vectors:
            for spec in specs:
                spec.setdefault(
                    "track_embeddings",
                    resolve_embedding_spec({"path": default_vectors}, Path.cwd()),
                )
    if len({s["name"] for s in specs}) != len(specs):
        p.error("Dataset names must be unique")
    if (
        args.hashed_embeddings
        and args.track_emb_dim % args.hashed_n_hashes
        and any(
            args.track_embeddings is None and "track_embeddings" not in spec
            for spec in specs
        )
    ):
        p.error("track_emb_dim must be divisible by hashed_n_hashes for ID embeddings")
    if not replace and (reports.exists() or (models and models.exists())):
        p.error("Output already exists")
    if args.track_embeddings is not None:
        try:
            embedding_spec = resolve_embedding_spec(
                {"path": args.track_embeddings}, Path.cwd()
            )
        except ValueError as exc:
            p.error(str(exc))
        for spec in specs:
            configured = spec.get("track_embeddings")
            if (
                configured
                and Path(configured["path"]).resolve()
                != Path(embedding_spec["path"]).resolve()
            ):
                p.error(
                    "Conflicting pretrained vector paths in the run and dataset configs"
                )
            spec.setdefault("track_embeddings", embedding_spec)
    for spec in specs:
        vectors = spec.get("track_embeddings")
        if vectors and any(s.get("format") == "taobao_csv" for s in spec["sources"]):
            shared = (root or Path.cwd()) / "data/raw/yambda/embeddings.parquet"
            if Path(vectors["path"]).resolve() == shared.resolve():
                p.error(
                    "Taobao requires learned item IDs or a Taobao item-vector Parquet path"
                )
    return p, args, specs, reports, models


def main(argv=None, *, replace=False):
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["run"]:
        from .pipeline import run

        return run(argv[1:])
    p, args, specs, reports, models = parse_experiment(argv, replace=replace)
    try:
        embedding_sources = [
            scan_track_embeddings(spec["track_embeddings"])
            if "track_embeddings" in spec and not args.prepare_only
            else None
            for spec in specs
        ]
    except (OSError, ValueError, pl.exceptions.PolarsError) as exc:
        p.error(str(exc))
    if len(specs) == 1 and "track_embeddings" in specs[0]:
        args.track_embeddings = specs[0]["track_embeddings"]["path"]
    task_type = None
    if args.clearml_api_host is not None:
        if args.prepare_only:
            p.error("--clearml-api-host requires training")
        task_type = configured_task(p, args.clearml_api_host, args.clearml_project)
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S"
    )
    reports.parent.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(args.threads)
    with tempfile.TemporaryDirectory(dir=reports.parent) as tmp:
        result = Path(tmp) / "run"
        result.mkdir()
        if not args.prepare_only:
            dump(
                result / "run.json",
                {
                    **vars(args),
                    "dataset": list(map(str, args.dataset)),
                    "output": str(args.output),
                    "prepared": str(args.prepared.resolve()) if args.prepared else None,
                    "torch": str(torch.__version__),
                    "polars": pl.__version__,
                },
            )
        rows = []
        for config, spec, embedding_source in zip(
            args.dataset, specs, embedding_sources
        ):
            with tempfile.TemporaryDirectory() as workdir:
                directory = result / spec["name"]
                directory.mkdir()
                if args.prepared:
                    shard_root = args.prepared
                    for filename in (
                        "catalog.json",
                        "split.json",
                        "feature_vocab.json",
                        "preparation.json",
                    ):
                        dump(directory / filename, read_snapshot(shard_root, filename))
                    if "groups" in spec:
                        dump(
                            directory / "catalog_groups.json",
                            read_snapshot(shard_root, "catalog_groups.json"),
                        )
                    if args.save_events:
                        shutil.copyfile(
                            shard_root / "events.parquet", directory / "events.parquet"
                        )
                    if args.save_shards:
                        for folder in ("training-shards", "evaluation-shards"):
                            shutil.copytree(shard_root / folder, directory / folder)
                        shard_manifest = directory / "training-shards/manifest.json"
                        if not shard_manifest.exists():
                            dump(
                                shard_manifest,
                                json.loads(
                                    (shard_root / "preparation.json").read_text()
                                )["training_shards"],
                            )
                else:
                    shard_root = prepare_dataset(
                        config, spec, args, directory, Path(workdir)
                    )
                if not args.prepare_only:
                    rows.extend(
                        train_prepared(
                            shard_root,
                            spec,
                            args,
                            directory,
                            embedding_source,
                            task_type=task_type,
                        )
                    )
        if not args.prepare_only:
            with (result / "metrics.csv").open("w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(
                    [
                        "dataset",
                        "objective",
                        "interest_unit",
                        "slice",
                        "k",
                        "users",
                        "macro_recall",
                    ]
                )
                writer.writerows(rows)
        publish_run(result, reports, models, vars(args), specs, replace=replace)
    if models:
        print(models)
    print(reports if args.prepare_only else reports / "metrics.csv")


if __name__ == "__main__":
    main()

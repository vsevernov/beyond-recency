"""Hardware and sampling settings shared by all objectives in a run."""

import argparse
import json
import math
from pathlib import Path

from .datasets import TRAIN_MODES
from .freq_estimator import CMS_N_HASHES, CMS_TABLE_SIZE

DEFAULTS = {
    "prepared_dir": "data/prepared",
    "seed": 42,
    "recent": 5,
    "test_days": 14,
    "user_fraction": 1.0,
    "epochs": 1,
    "interest_mode": "off",
    "num_interests": 4,
    "anchors_per_row": 16,
    "checkpoint_selection": "last",
    "width": 128,
    "retrieval_dim": 0,
    "sequence_origin": "oldest",
    "use_listen_duration": False,
    "length": 256,
    "num_layers": 8,
    "num_heads": 4,
    "track_emb_dim": 128,
    "track_group_emb_dim": 64,
    "event_type_emb_dim": 16,
    "organic_emb_dim": 16,
    "ffn_scale": 4,
    "hashed_embeddings": False,
    "hashed_n_hashes": 8,
    "hashed_table_size": 2000000,
    "logq": False,
    "lambda_logq": 1.0,
    "freq_estimator": "exact",
    "cms_table_size": CMS_TABLE_SIZE,
    "cms_n_hashes": CMS_N_HASHES,
    "mask_all_user_positives": True,
    "dropout": 0.1,
    "num_buckets": 400,
    "bucket_method": "balanced",
    "bucket_seed": 1234,
    "batch_size": 256,
    "num_workers": 4,
    "drop_last": True,
    "validation_fraction": 0.01,
    "validation_batch_size": 512,
    "max_train_actions": 2048,
    "min_history": 5,
    "sequences_per_user": 1,
    "sample_positions": 32,
    "max_labels": 32,
    "target_window_positions": 20,
    "daa_label_pool": "window",
    "mask_positives_cap": 512,
    "horizon_days": 28,
    "negatives": 8192,
    "inbatch_negatives": 5000,
    "grad_accum_steps": 4,
    "lr": 1e-4,
    "embedding_optimizer": "rowwise-adagrad",
    "embedding_lr": 0.01,
    "embedding_eps": 1e-10,
    "weight_decay": 0.01,
    "warmup_fraction": 0.1,
    "schedule_steps": "epoch-estimate",
    "warmup_start_lr": 1e-7,
    "min_lr": 1e-6,
    "embedding_warmup_factor": 0.1,
    "grad_clip": 1.0,
    "amp": True,
}
CHOICES = {
    "sequence_origin": ["oldest", "latest"],
    "interest_mode": ["off", "query_tokens", "per_anchor"],
    "checkpoint_selection": ["last", "validation-hitrate10"],
    "bucket_method": ["balanced", "modulo"],
    "schedule_steps": ["epoch-estimate", "per-bucket"],
    "daa_label_pool": ["window", "sampled"],
    "freq_estimator": ["exact", "cms"],
    "embedding_optimizer": ["rowwise-adagrad", "sparse-adam"],
}


def add_training_settings(parser, argv):
    bootstrap = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    bootstrap.add_argument("--training-config")
    bootstrap.add_argument("--objectives", nargs="+", choices=TRAIN_MODES)
    bootstrap.add_argument("--prepare-only", action="store_true")
    requested = bootstrap.parse_known_args(argv)[0]
    path = requested.training_config
    settings = DEFAULTS.copy()
    overrides = {}
    if path:
        try:
            overrides = json.loads(Path(path).read_text())
            if not isinstance(overrides, dict):
                raise TypeError("expected a JSON object")
            overrides.pop("_comment", None)
            if "variants" in overrides:
                variants = overrides.pop("variants")
                if (
                    not isinstance(variants, dict)
                    or not variants
                    or "objectives" in overrides
                ):
                    raise ValueError("variants must map objective names to settings")
                for name, options in variants.items():
                    if name not in TRAIN_MODES or not isinstance(options, dict):
                        raise ValueError(f"invalid objective definition: {name}")
                    options.pop("_comment", None)
                    unknown = options.keys() - (DEFAULTS.keys() | {"track_embeddings"})
                    shared = options.keys() & {
                        "prepared_dir",
                        "seed",
                        "recent",
                        "test_days",
                        "user_fraction",
                        "num_buckets",
                        "bucket_method",
                        "bucket_seed",
                        "min_history",
                        "max_train_actions",
                        "validation_fraction",
                        "length",
                    }
                    if unknown or shared:
                        raise ValueError(
                            f"{name}: unsupported or shared split settings {sorted(unknown | shared)}"
                        )
                selected = requested.objectives or list(variants)
                if set(selected) - variants.keys():
                    raise ValueError("selected objective has no entry in variants")
                if not requested.prepare_only:
                    choices = [{**overrides, **variants[name]} for name in selected]
                    if any(choice != choices[0] for choice in choices):
                        raise ValueError(
                            "Variants have different settings. Train each with --objectives NAME on the same --prepared split."
                        )
                    overrides = choices[0]
                parser.set_defaults(objectives=selected)
            if "objectives" in overrides:
                objectives = overrides.pop("objectives")
                if (
                    not isinstance(objectives, list)
                    or not objectives
                    or any(obj not in TRAIN_MODES for obj in objectives)
                ):
                    raise ValueError(
                        f"objectives must be a nonempty list from {TRAIN_MODES}"
                    )
                parser.set_defaults(objectives=objectives)
            if "track_embeddings" in overrides:
                vectors = overrides.pop("track_embeddings")
                if type(vectors) is bool:
                    parser.set_defaults(profile_pretrained=vectors)
                else:
                    if not isinstance(vectors, str) or not vectors.endswith(".parquet"):
                        raise ValueError(
                            "track_embeddings requires true, false or a Parquet path"
                        )
                    parser.set_defaults(
                        profile_track_embeddings=str(
                            (Path(path).parent / vectors).resolve()
                        )
                    )
            for key, value in overrides.items():
                if key not in DEFAULTS:
                    raise ValueError(f"unknown training setting {key!r}")
                kind = type(DEFAULTS[key])
                if type(value) is not kind and not (
                    kind is float and type(value) is int
                ):
                    raise ValueError(f"{key} requires {kind.__name__}")
                if key in CHOICES and value not in CHOICES[key]:
                    raise ValueError(f"{key} must be one of {CHOICES[key]}")
                settings[key] = kind(value)
        except (OSError, ValueError, OverflowError, TypeError) as exc:
            parser.error(f"--training-config: {exc}")
    parser.add_argument(
        "--training-config", help="Training settings JSON; CLI flags override the file"
    )
    group = parser.add_argument_group("training")
    for key, default in settings.items():
        flag = "--" + key.replace("_", "-")
        if type(default) is bool:
            group.add_argument(
                flag, action=argparse.BooleanOptionalAction, default=default
            )
        else:
            group.add_argument(
                flag, type=type(default), choices=CHOICES.get(key), default=default
            )
    return overrides


def validate_training(parser, args):
    for key, default in DEFAULTS.items():
        value = getattr(args, key)
        if type(default) is int:
            minimum = (
                0
                if key
                in (
                    "retrieval_dim",
                    "seed",
                    "bucket_seed",
                    "num_workers",
                    "negatives",
                    "inbatch_negatives",
                )
                else 1
            )
            if value < minimum:
                parser.error(f"{key} must be >= {minimum}")
        if type(default) is float and (not math.isfinite(value) or value < 0):
            parser.error(f"{key} must be finite and nonnegative")
    if args.interest_mode != "off" and args.num_interests < 2:
        parser.error("multi-interest retrieval requires --num-interests >= 2")
    if args.width % args.num_heads:
        parser.error("width must be divisible by num_heads")
    if not args.negatives and not args.inbatch_negatives:
        parser.error("at least one negative pool must be enabled")
    if not args.lr or not args.embedding_lr or not args.embedding_eps:
        parser.error("learning rates and embedding_eps must be positive")
    if max(args.validation_fraction, args.dropout, args.warmup_fraction) >= 1:
        parser.error("validation_fraction, dropout and warmup_fraction must be < 1")
    if (
        args.embedding_warmup_factor > 1
        or args.min_lr > args.lr
        or args.warmup_start_lr > args.lr
    ):
        parser.error("invalid warmup or minimum learning rate")
    if args.max_train_actions <= args.min_history:
        parser.error("max_train_actions must leave room for history and a target")


def encoder_settings(settings):
    """Reconstruct the architecture from an experiment's resolved run.json."""
    keys = (
        "hashed_embeddings",
        "hashed_n_hashes",
        "hashed_table_size",
        "width",
        "num_layers",
        "num_heads",
        "ffn_scale",
        "dropout",
        "track_emb_dim",
        "track_group_emb_dim",
        "event_type_emb_dim",
        "organic_emb_dim",
    )
    return {
        "max_seq_len": settings["length"],
        "retrieval_dim": settings.get("retrieval_dim") or settings["width"],
        "sequence_origin": settings.get("sequence_origin", "oldest"),
        "use_listen_duration": settings.get("use_listen_duration", False),
        "interest_mode": settings.get("interest_mode", "off"),
        "num_interests": settings.get("num_interests", 4),
        "sparse_hash_grads": settings["embedding_optimizer"] != "sparse-adam",
        **{key: settings[key] for key in keys},
    }

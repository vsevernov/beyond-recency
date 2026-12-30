"""Compare one-vector and multi-vector retrieval at a fixed recommendation budget."""

import json
import logging
from pathlib import Path

import polars as pl

from . import experiment
from .artists import artist_file, catalog_artists
from .compare import compare
from .discovery import discovery_comparison, discovery_targets, score_discoveries
from .events import read_spec
from .prepared import read_snapshot, read_targets
from .storage import destinations


def artist_cohort(raw, prepared, catalog):
    try:
        artist_path = artist_file(raw)
        artists, coverage = catalog_artists(artist_path, catalog)
    except (OSError, ValueError, pl.exceptions.PolarsError) as exc:
        logging.getLogger(__name__).warning(
            "Skipping optional artist comparison: %s", exc
        )
        return None
    eligible = total = 0
    for part in (prepared / "evaluation-shards").glob("bucket=*"):
        for _, _, truth in read_targets(part):
            total += 1
            eligible += len({artists[t] for t in truth["all"] if t in artists}) >= 2
    if not eligible:
        logging.getLogger(__name__).warning(
            "No users with two reachable, mapped future artists"
        )
        return None
    return artist_path, artists, coverage, eligible, total


def save_report(path, report):
    staged = path.with_suffix(".tmp")
    experiment.dump(staged, report)
    staged.replace(path)


def study_jobs(root, dataset, prepared, objective, profile, positions, device):
    from .pipeline import model_name

    jobs = {}
    for mode in ("off", "query_tokens", "per_anchor"):
        flags = [
            *profile,
            "--prepared",
            str(prepared),
            "--objectives",
            objective,
            "--interest-mode",
            mode,
            "--sample-positions",
            str(positions),
            "--device",
            device,
        ]
        base = root / "models" / dataset.stem / "interest-study"
        _, options, (spec,), _, _ = experiment.parse_experiment(
            [*flags, "--output", str(base)], replace=True
        )
        output = base / model_name(objective, options, spec)
        reports, _ = destinations(output, False, root)
        for directory, marker in (
            (output, Path(spec["name"]) / "model.json"),
            (reports, Path("run.json")),
        ):
            if directory.exists() and not (directory / marker).is_file():
                raise ValueError(
                    f"Directory already exists without {marker}: {directory}"
                )
        jobs[mode] = ([*flags, "--output", str(output)], reports / spec["name"])
    return jobs


def validate_saved_study(jobs, prepared, settings, positions):
    # A readable directory name omits some settings. Check the actual saved runs.
    previous = None
    for mode, (_, directory) in jobs.items():
        run = json.loads((directory.parent / "run.json").read_text())
        if (
            run["interest_mode"],
            run["seed"],
            run["k"],
            run["sample_positions"],
        ) != (mode, settings.seed, settings.k, positions):
            raise ValueError(
                "Saved study settings differ from the requested comparison"
            )
        common = {k: v for k, v in run.items() if k not in ("interest_mode", "output")}
        if previous is not None and common != previous:
            raise ValueError("Saved models do not share the same study settings")
        previous = common
        for name in ("split.json", "preparation.json", "catalog.json"):
            if json.loads((directory / name).read_text()) != read_snapshot(
                prepared, name
            ):
                raise ValueError(f"Saved {name} differs from the prepared split")


def write_artist_comparison(directory, metadata, artist_data):
    objective = metadata["objective"]
    k = metadata["k"]
    artist_path, artists, coverage, eligible, total = artist_data
    results = {
        **metadata,
        "artist_map": str(artist_path),
        "coverage": coverage,
        "eligible_users": eligible,
        "evaluated_users": total,
        "metrics": {},
    }
    for metric in (
        "relevant_groups_hit",
        "two_group_hit",
        "subtopic_recall",
        "recall",
        "target_group_coverage",
    ):
        result = compare(
            Path(metadata["baseline"]),
            objective,
            objective,
            "all",
            k,
            metadata["seed"],
            second_dir=directory,
            metric=metric,
            evaluation_groups=artists,
            summary=True,
        )
        results["metrics"][metric] = result
    path = directory / "artist_comparison.json"
    save_report(path, results)
    primary = results["metrics"]["relevant_groups_hit"]
    print(
        f"{metadata['mode']} vs single: {primary['single_mean']:.4f} -> {primary['multi_mean']:.4f} distinct relevant artists at {k}; paired delta {primary['delta']:+.4f}, 95% CI {primary['ci95']}, n={eligible}/{total}\n{path}",
        flush=True,
    )


def run_study(
    root, dataset, prepared, objective, profile, settings, device, *, report_only=False
):
    from .pipeline import split_fingerprint

    spec = read_spec(dataset)
    # Keep the query-token cap from changing the number of supervised anchors.
    positions = min(settings.sample_positions, settings.anchors_per_row)
    jobs = study_jobs(root, dataset, prepared, objective, profile, positions, device)
    if report_only:
        validate_saved_study(jobs, prepared, settings, positions)
    if dataset.stem == "taobao":
        for mode, (flags, directory) in jobs.items():
            if not report_only:
                experiment.main(flags, replace=True)
            if mode == "off":
                continue
            baseline = jobs["off"][1]
            metrics = {
                metric: compare(
                    baseline,
                    objective,
                    objective,
                    "all",
                    settings.k,
                    settings.seed,
                    metric=metric,
                    second_dir=directory,
                    summary=True,
                )
                for metric in (
                    "recall",
                    "relevant_groups_hit",
                    "two_group_hit",
                    "subtopic_recall",
                )
            }
            path = directory / "category_comparison.json"
            save_report(
                path,
                {
                    "mode": mode,
                    "objective": objective,
                    "baseline": str(baseline),
                    "k": settings.k,
                    "seed": settings.seed,
                    "metrics": metrics,
                },
            )
            print(
                f"{mode} vs single: category comparison at {settings.k} saved to {path}",
                flush=True,
            )
        return
    preparation = json.loads((prepared / "preparation.json").read_text())
    if preparation.get("input_fingerprint") != split_fingerprint(
        dataset, spec, settings
    ):
        raise ValueError("Raw inputs or split settings changed. Run make data first.")
    split = read_snapshot(prepared, "split.json")
    catalog = set(read_snapshot(prepared, "catalog.json"))
    users = set(split["evaluation"])
    active, cohort = discovery_targets(spec, split, settings.test_days)
    cohort["users_with_target"] = sum(bool(items) for items in active.values())
    cohort["users_with_reachable_target"] = sum(
        not catalog.isdisjoint(items) for items in active.values()
    )
    artist_data = (
        None
        if report_only
        else artist_cohort(root / "data/raw/yambda", prepared, sorted(catalog))
    )
    for mode, (flags, directory) in jobs.items():
        if not report_only:
            experiment.main(flags, replace=True)
        hits, slots = score_discoveries(
            directory / f"{objective}.jsonl",
            active,
            catalog,
            users,
            settings.k,
            multi=mode != "off",
        )
        if mode == "off":
            single_hits = hits
            continue
        metadata = {
            "objective": objective,
            "mode": mode,
            "baseline": str(jobs["off"][1]),
            "k": settings.k,
            "seed": settings.seed,
            "sample_positions": positions,
        }
        quality = {
            metric: compare(
                jobs["off"][1],
                objective,
                objective,
                "all",
                settings.k,
                settings.seed,
                second_dir=directory,
                metric=metric,
                summary=True,
            )
            for metric in ("ndcg", "next_hit")
        }
        primary = discovery_comparison(single_hits, hits, settings.seed)
        path = directory / "discovery_comparison.json"
        save_report(
            path,
            {
                **metadata,
                "cohort": cohort,
                "listeners_per_1000": primary,
                "two_exclusive_slots": slots,
                "quality": quality,
            },
        )
        print(
            f"{mode} vs single: repeat discoveries per 1,000 active listeners "
            f"{primary['single_mean']} -> {primary['multi_mean']}; "
            f"paired delta {primary['delta']}, 95% CI {primary['ci95']}, "
            f"n={primary['users']}\n{path}",
            flush=True,
        )
        if artist_data is not None:
            write_artist_comparison(directory, metadata, artist_data)

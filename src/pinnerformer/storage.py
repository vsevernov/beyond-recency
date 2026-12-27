"""Keep reports outside the checkout and publish portable model bundles."""

import errno
import hashlib
import json
import os
import shutil
import tempfile
from contextlib import ExitStack
from pathlib import Path

from .settings import encoder_settings


def checkout_root(location=None):
    for start in (location or Path.cwd(), Path(__file__).resolve()):
        for path in (start, *start.parents):
            if (path / "src/pinnerformer/experiment.py").is_file() and (
                path / "pyproject.toml"
            ).is_file():
                return path
    return None


def data_destination(output, category):
    output = output.resolve()
    root = checkout_root(output)
    if (
        root
        and output.is_relative_to(root)
        and (root / "data" / category) not in output.parents
    ):
        raise ValueError(
            f"Choose a directory below data/{category}/ or outside the checkout"
        )
    return output


def destinations(output, prepare_only, root):
    output = output.resolve()
    if root is None or not output.is_relative_to(root):
        return output, None
    allowed = root / ("data/prepared" if prepare_only else "models")
    if allowed not in output.parents:
        raise ValueError(f"Choose an output below {allowed} or outside the checkout")
    if prepare_only:
        return output, None
    state = Path(os.environ.get("XDG_STATE_HOME") or Path.home() / ".local/state")
    reports = (state / "beyond-recency/runs" / output.relative_to(allowed)).resolve()
    if reports.is_relative_to(root):
        raise ValueError(
            "XDG_STATE_HOME must place training reports outside the checkout"
        )
    return reports, output


def config_reference(config, root):
    config = config.resolve()
    return {
        "path": str(
            config.relative_to(root) if root and config.is_relative_to(root) else config
        ),
        "sha256": hashlib.sha256(config.read_bytes()).hexdigest(),
    }


def prepared_config(manifest, root):
    reference = manifest["dataset_config"]
    path = Path(reference["path"])
    if not path.is_absolute():
        if root is None:
            raise ValueError(f"Open the dataset's checkout to resolve {path}")
        path = root / path
    if hashlib.sha256(path.read_bytes()).hexdigest() != reference["sha256"]:
        raise ValueError(f"Dataset config changed since preparation: {path}")
    return path


def export_models(run, target, settings, specs):
    target.mkdir()
    for spec in specs:
        source = run / spec["name"]
        dest = target / spec["name"]
        dest.mkdir()
        checkpoints = json.loads((source / "checkpoints.json").read_text())
        for name in ("catalog.json", "feature_vocab.json", *checkpoints.values()):
            try:
                os.link(source / name, dest / name)
            except OSError as exc:
                if exc.errno != errno.EXDEV:
                    raise
                shutil.copyfile(source / name, dest / name)
        manifest = {
            "encoder": encoder_settings(settings),
            "events": spec["events"],
            "checkpoints": checkpoints,
        }
        (dest / "model.json").write_text(json.dumps(manifest, indent=2) + "\n")


def publish_directories(pairs, *, replace=False):
    """Keep previous outputs until all staged directories have been installed."""
    with ExitStack() as backups, ExitStack() as rollback:
        for staged, target in pairs:
            if replace and target.exists():
                directory = backups.enter_context(
                    tempfile.TemporaryDirectory(dir=target.parent)
                )
                previous = Path(directory) / "previous"
                target.rename(previous)
                rollback.callback(previous.rename, target)
            staged.rename(target)
            rollback.callback(target.rename, staged)
        rollback.pop_all()


def publish_run(staged, reports, models, settings, specs, *, replace=False):
    if models is None:
        staged.rename(reports)
        return
    models.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=models.parent) as tmp:
        bundle = Path(tmp) / "bundle"
        export_models(staged, bundle, settings, specs)
        publish_directories(((staged, reports), (bundle, models)), replace=replace)

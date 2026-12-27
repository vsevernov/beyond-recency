import csv
import json
import math

import pytest
import torch

from pinnerformer.experiment import main
from pinnerformer.freq_estimator import CountMinSketch
from pinnerformer.loss import LogQCorrection


def test_online_logq_uses_target_counts_and_the_actual_negative_pools():
    correction = LogQCorrection(4, strength=0.5, device="cpu")
    correction.update(torch.tensor([2, 2, 2, 3]))
    labels = torch.tensor([1, 2, 1, 1])
    correction.update(labels)
    assert correction.counts.tolist() == [0, 3, 4, 1, 0]
    assert correction.total == 8
    # Two in-batch negatives (tracks 2 and 1), three uniform draws from four tracks.
    positive = [3 / 4, 1, 3 / 4, 3 / 4]
    negatives = [3 / 4, 3 / 4, 3 / 4, 1, 3 / 4]
    bias = torch.tensor([[math.log(q) for q in (p, *negatives)] for p in positive])
    logits = torch.arange(24).view(4, 6).float()
    actual = correction.adjust_logits(logits, labels, torch.tensor([1, 0]), 3)
    torch.testing.assert_close(actual, logits - 0.5 * bias)
    stats = {}
    blocked = torch.ones(4, 5, dtype=torch.bool)
    blocked[0, 1] = False
    observed = correction.adjust_logits(
        logits,
        labels,
        torch.tensor([1, 0]),
        3,
        stats=stats,
        random_ids=torch.tensor([1, 3, 4]),
        blocked=blocked,
    )
    torch.testing.assert_close(observed, actual)
    # Four positives, three uniform IDs and two in-batch IDs count once per draw.
    freqs = [3, 4, 3, 3, 3, 1, 0, 4, 3]
    assert stats == pytest.approx(
        {
            "freq/mean": sum(freqs) / 9,
            "proba/mean": sum(max(f / 8, 1e-8) for f in freqs) / 9,
            "scores/original": (logits[:, 0].sum().item() + logits[0, 2].item()) / 5,
            "scores/final": (actual[:, 0].sum().item() + actual[0, 2].item()) / 5,
            "log_q/mean": sum(math.log(q) for q in positive + negatives) / 9,
        }
    )


def test_sketch_hash_rows_with_collisions_and_large_ids():
    rng = torch.get_rng_state()
    sketch = CountMinSketch(table_size=4, n_hashes=3, device="cpu")
    assert torch.equal(rng, torch.get_rng_state())
    sketch.update(torch.tensor([], dtype=torch.int64))
    sketch.update(torch.tensor([1, 2, 2], dtype=torch.int32))
    large = 2**40 + 31
    sketch.update(torch.tensor([[1, 2, 6], [7, 11, large]]))
    # Expected hash buckets for salt seed 1234.
    assert sketch.table.tolist() == [[0, 4, 2, 3], [0, 3, 6, 0], [0, 1, 1, 7]]
    assert sketch.estimate(torch.tensor([[1, 2, 3], [6, 7, 11]])).tolist() == [
        [4, 3, 0],
        [1, 3, 1],
    ]
    assert sketch.estimate(torch.tensor(large)).item() == 2


def test_logq_with_sketch_keeps_uniform_sampling_based_on_catalog_size():
    # One bucket forces all tracks to collide. Every estimated probability is 1.
    correction = LogQCorrection(
        8, 1.0, "cpu", freq_estimator="cms", cms_table_size=1, cms_n_hashes=2
    )
    labels = torch.tensor([1, 2, 2])
    correction.update(labels)
    correction.update(labels)
    assert correction.total == 6
    logits = torch.zeros(3, 5)
    actual = correction.adjust_logits(logits, labels, torch.tensor([2, 0]), 2)
    expected = -torch.tensor([2.0, 0.25, 0.25, 2.0, 2.0]).log()
    torch.testing.assert_close(actual, expected.expand_as(logits))


@pytest.mark.parametrize(
    "flag,value", [("--cms-table-size", "0"), ("--cms-n-hashes", "-1")]
)
def test_invalid_sketch_dimensions_fail_before_reading_data(
    tmp_path, capsys, flag, value
):
    output = tmp_path / "run"
    with pytest.raises(SystemExit, match="2"):
        main(
            [
                "--dataset",
                "missing.json",
                "--output",
                str(output),
                "--logq",
                "--freq-estimator",
                "cms",
                flag,
                value,
            ]
        )
    assert flag in capsys.readouterr().err
    assert not output.exists()


@pytest.mark.parametrize("value", ["-0.01", "1.01", "nan", "inf"])
def test_invalid_strength_fails_before_reading_data(tmp_path, capsys, value):
    output = tmp_path / "run"
    with pytest.raises(SystemExit, match="2"):
        main(
            [
                "--dataset",
                "missing.json",
                "--output",
                str(output),
                "--logq",
                "--lambda-logq",
                value,
            ]
        )
    assert "--lambda-logq must be between 0 and 1" in capsys.readouterr().err
    assert not output.exists()


def test_cli_logq_modes_share_split_and_zero_strength_matches_off(
    tmp_path, yambda_data, small_profile
):
    data = yambda_data
    modes = {
        "off": ["--no-logq"],
        "zero": ["--logq", "--lambda-logq", "0"],
        "on": ["--logq"],
        "sketch": [
            "--logq",
            "--freq-estimator",
            "cms",
            "--cms-table-size",
            "1",
            "--cms-n-hashes",
            "2",
        ],
    }
    for name, flags in modes.items():
        output = tmp_path / name
        main(
            [
                "--dataset",
                str(data / "yambda-50m.json"),
                "--output",
                str(output),
                "--objectives",
                "aa",
                "--training-config",
                str(small_profile),
                "--epochs",
                "2",
                "--threads",
                "1",
                "--width",
                "8",
                "--negatives",
                "16",
                *flags,
            ]
        )
        settings = json.loads((output / "run.json").read_text())
        assert settings["logq"] == (name != "off")
        assert settings["lambda_logq"] == (0 if name == "zero" else 1)
        assert settings["freq_estimator"] == ("cms" if name == "sketch" else "exact")
        if name == "sketch":
            assert (settings["cms_table_size"], settings["cms_n_hashes"]) == (1, 2)
    off, zero, on, sketch = [tmp_path / name / "yambda-50m" for name in modes]
    for directory, tag in [
        (off, "off"),
        (zero, "off"),
        (on, "exact-1"),
        (sketch, "cms-1"),
    ]:
        filename = json.loads((directory / "checkpoints.json").read_text())["aa"]
        assert f"_logq-{tag}_" in filename
        assert (directory / filename).is_file()
        with (directory / "aa.scalars.csv").open() as f:
            points = list(csv.DictReader(f))
        stats = {
            "scores/original",
            "scores/final",
            "proba/mean",
            "freq/mean",
            "log_q/mean",
        }
        for key in stats:
            steps = [
                row["iteration"]
                for row in points
                if row["title"] + "/" + row["series"] == key
            ]
            train = [
                row["iteration"]
                for row in points
                if row["title"] == "Loss Train" and row["series"] == "train"
            ]
            assert steps == ([] if tag == "off" else train)
    for artifact in ["catalog.json", "split.json", "popularity.jsonl"]:
        assert (
            (off / artifact).read_bytes()
            == (zero / artifact).read_bytes()
            == (on / artifact).read_bytes()
            == (sketch / artifact).read_bytes()
        )
    for artifact in ["aa.loss.json", "aa.jsonl"]:
        assert (off / artifact).read_bytes() == (zero / artifact).read_bytes()
    assert (off / "aa.loss.json").read_bytes() != (on / "aa.loss.json").read_bytes()
    assert (sketch / "aa.loss.json").read_bytes() != (on / "aa.loss.json").read_bytes()

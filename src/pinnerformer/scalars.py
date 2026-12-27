"""Numeric training history, shared by local runs and optional ClearML reporting."""

import csv
import math


class ScalarWriter:
    def __init__(self, stream, logger=None):
        self.stream = stream
        self.csv = csv.writer(stream)
        self.csv.writerow(("title", "series", "iteration", "value"))
        self.logger = logger

    def add_scalar(self, name, value, step):
        title, series = name.rsplit("/", 1)
        if not math.isfinite(value):
            raise ValueError(f"Nonfinite scalar {name} at step {step}")
        self.csv.writerow((title, series, step, value))
        if self.logger is not None:
            self.logger.report_scalar(
                title=title, series=series, iteration=step, value=value
            )

    def flush(self):
        self.stream.flush()

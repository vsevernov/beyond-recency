import pytest
import torch

from pinnerformer.diagnostics import ValidationRanking


def test_validation_ranking_ignores_masked_scores_and_counts_ties_as_losses():
    accumulator = ValidationRanking()
    accumulator.update(
        torch.ones(3, 1),
        torch.tensor([[1.0, 0.5, 2.0], [0.0, 0.0, 0.0], [2.0, 2.0, 2.0]]),
        torch.tensor([[False, False, True], [True, True, True], [False, False, False]]),
        0,
    )
    # A positive with eleven stronger negatives has rank 12.
    accumulator.update(
        torch.zeros(1, 1), torch.ones(1, 11), torch.zeros(1, 11, dtype=torch.bool), 1
    )
    assert accumulator.pairs == 3
    assert accumulator.values() == pytest.approx(
        {"auc": 1 / 16, "hitrate@10": 2 / 3, "hitrate@50": 1, "hitrate@100": 1}
    )

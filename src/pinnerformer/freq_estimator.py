"""Target count estimators for single-process logQ training."""

import torch

CMS_TABLE_SIZE = 2**22
CMS_N_HASHES = 4


class ExactTrackCounts:
    def __init__(self, num_tracks, device):
        self.table = torch.zeros(num_tracks + 1, dtype=torch.int64, device=device)

    def update(self, labels):
        labels = labels.long().reshape(-1)
        self.table.index_add_(0, labels, torch.ones_like(labels))

    def estimate(self, labels):
        return self.table[labels.long()]


class CountMinSketch:
    """Independent hash rows with deterministic salts."""

    def __init__(self, table_size, n_hashes, device):
        if table_size < 1 or n_hashes < 1:
            raise ValueError("CMS table size and number of hashes must be positive")
        self.table_size = table_size
        self.table = torch.zeros(n_hashes, table_size, dtype=torch.int64, device=device)
        generator = torch.Generator(device="cpu").manual_seed(1234)
        self.salt_a = torch.randint(
            1, 1_000_000, (n_hashes, 1), generator=generator, device="cpu"
        ).to(device)
        self.salt_b = torch.randint(
            0, 1_000_000, (n_hashes, 1), generator=generator, device="cpu"
        ).to(device)

    def _hash_row(self, ids_flat: torch.Tensor, i: int) -> torch.Tensor:
        x = ids_flat * self.salt_a[i] + self.salt_b[i]
        x = x ^ (x >> 17)
        x = x * 2246822519
        x = x ^ (x >> 15)
        return x.abs() % self.table_size

    def update(self, labels):
        labels = labels.long().reshape(-1)
        ones = torch.ones_like(labels)
        for i, row in enumerate(self.table):
            row.index_add_(0, self._hash_row(labels, i), ones)

    def estimate(self, labels):
        shape = labels.shape
        labels = labels.long().reshape(-1)
        counts = self.table[0, self._hash_row(labels, 0)]
        for i in range(1, len(self.table)):
            counts = torch.minimum(counts, self.table[i, self._hash_row(labels, i)])
        return counts.reshape(shape)

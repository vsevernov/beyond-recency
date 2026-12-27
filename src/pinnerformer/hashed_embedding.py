import torch
from torch import nn


class HashedEmbedding(nn.Module):
    def __init__(
        self,
        emb_dim: int = 128,
        n_hashes: int = 8,
        table_size: int = 2_000_000,
        max_hash_salt: int = 2**31 - 1,
        padding_idx: int | None = 0,
        salt_seed: int = 1234,
        sparse: bool = True,
    ):
        super().__init__()
        if n_hashes < 1 or table_size < 1 or emb_dim % n_hashes:
            raise ValueError(
                f"emb_dim ({emb_dim}) must be divisible by n_hashes ({n_hashes}) with positive table dimensions"
            )

        self.emb_dim = emb_dim
        self.n_hashes = n_hashes
        self.table_size = table_size
        self.sub_dim = emb_dim // n_hashes
        self.padding_idx = padding_idx

        self.tables = nn.ModuleList(
            [
                nn.Embedding(table_size, self.sub_dim, sparse=sparse)
                for _ in range(n_hashes)
            ]
        )

        # fixed seed so all ranks hash the same, buffers so checkpoints keep them
        gen = torch.Generator().manual_seed(int(salt_seed))
        self.register_buffer(
            "salt_a",
            torch.randint(
                1, max_hash_salt, (n_hashes,), generator=gen, dtype=torch.long
            ),
        )
        self.register_buffer(
            "salt_b",
            torch.randint(
                0, max_hash_salt, (n_hashes,), generator=gen, dtype=torch.long
            ),
        )

        for table in self.tables:
            nn.init.normal_(table.weight, mean=0.0, std=0.01)

    def _hash(self, ids: torch.Tensor, table_idx: int) -> torch.Tensor:
        x = ids.long() * self.salt_a[table_idx] + self.salt_b[table_idx]
        x = x ^ (x >> 17)
        x = x * 2246822519
        x = x ^ (x >> 15)
        return x.abs() % self.table_size

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        parts = []
        for i, table in enumerate(self.tables):
            bucket_ids = self._hash(ids, i)
            parts.append(table(bucket_ids))
        out = torch.cat(parts, dim=-1)
        if self.padding_idx is not None:
            pad_mask = (ids == self.padding_idx).unsqueeze(-1)
            out = out.masked_fill(pad_mask, 0.0)
        return out

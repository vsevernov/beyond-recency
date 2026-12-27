"""Validation ranking and embedding diagnostics."""

import torch

from .hashed_embedding import HashedEmbedding
from .interest_metrics import NEAR_DUPLICATE_COSINE


class ValidationRanking:
    def __init__(self):
        self.pairs = self.wins = self.negatives = 0
        self.slot_wins = None
        self.slot_pairs = self.near_pairs = self.labeled_pairs = 0
        self.tied_winners = 0
        self.hits = dict.fromkeys((10, 50, 100), 0)

    @torch.no_grad()
    def update(self, positive, scores, blocked, batch_step):
        if scores.shape[0] > 4096:
            rng = torch.Generator(device=scores.device).manual_seed(
                1_000_003 + batch_step
            )
            rows = torch.randperm(scores.shape[0], generator=rng, device=scores.device)[
                :4096
            ]
            positive, scores, blocked = positive[rows], scores[rows], blocked[rows]
        valid = ~blocked
        eligible = valid.any(dim=1)
        beaten = ((scores >= positive) & valid).sum(dim=1)
        self.pairs += eligible.sum().item()
        self.negatives += valid.sum().item()
        self.wins += ((scores < positive) & valid).sum().item()
        for k in self.hits:
            self.hits[k] += ((beaten < k) & eligible).sum().item()

    @torch.no_grad()
    def update_interests(self, queries, positive_by_slot):
        # One observation per labeled pair, including repeated labels of AA anchors.
        slots = queries.size(1)
        i, j = torch.triu_indices(slots, slots, 1, device=queries.device)
        vectors = torch.nn.functional.normalize(queries.float(), dim=-1)
        cosines = (vectors @ vectors.transpose(1, 2))[:, i, j]
        self.near_pairs += (cosines >= NEAR_DUPLICATE_COSINE).sum().item()
        self.slot_pairs += cosines.numel()
        scores = positive_by_slot.detach().float()
        winners = scores >= scores.amax(1, keepdim=True) - 1e-6
        ties = winners.sum(1, keepdim=True)
        self.tied_winners += (ties > 1).sum().item()
        self.labeled_pairs += len(queries)
        wins = (winners / ties).sum(dim=0).cpu()
        self.slot_wins = wins if self.slot_wins is None else self.slot_wins + wins

    def values(self):
        values = {}
        if self.slot_wins is not None:
            shares = self.slot_wins / self.labeled_pairs
            values["near_duplicate_pairs"] = self.near_pairs / self.slot_pairs
            values["positive_winner_tie_rate"] = self.tied_winners / self.labeled_pairs
            values["dominant_positive_slot_share"] = shares.max().item()
            for i, share in enumerate(shares.tolist(), start=1):
                values[f"positive_slot_{i}_share"] = share
        if not self.pairs:
            return values
        return {
            **values,
            "auc": self.wins / self.negatives,
            **{f"hitrate@{k}": n / self.pairs for k, n in self.hits.items()},
        }


class EmbeddingDiagnostics:
    def __init__(self, model):
        table = model.track_embeddings
        hashed = isinstance(table, HashedEmbedding)
        tables = table.tables if hashed else (table,)
        rng = torch.Generator().manual_seed(7)
        self.samples = []
        self.frozen_norm = None
        frozen = model.pretrained_track_embeddings
        if frozen is not None and frozen.num_embeddings > 1:
            count = frozen.num_embeddings - 1
            ids = torch.randint(1, count + 1, (min(4096, count),), generator=rng)
            self.frozen_norm = self._mean_norm(
                [frozen.weight.detach()[ids.to(frozen.weight.device)].float()]
            )
        # The learned table excludes padding. Hash bucket zero is a normal row.
        for embedding in tables:
            first = 0 if hashed else 1
            rows = embedding.weight.shape[0] - first
            if rows:
                ids = torch.randint(
                    first, first + rows, (min(4096, rows),), generator=rng
                )
                ids = ids.to(embedding.weight.device)
                baseline = embedding.weight.detach()[ids].float()
                self.samples.append((embedding.weight, ids, baseline))
        self.initial_norm = self._mean_norm(self._rows()) if self.samples else None

    def _rows(self):
        return [weight.detach()[ids].float() for weight, ids, _ in self.samples]

    @staticmethod
    def _mean_norm(rows):
        return (
            torch.stack([vectors.norm(dim=-1).mean() for vectors in rows]).mean().item()
        )

    def record(self, writer, model, step):
        writer.add_scalar(
            "model/temperature",
            model.log_temp.detach().exp().clamp(0.01, 100).item(),
            step,
        )
        if step == 0 and self.frozen_norm is not None:
            writer.add_scalar("embeddings/frozen_norm", self.frozen_norm, step)
        if self.samples:
            rows = self._rows()
            drift = [
                current - initial
                for current, (_, _, initial) in zip(rows, self.samples)
            ]
            writer.add_scalar("embeddings/norm", self._mean_norm(rows), step)
            writer.add_scalar(
                "embeddings/drift",
                self._mean_norm(drift) / max(self.initial_norm, 1e-12),
                step,
            )

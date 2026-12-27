"""Single-process sampled softmax with user-level weighting and false-negative masks."""

import math

import torch
import torch.nn.functional as F

from .freq_estimator import (
    CMS_N_HASHES,
    CMS_TABLE_SIZE,
    CountMinSketch,
    ExactTrackCounts,
)


class LogQCorrection:
    """Online target frequencies for one dataset and training objective."""

    def __init__(
        self,
        num_tracks,
        strength,
        device,
        *,
        freq_estimator="exact",
        cms_table_size=CMS_TABLE_SIZE,
        cms_n_hashes=CMS_N_HASHES,
    ):
        self.num_tracks = num_tracks
        if freq_estimator == "exact":
            self.estimator = ExactTrackCounts(num_tracks, device)
        elif freq_estimator == "cms":
            self.estimator = CountMinSketch(cms_table_size, cms_n_hashes, device)
        else:
            raise ValueError("freq_estimator must be 'exact' or 'cms'")
        self.total = 0
        self.strength = strength

    @property
    def counts(self):
        return self.estimator.table

    @torch.no_grad()
    def update(self, labels):
        self.estimator.update(labels)
        self.total += labels.numel()

    def adjust_logits(
        self,
        logits,
        labels,
        inbatch_positions,
        num_random,
        *,
        stats=None,
        random_ids=None,
        blocked=None,
    ):
        # Columns are [positive | uniform negatives | sampled batch positives].
        counts = self.estimator.estimate(labels)
        probability = (counts.float() / max(self.total, 1)).clamp_min(1e-8)
        positive_logq = probability.log() + math.log(max(1, inbatch_positions.numel()))
        uniform_logq = math.log(num_random / self.num_tracks) if num_random else 0.0
        negative_logq = torch.cat(
            (
                positive_logq.new_full((num_random,), uniform_logq),
                positive_logq[inbatch_positions],
            )
        )
        corrected = torch.cat(
            (
                logits[:, :1] - self.strength * positive_logq[:, None],
                logits[:, 1:] - self.strength * negative_logq,
            ),
            dim=1,
        )
        if stats is not None:
            # Count one entry per sampled ID (duplicates included).
            with torch.no_grad():
                frequencies = torch.cat(
                    (
                        counts,
                        self.estimator.estimate(random_ids),
                        counts[inbatch_positions],
                    )
                ).float()
                stats["freq/mean"] = frequencies.mean().item()
                stats["proba/mean"] = (
                    (frequencies / max(self.total, 1)).clamp_min(1e-8).mean().item()
                )
                stats["log_q/mean"] = (
                    torch.cat((positive_logq, negative_logq)).mean().item()
                )
                valid_count = (~blocked).sum() + labels.numel()
                for series, scores in (("original", logits), ("final", corrected)):
                    total = scores[:, 0].sum(dtype=torch.float32) + scores[
                        :, 1:
                    ].masked_fill(blocked, 0).sum(dtype=torch.float32)
                    stats[f"scores/{series}"] = (total / valid_count).item()
        return corrected


def user_item_matrix(unmasked_targets, user_of_pair, n_users, neg_ids):
    """Match (user, candidate) keys without allocating a float per pair and negative."""
    if not neg_ids.numel() or not unmasked_targets.numel():
        return neg_ids.new_zeros((n_users, neg_ids.numel()), dtype=torch.bool)
    stride = torch.maximum(unmasked_targets.max(), neg_ids.max()) + 1
    keys = (user_of_pair * stride + unmasked_targets).sort().values
    rows = torch.arange(n_users, device=neg_ids.device)
    candidates = rows[:, None] * stride + neg_ids
    positions = torch.searchsorted(keys, candidates).clamp_max(keys.numel() - 1)
    return keys[positions] == candidates


def user_positive_mask(unmasked_targets, user_of_pair, n_users, neg_ids):
    """(n_pairs, n_neg) bool, per-pair version of user_item_matrix (§3.3.1)."""
    return user_item_matrix(unmasked_targets, user_of_pair, n_users, neg_ids)[
        user_of_pair
    ]


def user_positive_set_mask(user_positives, user_of_pair, neg_ids, num_items=None):
    """(n_pairs, n_neg) bool, True if neg j is in the row's user_positives (batch, P), 0 is padding.

    Uses sorted search since a broadcast compare is ~1GB per step.
    """
    batch_size, _ = user_positives.shape
    device = user_positives.device
    if num_items is None:
        stride = int(max(user_positives.max(), neg_ids.max()).item()) + 1
    else:
        stride = int(num_items) + 1
    rows = torch.arange(batch_size, device=device, dtype=torch.long).unsqueeze(1)
    keys = (rows * stride + user_positives)[user_positives > 0]
    n_neg = neg_ids.numel()
    if keys.numel() == 0:
        return torch.zeros(user_of_pair.numel(), n_neg, dtype=torch.bool, device=device)
    keys, _ = keys.sort()
    queries = (rows * stride + neg_ids.view(1, -1)).reshape(-1)
    idx = torch.searchsorted(keys, queries).clamp(max=keys.numel() - 1)
    found = (keys[idx] == queries).view(batch_size, n_neg)
    return found[user_of_pair]


def flatten_pairs(users_embs, targets, targets_mask):
    """Flatten to (n_pairs, ...). 3d targets_mask means aa slots, user emb gets repeated per slot."""
    if targets_mask.dim() == 3:
        users_embs = users_embs.unsqueeze(2).expand(
            *targets_mask.shape, *users_embs.shape[2:]
        )
    return users_embs[targets_mask], targets[targets_mask]


def sampled_softmax(
    model,
    embeddings,
    batch,
    step,
    *,
    logq=None,
    inbatch_negatives=5000,
    mask_all_user_positives=True,
    ranking=None,
    logq_stats=None,
):
    targets, mask = batch["targets"], batch["targets_mask"]
    queries, labels = flatten_pairs(embeddings, targets, mask)
    if labels.numel() == 0:
        return (
            queries.sum() + model.get_track_embeddings(labels).sum() + model.log_temp
        ) * 0
    rows = mask.nonzero(as_tuple=True)[0]
    users, user_of_row = batch["user_index"].reshape(-1).unique(return_inverse=True)
    owners = user_of_row[rows]
    gen = torch.Generator(device=labels.device).manual_seed(42 + step)
    selected = torch.randperm(labels.numel(), device=labels.device, generator=gen)[
        :inbatch_negatives
    ]
    negatives = torch.cat((batch["negatives"], labels[selected]))
    scores = queries @ model.get_track_embeddings(negatives).T
    if queries.ndim == 3:
        scores = scores.amax(dim=1)
    blocked = user_positive_mask(labels, owners, users.numel(), negatives)
    if mask_all_user_positives:
        blocked |= user_positive_set_mask(
            batch["user_positives"],
            rows,
            negatives,
            model.num_tracks,
        )
    candidates = model.get_track_embeddings(labels)
    if queries.ndim == 3:
        positive_by_slot = (queries * candidates[:, None]).sum(-1)
        positive = positive_by_slot.amax(dim=1, keepdim=True)
        if ranking is not None:
            ranking.update_interests(queries, positive_by_slot)
    else:
        positive = (queries * candidates).sum(-1, keepdim=True)
    if ranking is not None:
        ranking.update(positive, scores, blocked, step)
    logits = torch.cat((positive, scores.masked_fill(blocked, -1e4)), dim=1)
    temperature = model.log_temp.exp().clamp(0.01, 100)
    logits = logits / temperature
    if logq is not None:
        logits = logq.adjust_logits(
            logits,
            labels,
            selected,
            batch["negatives"].numel(),
            stats=logq_stats,
            random_ids=batch["negatives"],
            blocked=blocked,
        )
    per_pair = F.cross_entropy(logits, torch.zeros_like(labels), reduction="none")
    counts = owners.bincount()
    return (per_pair / counts[owners]).sum() / (counts > 0).sum()

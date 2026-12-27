"""Causal multi-interest readouts over the public PinnerFormer backbone."""

import torch
from torch import nn


def supervised_anchors(mask, limit, step):
    """Select labeled positions, always keeping the latest when subsampling."""
    valid = mask.any(-1) if mask.ndim == 3 else mask
    count = max(1, int(valid.sum(1).max()))
    positions = torch.arange(valid.size(1), device=mask.device).expand_as(valid)
    if limit is not None and count > limit:
        generator = torch.Generator(device=mask.device).manual_seed(step)
        priority = torch.rand(valid.shape, generator=generator, device=mask.device)
        latest = positions.masked_fill(~valid, -1).amax(1, keepdim=True)
        priority = priority.masked_fill(positions == latest, 2)
        indices = priority.masked_fill(~valid, -1).topk(limit, dim=1).indices
    else:
        indices = positions.masked_fill(~valid, -1).topk(count, dim=1).indices
    # Preserve chronological pair order for negative sampling across readouts.
    indices = (
        indices.masked_fill(~valid.gather(1, indices), valid.size(1)).sort(dim=1).values
    )
    selected = indices < valid.size(1)
    return indices.masked_fill(~selected, 0), selected


def tower_queries(encoder, history, visible, anchors, tokens):
    batch, length, width = history.shape
    count, slots = anchors.size(1), tokens.size(0)
    extra = tokens.repeat(count, 1).expand(batch, -1, -1)
    total = length + count * slots
    # True blocks attention. History never reads queries; groups cannot communicate.
    blocked = torch.ones(batch, total, total, dtype=torch.bool, device=history.device)
    positions = torch.arange(length, device=history.device)
    blocked[:, :length, :length] = (positions[:, None] < positions) | ~visible[:, None]
    cutoff = anchors.repeat_interleave(slots, dim=1)
    blocked[:, length:, :length] = (positions > cutoff.unsqueeze(-1)) | ~visible[
        :, None
    ]
    q = torch.arange(count * slots, device=history.device)
    blocked[:, length:, length:] = (q[:, None] // slots != q // slots) | (
        q[:, None] < q
    )
    heads = encoder.layers[0].self_attn.num_heads
    states = encoder(
        torch.cat((history, extra.to(history.dtype)), dim=1),
        mask=blocked.repeat_interleave(heads, dim=0),
        is_causal=False,
    )
    return states[:, length:].reshape(batch, count, slots, width)


class PerAnchorHead(nn.Module):
    """Read the causal prefix at each requested anchor, then mix ordered slots."""

    def __init__(self, width, slots, heads, scale):
        super().__init__()
        self.probes = nn.Parameter(torch.randn(slots, width))
        self.prefix_norm = nn.LayerNorm(width)
        self.prefix_attention = nn.MultiheadAttention(width, heads, batch_first=True)
        self.slot_norm = nn.LayerNorm(width)
        self.slot_attention = nn.MultiheadAttention(width, heads, batch_first=True)
        self.ffn = nn.Sequential(
            nn.LayerNorm(width),
            nn.Linear(width, width * scale),
            nn.GELU(),
            nn.Linear(width * scale, width),
        )
        # Match the shared single-vector state before the first update.
        for layer in (
            self.prefix_attention.out_proj,
            self.slot_attention.out_proj,
            self.ffn[-1],
        ):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward(self, states, visible, anchors):
        batch, length, width = states.shape
        rows = torch.arange(batch, device=states.device)
        base = states[rows[:, None], anchors].unsqueeze(2)
        slots = self.probes.size(0)
        probes = self.prefix_norm(base + self.probes).flatten(1, 2)
        blocked = (
            torch.arange(length, device=states.device) > anchors.unsqueeze(-1)
        ) | ~visible[:, None]
        blocked = blocked.repeat_interleave(slots, dim=1).repeat_interleave(
            self.prefix_attention.num_heads, dim=0
        )
        read, _ = self.prefix_attention(
            probes, states, states, attn_mask=blocked, need_weights=False
        )
        interests = (base + read.reshape(batch, -1, slots, width)).reshape(
            -1, slots, width
        )
        normed = self.slot_norm(interests)
        ordered = torch.ones(slots, slots, dtype=torch.bool, device=states.device).triu(
            1
        )
        mixed, _ = self.slot_attention(
            normed, normed, normed, attn_mask=ordered, need_weights=False
        )
        interests = interests + mixed
        return (interests + self.ffn(interests)).reshape(batch, -1, slots, width)

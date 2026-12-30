"""PinnerFormer encoder with trainable or pretrained track representations."""

import torch
from torch import nn
from torch.nn import functional as F

from .hashed_embedding import HashedEmbedding
from .multi_interest import PerAnchorHead, tower_queries
from .time_encoding import TimestampEncoding


class PinnerFormer(nn.Module):
    def __init__(
        self,
        num_tracks,
        num_event_types,
        width=128,
        max_seq_len=256,
        *,
        num_layers=8,
        retrieval_dim=None,
        sequence_origin="oldest",
        use_listen_duration=False,
        num_heads=4,
        ffn_scale=4,
        dropout=0.1,
        track_emb_dim=None,
        hashed_embeddings=False,
        hashed_n_hashes=8,
        hashed_table_size=2_000_000,
        sparse_hash_grads=True,
        track_group_emb_dim=64,
        event_type_emb_dim=16,
        organic_emb_dim=16,
        num_track_groups=0,
        organic_values=(),
        num_surfaces=0,
        pretrained_tracks=None,
        interest_mode="off",
        num_interests=4,
    ):
        super().__init__()
        retrieval_dim = width if retrieval_dim is None else retrieval_dim
        if sequence_origin not in ("oldest", "latest"):
            raise ValueError(f"Unknown sequence_origin {sequence_origin!r}")
        self.sequence_origin = sequence_origin
        self.use_listen_duration = use_listen_duration
        track_emb_dim = width if track_emb_dim is None else track_emb_dim
        self.use_sparse_embeddings = True
        self.num_tracks = num_tracks
        self.pretrained_track_embeddings = None
        self.candidate_mlp = None
        self.candidate_input_norm = None
        trainable_tracks = num_tracks
        if pretrained_tracks is not None:
            embedding_indices, frozen_vectors = pretrained_tracks
            trainable_tracks = num_tracks - len(frozen_vectors)
            self.register_buffer("track_embedding_indices", embedding_indices.clone())
            padding = frozen_vectors.new_zeros((1, frozen_vectors.shape[1]))
            self.pretrained_track_embeddings = nn.Embedding.from_pretrained(
                torch.cat((padding, frozen_vectors)), freeze=True, padding_idx=0
            )
            track_emb_dim = frozen_vectors.shape[1]
            # LayerNorm of one scalar discards the entire feature.
            if track_emb_dim > 1:
                self.candidate_input_norm = nn.LayerNorm(track_emb_dim)
            self.candidate_mlp = nn.Sequential(
                nn.Linear(track_emb_dim, width * ffn_scale),
                nn.GELU(),
                nn.Linear(width * ffn_scale, retrieval_dim),
            )
        self.id_candidate_projection = (
            nn.Linear(track_emb_dim, retrieval_dim, bias=False)
            if pretrained_tracks is None and track_emb_dim != retrieval_dim
            else None
        )
        if hashed_embeddings:
            self.track_embeddings = HashedEmbedding(
                track_emb_dim,
                hashed_n_hashes,
                hashed_table_size,
                sparse=sparse_hash_grads,
            )
        else:
            self.track_embeddings = nn.Embedding(
                trainable_tracks + 1, track_emb_dim, padding_idx=0, sparse=True
            )
            nn.init.normal_(self.track_embeddings.weight, std=0.01)
            with torch.no_grad():
                self.track_embeddings.weight[0].zero_()
        self.track_group_embeddings = nn.Embedding(
            num_track_groups + 1,
            track_group_emb_dim,
            padding_idx=0,
            sparse=self.use_sparse_embeddings,
        )
        self.event_type_embeddings = nn.Embedding(
            num_event_types + 1,
            event_type_emb_dim,
            padding_idx=0,
            sparse=self.use_sparse_embeddings,
        )
        self.is_organic_embeddings = nn.Embedding(
            len(organic_values) + 1,
            organic_emb_dim,
            padding_idx=0,
            sparse=self.use_sparse_embeddings,
        )
        # Input values are -1 for missing/padding, then the native Yambda 0 and 1.
        # Values absent from training also use the zero embedding row.
        organic_embedding_indices = torch.zeros(3, dtype=torch.long)
        for index, value in enumerate(organic_values, start=1):
            organic_embedding_indices[value + 1] = index
        self.register_buffer(
            "organic_embedding_indices", organic_embedding_indices, persistent=False
        )

        for emb in [
            self.track_group_embeddings,
            self.event_type_embeddings,
            self.is_organic_embeddings,
        ]:
            nn.init.normal_(emb.weight, mean=0.0, std=0.01)
            with torch.no_grad():
                emb.weight[emb.padding_idx].fill_(0.0)

        self.surface_embeddings = None
        if num_surfaces:
            self.surface_embeddings = nn.Embedding(
                num_surfaces + 1,
                event_type_emb_dim,
                padding_idx=0,
                sparse=self.use_sparse_embeddings,
            )
            nn.init.normal_(self.surface_embeddings.weight, std=0.01)
            with torch.no_grad():
                self.surface_embeddings.weight[0].zero_()

        self.positional_embeddings = nn.Embedding(max_seq_len, width)
        nn.init.normal_(self.positional_embeddings.weight, mean=0.0, std=0.01)

        self.embeddings_dropout = nn.Dropout(dropout)

        self.ts_encoding = TimestampEncoding(p_rel=32)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=width,
            nhead=num_heads,
            dim_feedforward=width * ffn_scale,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )

        self.encoder = nn.TransformerEncoder(
            encoder_layer, num_layers=num_layers, enable_nested_tensor=False
        )

        self.user_head = nn.Sequential(
            nn.LayerNorm(width),
            nn.Linear(width, width * ffn_scale),
            nn.GELU(),
            nn.Linear(width * ffn_scale, retrieval_dim),
        )

        self.input_projection = nn.Linear(
            track_emb_dim
            + track_group_emb_dim
            + event_type_emb_dim
            + organic_emb_dim
            + (event_type_emb_dim if num_surfaces else 0)
            + self.ts_encoding.output_dim
            + int(use_listen_duration),
            width,
        )

        if interest_mode not in ("off", "query_tokens", "per_anchor"):
            raise ValueError(f"Unknown interest_mode {interest_mode!r}")
        if interest_mode != "off" and num_interests < 2:
            raise ValueError("Multi-interest retrieval requires at least two slots")
        self.interest_mode = interest_mode
        if interest_mode == "query_tokens":
            self.interest_queries = nn.Parameter(torch.randn(num_interests, width))
        elif interest_mode == "per_anchor":
            self.interest_head = PerAnchorHead(
                width, num_interests, num_heads, ffn_scale
            )

        self.log_temp = nn.Parameter(torch.tensor(0.0))

    def lookup_tracks(self, track_indices):
        if self.pretrained_track_embeddings is None:
            return self.track_embeddings(track_indices)
        indices = self.track_embedding_indices[track_indices]
        pretrained = self.pretrained_track_embeddings(indices.clamp_min(0))
        # The hash operates on the global catalog ID, including for missing vectors.
        fallback_ids = (
            track_indices.masked_fill(indices >= 0, 0)
            if isinstance(self.track_embeddings, HashedEmbedding)
            else (-indices).clamp_min(0)
        )
        fallback = self.track_embeddings(fallback_ids)
        return pretrained + fallback

    def get_track_embeddings(self, track_indices):
        tracks = self.lookup_tracks(track_indices)
        if self.id_candidate_projection is not None:
            tracks = self.id_candidate_projection(tracks)
        if self.candidate_mlp is not None:
            if self.candidate_input_norm is not None:
                tracks = self.candidate_input_norm(tracks)
            tracks = self.candidate_mlp(tracks).masked_fill(
                (track_indices == 0).unsqueeze(-1), 0.0
            )
        return F.normalize(tracks, dim=-1, eps=1e-6)

    def get_users_embeddings(
        self,
        track_indices,
        track_group_indices,
        event_type_ids,
        is_organic,
        seq_mask,
        timestamps,
        time_since_previous,
        normalize_output: bool = True,
        *,
        anchors=None,
        listen_seconds=None,
        surface_indices=None,
    ):
        seq_len = track_indices.size(1)
        pos_ids = torch.arange(seq_len, device=track_indices.device).unsqueeze(0)

        if self.sequence_origin == "latest":
            # Keep chronological storage and the usual causal mask. In the paper
            # the latest real action receives positional embedding zero.
            last = (seq_mask.sum(1, keepdim=True) - 1).clamp_min(0)
            pos_ids = (last - pos_ids).clamp_min(0)
            relative_time = (timestamps.gather(1, last) - timestamps).masked_fill(
                ~seq_mask, 0
            )
        else:
            relative_time = (timestamps - timestamps[:, :1]).clamp_min(0)
        time_features = self.ts_encoding(timestamps, relative_time, time_since_previous)

        features = [
            self.lookup_tracks(track_indices),
            self.track_group_embeddings(track_group_indices),
            self.event_type_embeddings(event_type_ids),
            self.is_organic_embeddings(self.organic_embedding_indices[is_organic + 1]),
            time_features,
        ]
        if self.surface_embeddings is not None:
            if surface_indices is None:
                surface_indices = torch.zeros_like(event_type_ids)
            features.append(self.surface_embeddings(surface_indices))
        if self.use_listen_duration:
            if listen_seconds is None:
                raise ValueError(
                    "This encoder needs listen_seconds in the input shards"
                )
            features.append(
                listen_seconds.masked_fill(listen_seconds <= 0, 1).log().unsqueeze(-1)
            )
        x = torch.cat(features, dim=-1)

        x = self.input_projection(x)
        x = x + self.positional_embeddings(pos_ids)

        x = self.embeddings_dropout(x)
        if self.interest_mode != "off" and anchors is None:
            anchors = seq_mask.sum(1, keepdim=True) - 1
        if self.interest_mode == "query_tokens":
            x = tower_queries(self.encoder, x, seq_mask, anchors, self.interest_queries)
        else:
            x = self._history_states(x, seq_mask)
            if self.interest_mode == "per_anchor":
                x = self.interest_head(x, seq_mask, anchors)
        x = self.user_head(x)
        if normalize_output:
            x = F.normalize(x, dim=-1, eps=1e-6)
        if self.interest_mode == "off":
            x = x.masked_fill(~seq_mask.unsqueeze(-1), 0.0)
        return x

    def _history_states(self, x, seq_mask):
        seq_len = x.size(1)
        attn_mask = torch.triu(
            torch.ones(seq_len, seq_len, device=x.device, dtype=torch.bool),
            diagonal=1,
        )
        return self.encoder(x, mask=attn_mask, src_key_padding_mask=~seq_mask)

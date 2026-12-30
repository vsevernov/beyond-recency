import random
from collections import defaultdict

import numpy as np
import polars as pl
import torch
from torch.utils.data import Dataset, get_worker_info


def _int_array(col: pl.Series, dtype) -> np.ndarray:
    """Downcast that raises on overflow."""
    arr = col.to_numpy()
    if arr.size and np.dtype(dtype).itemsize < arr.dtype.itemsize:
        info = np.iinfo(dtype)
        lo, hi = arr.min(), arr.max()
        if lo < info.min or hi > info.max:
            raise ValueError(
                f"{col.name}: values [{lo}, {hi}] do not fit {np.dtype(dtype).name}"
            )
    return arr.astype(dtype, copy=False)


def _pad_to(arr: np.ndarray, length: int, fill: int = 0) -> torch.Tensor:
    out = np.full(length, fill, dtype=np.int64)
    out[: len(arr)] = arr
    return torch.from_numpy(out)


class _Ragged:
    """Per-user view over a CSR array. Setting an item stores an override."""

    def __init__(self, values: np.ndarray, offsets: np.ndarray):
        self.values = values
        self.offsets = offsets
        self._overrides = {}

    def __len__(self):
        return len(self.offsets) - 1

    def __getitem__(self, u):
        if u in self._overrides:
            return self._overrides[u]
        return self.values[self.offsets[u] : self.offsets[u + 1]]

    def __setitem__(self, u, value):
        self._overrides[u] = np.asarray(value, dtype=np.int64)


class PinnerFormerBaseDataset(Dataset):
    def __init__(self, df, max_seq_len=256, pad_idx=0):
        self.max_seq_len = max_seq_len
        self.pad_idx = pad_idx

        dtype = df.schema["timestamp"]
        timestamp = pl.col("timestamp")
        if dtype.is_integer():
            timestamp = timestamp.cast(pl.Int64)
        elif dtype == pl.String:
            timestamp = timestamp.str.to_datetime().dt.epoch("s")
        elif isinstance(dtype, pl.Datetime) or dtype == pl.Date:
            timestamp = timestamp.dt.epoch("s")
        else:
            raise ValueError("timestamp must contain integer seconds or dates/times")
        df = df.with_columns(timestamp.alias("timestamp"))

        # an Int64 ms column would slip through above
        _max_ts = df["timestamp"].max()
        if _max_ts is not None and _max_ts > 100_000_000_000:
            raise ValueError(
                f"timestamp looks like milliseconds (max={_max_ts}), but the dataset "
                "expects epoch SECONDS. Convert upstream (divide by 1000 / see to_epoch_seconds)."
            )

        # ts ties are common, train and serve must sort the same way
        df = df.sort(
            ["user_index", "timestamp", "track_index", "event_type_id", "is_organic"],
            maintain_order=True,
        )

        # numpy, not lists, so forked workers share memory instead of copying on refcount
        uid = df["user_index"].to_numpy()
        if uid.size:
            starts = np.flatnonzero(np.diff(uid)) + 1
            self.offsets = np.concatenate([[0], starts, [uid.size]]).astype(np.int64)
        else:
            self.offsets = np.zeros(1, dtype=np.int64)
        self.users_ids = uid[self.offsets[:-1]].astype(np.int64)
        self.track_indices = _int_array(df["track_index"], np.int32)
        self.event_type_ids = _int_array(df["event_type_id"], np.int32)
        self.track_group_indices = _int_array(df["track_group_index"], np.int32)
        self.is_organic = _int_array(df["is_organic"], np.int32)
        self.surface_indices = (
            _int_array(df["surface_index"], np.int32) if "surface_index" in df else None
        )
        self.listen_seconds = (
            df["listen_seconds"].fill_null(0).to_numpy()
            if "listen_seconds" in df
            else None
        )
        self.ts = _int_array(df["timestamp"], np.int64)
        self.is_positive = _int_array(df["is_positive"], np.int8)
        # positives in [a, b) = pos_prefix[b] - pos_prefix[a]
        self.pos_idx = np.flatnonzero(self.is_positive == 1)
        self.pos_prefix = np.concatenate(
            [[0], np.cumsum(self.is_positive == 1)]
        ).astype(np.int64)

    def __len__(self):
        return len(self.users_ids)

    def _padded(self, arr, start, end, dtype=np.int64, fill=None):
        out = np.full(
            self.max_seq_len, self.pad_idx if fill is None else fill, dtype=dtype
        )
        out[: end - start] = arr[start:end]
        return torch.from_numpy(out)

    def _optional_features(self, start, end):
        result = {}
        if self.listen_seconds is not None:
            seconds = self._padded(self.listen_seconds, start, end, dtype=np.float32)
            result["listen_seconds"] = seconds.unsqueeze(0)
        if self.surface_indices is not None:
            result["surface_indices"] = self._padded(
                self.surface_indices, start, end
            ).unsqueeze(0)
        return result


TRAIN_MODES = ("daa", "aa", "dla_time", "dla_pos")


class PinnerFormerTrainDataset(PinnerFormerBaseDataset):
    """Input is the last max_seq_len actions up to a cutoff T.

    ===========  ==================  ==================  ==========================
    mode         window anchor       window unit         targets per read position
    ===========  ==================  ==================  ==========================
    ``aa``       global (T, T+K]     time (K days)       all labels, last position only
    ``daa``      global (T, T+K]     time (K days)       one random
    ``dla_time`` local (t_i, t_i+K]  time (K days)       one random
    ``dla_pos``  local (i, i+N]      position (N steps)  one random
    ===========  ==================  ==================  ==========================

    aa targets are (batch, seq_len, max_labels), the rest are 2d.
    observed_until is the end of the extraction window in epoch seconds.
    """

    def __init__(
        self,
        df,
        observed_until: int,
        max_seq_len=256,
        target_window_days=28,
        pad_idx=0,
        mode="daa",
        n_sample_positions: int | None = None,
        max_labels: int = 32,
        min_hist: int = 1,
        deterministic: bool = False,
        target_window_positions: int = 20,
        cutoff_policy: str = "random",
        mask_positives_cap: int = 512,
        sequences_per_user: int = 1,
        daa_label_pool: str = "window",
        allow_unsupervised=False,
    ):
        super().__init__(df, max_seq_len=max_seq_len, pad_idx=pad_idx)
        if daa_label_pool not in ("window", "sampled"):
            raise ValueError(
                f"daa_label_pool must be 'window' or 'sampled', got {daa_label_pool!r}"
            )
        self.daa_label_pool = daa_label_pool
        self.sequences_per_user = max(1, int(sequences_per_user))
        self.mask_positives_cap = max(1, int(mask_positives_cap))
        if mode not in TRAIN_MODES:
            raise ValueError(f"mode={mode!r} is not one of {TRAIN_MODES}")
        self.target_window_sec = target_window_days * 24 * 60 * 60
        self.target_window_positions = max(1, int(target_window_positions))
        self.observed_until = int(observed_until)
        self.mode = mode
        self.n_sample_positions = n_sample_positions
        self.max_labels = max_labels
        self.min_hist = max(1, min_hist)
        self.deterministic = deterministic

        # 'last' = same slice inference reads
        if cutoff_policy not in ("random", "last"):
            raise ValueError(
                f"cutoff_policy must be 'random' or 'last', got {cutoff_policy!r}"
            )
        self.cutoff_policy = cutoff_policy

        if cutoff_policy == "last":
            self.cutoffs_list = None
            self.n_with_cutoff = len(self.users_ids)
            return

        cut_local, cut_offsets = self._valid_cutoffs()
        self.cutoffs_list = _Ragged(cut_local, cut_offsets)
        self.n_with_cutoff = int((np.diff(cut_offsets) > 0).sum())
        # empty DDP shard is fine
        if (
            not allow_unsupervised
            and len(self.users_ids) > 0
            and self.n_with_cutoff == 0
        ):
            raise ValueError(
                f"No training cutoff with future positives for {mode}, horizon {target_window_days} days"
            )

    def _valid_cutoffs(self):
        """Cutoffs whose window has a positive. aa/daa also need the window fully observed.

        Cutoffs land on the last action of a second so one order is never split
        between input and labels.
        """
        n = self.ts.size
        n_users = len(self.offsets) - 1
        idx = np.arange(n, dtype=np.int64)
        user_of = np.repeat(np.arange(n_users, dtype=np.int64), np.diff(self.offsets))
        local = idx - self.offsets[user_of]
        user_end = self.offsets[user_of + 1]

        window_start = self._searchsorted_per_user(user_of, self.ts)
        if self.mode == "dla_pos":
            own_end = np.minimum(window_start + self.target_window_positions, user_end)
        else:
            own_end = self._searchsorted_per_user(
                user_of, self.ts + self.target_window_sec
            )
        last_of_second = window_start == idx + 1
        valid = (
            (self.pos_prefix[own_end] - self.pos_prefix[window_start] > 0)
            & (local >= self.min_hist - 1)
            & last_of_second
        )
        if self.mode in ("aa", "daa"):
            valid &= self.ts + self.target_window_sec <= self.observed_until

        cut_local = local[valid]
        cut_offsets = np.searchsorted(np.flatnonzero(valid), self.offsets).astype(
            np.int64
        )
        return cut_local, cut_offsets

    def _searchsorted_per_user(self, user_of, targets):
        """Per-user bisect_right in one searchsorted. Users are shifted apart by the ts span."""
        if self.ts.size == 0:
            return np.zeros(0, dtype=np.int64)
        ts_min = int(self.ts.min())
        span = int(self.ts.max()) - ts_min + int(self.target_window_sec) + 1
        if (len(self.offsets) - 1) * span >= 2**62:
            raise ValueError(
                f"ts span {span}s x {len(self.offsets) - 1} users overflows the int64 search key"
            )
        base = user_of * span
        key = base + (self.ts - ts_min)
        return np.searchsorted(key, base + (targets - ts_min), side="right").astype(
            np.int64
        )

    def __len__(self):
        return len(self.users_ids) * self.sequences_per_user

    def __getitem__(self, idx):
        # idx is (user, replica), each replica gets its own cutoff
        rng = random.Random(idx) if self.deterministic else random
        idx = idx // self.sequences_per_user

        user_id = torch.tensor([int(self.users_ids[idx])], dtype=torch.int64)
        s, e = int(self.offsets[idx]), int(self.offsets[idx + 1])

        has_cutoff = True
        if self.cutoff_policy == "last":
            cutoff = e - 1
        elif len(cutoffs := self.cutoffs_list[idx]):
            cutoff = s + int(rng.choice(cutoffs))
        else:
            # Keep the history row but exclude it from the training loss.
            cutoff = e - 1
            has_cutoff = False
        cutoff_ts = int(self.ts[cutoff])

        end = cutoff + 1
        start = max(s, end - self.max_seq_len)
        hist_len = end - start
        user_ts = self.ts[s:e]

        hist_ts = self.ts[start:end]
        time_since_previous = np.diff(hist_ts, prepend=hist_ts[:1])

        window_end = s + int(
            np.searchsorted(user_ts, cutoff_ts + self.target_window_sec, side="right")
        )
        label_indices = end + np.flatnonzero(self.is_positive[end:window_end] == 1)

        n_slots = self.max_labels if self.mode == "aa" else 1
        targets = np.full((self.max_seq_len, n_slots), self.pad_idx, dtype=np.int64)
        targets_mask = np.zeros((self.max_seq_len, n_slots), dtype=bool)

        if len(label_indices) and self.mode == "aa":
            aa_labels = label_indices
            if len(aa_labels) > self.max_labels:
                aa_labels = aa_labels[
                    rng.sample(range(len(aa_labels)), self.max_labels)
                ]
            targets[hist_len - 1, : len(aa_labels)] = self.track_indices[aa_labels]
            targets_mask[hist_len - 1, : len(aa_labels)] = True

        elif len(label_indices) and self.mode == "daa":
            pool = label_indices
            if self.daa_label_pool == "sampled" and len(pool) > self.max_labels:
                pool = pool[rng.sample(range(len(pool)), self.max_labels)]
            positions = list(range(hist_len))
            if (
                self.n_sample_positions is not None
                and len(positions) > self.n_sample_positions
            ):
                positions = rng.sample(positions, self.n_sample_positions)
            picks = [rng.choice(pool) for _ in positions]
            targets[positions, 0] = self.track_indices[picks]
            targets_mask[positions, 0] = True

        elif has_cutoff and self.mode in ("dla_time", "dla_pos"):
            # local window starts after the position's second, see _valid_cutoffs
            own_start = s + np.searchsorted(user_ts, hist_ts, side="right")
            if self.mode == "dla_time":
                own_end = s + np.searchsorted(
                    user_ts, hist_ts + self.target_window_sec, side="right"
                )
            else:
                own_end = np.minimum(own_start + self.target_window_positions, e)
            first = self.pos_prefix[own_start]
            n_own = self.pos_prefix[own_end] - first
            supervised = np.flatnonzero(n_own > 0)
            if len(supervised):
                ks = [rng.choice(range(int(n_own[i]))) for i in supervised]
                targets[supervised, 0] = self.track_indices[
                    self.pos_idx[first[supervised] + ks]
                ]
                targets_mask[supervised, 0] = True

            if (
                self.n_sample_positions is not None
                and len(supervised) > self.n_sample_positions
            ):
                keep = rng.sample(supervised.tolist(), self.n_sample_positions)
                drop = np.ones(len(supervised), dtype=bool)
                drop[np.searchsorted(supervised, keep)] = False
                targets[supervised[drop], 0] = self.pad_idx
                targets_mask[supervised[drop], 0] = False

        # positives to mask as negatives (history + label window). cap keeps the most
        # recent by last occurrence, so an old item repeated in the window survives
        if self.mode == "dla_pos":
            positives_end = min(end + self.target_window_positions, e)
        else:
            positives_end = window_end
        span_items = self.track_indices[start:positives_end]
        seen_newest_first = span_items[self.is_positive[start:positives_end] == 1][::-1]
        _, newest = np.unique(seen_newest_first, return_index=True)
        positives = seen_newest_first[np.sort(newest)][: self.mask_positives_cap]
        user_positives = np.full(self.mask_positives_cap, self.pad_idx, dtype=np.int64)
        user_positives[: len(positives)] = positives

        track_indices = self._padded(self.track_indices, start, end)
        targets_tensor = torch.from_numpy(targets)
        targets_mask_tensor = torch.from_numpy(targets_mask)
        if n_slots == 1:
            targets_tensor = targets_tensor.squeeze(-1)
            targets_mask_tensor = targets_mask_tensor.squeeze(-1)

        return {
            "user_index": user_id,
            "track_indices": track_indices.unsqueeze(0),
            "targets": targets_tensor.unsqueeze(0),
            **self._optional_features(start, end),
            "targets_mask": targets_mask_tensor.unsqueeze(0),
            "user_positives": torch.from_numpy(user_positives).unsqueeze(0),
            "seq_mask": (track_indices != self.pad_idx).unsqueeze(0),
            "event_type_ids": self._padded(self.event_type_ids, start, end).unsqueeze(
                0
            ),
            "track_group_indices": self._padded(
                self.track_group_indices, start, end
            ).unsqueeze(0),
            "is_organic": self._padded(self.is_organic, start, end, fill=-1).unsqueeze(
                0
            ),
            "timestamps": self._padded(self.ts, start, end, fill=0).unsqueeze(0),
            "time_since_previous": _pad_to(
                time_since_previous, self.max_seq_len
            ).unsqueeze(0),
        }


class PinnerFormerInferenceDataset(PinnerFormerBaseDataset):
    def __getitem__(self, idx):
        user_id = torch.tensor([int(self.users_ids[idx])], dtype=torch.int64)
        s, e = int(self.offsets[idx]), int(self.offsets[idx + 1])
        start = max(s, e - self.max_seq_len)

        hist_ts = self.ts[start:e]
        time_since_previous = np.diff(hist_ts, prepend=hist_ts[:1])

        track_indices = self._padded(self.track_indices, start, e)
        return {
            "user_index": user_id,
            **self._optional_features(start, e),
            "track_indices": track_indices.unsqueeze(0),
            "event_type_ids": self._padded(self.event_type_ids, start, e).unsqueeze(0),
            "track_group_indices": self._padded(
                self.track_group_indices, start, e
            ).unsqueeze(0),
            "is_organic": self._padded(self.is_organic, start, e, fill=-1).unsqueeze(0),
            "seq_mask": (track_indices != self.pad_idx).unsqueeze(0),
            "timestamps": self._padded(self.ts, start, e, fill=0).unsqueeze(0),
            "time_since_previous": _pad_to(
                time_since_previous, self.max_seq_len
            ).unsqueeze(0),
        }


def _concat_collate(batch):
    collated = defaultdict(list)
    for sample in batch:
        for k, v in sample.items():
            collated[k].append(v)
    return {k: torch.cat(vs) for k, vs in collated.items()}


class _NegativeCollator:
    """Picklable on spawn-based DataLoader workers (including macOS)."""

    def __init__(self, num_items, n_negatives, seed):
        self.num_items = num_items
        self.n_negatives = n_negatives
        self.seed = seed
        self.calls = 0

    def __call__(self, batch):
        output = _concat_collate(batch)
        if self.n_negatives is None:
            output["negatives"] = None
        else:
            worker = get_worker_info()
            worker_id = 0 if worker is None else worker.id
            seed = self.seed * 1_000_003 + worker_id * 10_007 + self.calls
            self.calls += 1
            generator = torch.Generator().manual_seed(seed & 0x7FFF_FFFF_FFFF_FFFF)
            output["negatives"] = torch.randint(
                1,
                self.num_items + 1,
                (self.n_negatives,),
                generator=generator,
            )
        return output


class Collators:
    def get_train_collator_fn(self, num_items, n_negatives=None, seed=0, **_kwargs):
        return _NegativeCollator(num_items, n_negatives, seed)

    def get_val_collator_fn(self, num_items, n_negatives=None, seed=0, **_kwargs):
        return _NegativeCollator(num_items, n_negatives, seed)

    def get_inference_collator_fn(self, **_kwargs):
        return _concat_collate

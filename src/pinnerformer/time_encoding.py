import math

import torch
from torch import nn


class TimestampEncoding(nn.Module):
    _ABS_PERIODS_SEC = (
        900,
        1_800,
        2_700,
        3_600,
        7_200,
        14_400,
        28_800,
        57_600,
        86_400,
        604_800,
        2_419_200,
        31_536_000,
    )

    def __init__(self, p_rel: int = 32):
        super().__init__()
        p_abs = len(self._ABS_PERIODS_SEC)
        self.p_abs = p_abs
        self.p_rel = p_rel

        abs_periods = torch.tensor(self._ABS_PERIODS_SEC, dtype=torch.float32)
        self.register_buffer("abs_periods", abs_periods)
        # epoch seconds in float32 are only good to ~128s, so do the modulo in int64
        self.register_buffer(
            "abs_periods_int",
            torch.tensor(self._ABS_PERIODS_SEC, dtype=torch.long),
            persistent=False,
        )

        rel_periods = torch.logspace(
            start=0.0,
            end=math.log10(4 * 7 * 24 * 3600),
            steps=p_rel,
            dtype=torch.float32,
        )
        self.register_buffer("rel_periods", rel_periods)

        self.phi_abs_cos = nn.Parameter(torch.empty(p_abs).uniform_(-math.pi, math.pi))
        self.phi_abs_sin = nn.Parameter(torch.empty(p_abs).uniform_(-math.pi, math.pi))
        self.phi_rel1_cos = nn.Parameter(torch.empty(p_rel).uniform_(-math.pi, math.pi))
        self.phi_rel1_sin = nn.Parameter(torch.empty(p_rel).uniform_(-math.pi, math.pi))
        self.phi_rel2_cos = nn.Parameter(torch.empty(p_rel).uniform_(-math.pi, math.pi))
        self.phi_rel2_sin = nn.Parameter(torch.empty(p_rel).uniform_(-math.pi, math.pi))

    @property
    def output_dim(self) -> int:
        return (2 * self.p_abs + 1) + 2 * (2 * self.p_rel + 1)

    def _encode(
        self,
        t_raw: torch.Tensor,
        periods: torch.Tensor,
        phi_cos: torch.Tensor,
        phi_sin: torch.Tensor,
        periods_int: torch.Tensor | None = None,
    ) -> torch.Tensor:
        t = t_raw.float().clamp(min=0.0)
        if periods_int is not None:
            t_int = t_raw.long().clamp(min=0)
            ratio = (
                2.0 * math.pi * (t_int.unsqueeze(-1) % periods_int).float() / periods
            )
        else:
            ratio = 2.0 * math.pi * t.unsqueeze(-1) / periods
        cos_f = torch.cos(ratio + phi_cos)
        sin_f = torch.sin(ratio + phi_sin)
        interleaved = torch.stack([cos_f, sin_f], dim=-1).flatten(-2)
        t_log = torch.log(t.clamp(min=1.0))
        return torch.cat([interleaved, t_log.unsqueeze(-1)], dim=-1)

    def forward(
        self,
        timestamps: torch.Tensor,
        time_since_first: torch.Tensor,
        time_since_previous: torch.Tensor,
    ) -> torch.Tensor:
        abs_feat = self._encode(
            timestamps,
            self.abs_periods,
            self.phi_abs_cos,
            self.phi_abs_sin,
            self.abs_periods_int,
        )
        rel1_feat = self._encode(
            time_since_first, self.rel_periods, self.phi_rel1_cos, self.phi_rel1_sin
        )
        rel2_feat = self._encode(
            time_since_previous, self.rel_periods, self.phi_rel2_cos, self.phi_rel2_sin
        )
        return torch.cat([abs_feat, rel1_feat, rel2_feat], dim=-1)

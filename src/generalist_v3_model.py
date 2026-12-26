"""Fast IMPALA-style 2D Residual ConvNet + Ego MLP + GRU policy for Kid Chameleon Generalist v3.

Architecture (~1.30M params, zero slow GroupNorms):
- Spatial branch `(B*T, 6, 13, 19)`:
    Conv(6 -> 24, k=3, s=2, p=1) -> SiLU                       [(24, 7, 10)]
    Conv(24 -> 48, k=3, s=2, p=1) -> ImpResBlock(48)           [(48, 4, 5)]
    SiLU -> Conv(48 -> 64, k=3, s=1, p=1) -> ImpResBlock(64)   [(64, 4, 5)]
    SiLU -> Flatten(1280) -> Linear(1280, 256) -> LN -> SiLU
- Ego branch `(B*T, 134)`:
    Linear(134, 128) -> LN -> SiLU -> Linear(128, 128) -> LN -> SiLU
- Memory core:
    GRU(384, 320) with exact segment-fused episode-boundary `done_mask` resets -> LN(320)
- Decoupled heads:
    Actor:    320 -> 128 (SiLU) -> 14 logits
    Critic:   320 -> 128 (LN + SiLU) -> 1 value
    Aux Prog: 320 -> 64 (SiLU) -> 1 BFS-progress prediction (optional via `return_aux=True`)
"""
from __future__ import annotations

import math
from typing import Literal, overload

import torch
import torch.nn as nn

from src.generalist_v3_obs import (
    EGO_V3_DIM,
    GRID_V3_C,
    GRID_V3_FLAT,
    GRID_V3_H,
    GRID_V3_W,
    NUM_GEN_V3_ACTIONS,
)


class _ImpalaResBlock(nn.Module):
    """Lightweight pre-activation IMPALA residual block (SiLU + 3x3 Conv x2, zero GroupNorm)."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        # First SiLU must be out-of-place so the residual skip tensor `x` stays intact for autograd
        self.act1 = nn.SiLU(inplace=False)
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, stride=1, padding=1)
        self.act2 = nn.SiLU(inplace=True)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, stride=1, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.conv1(self.act1(x))
        out = self.conv2(self.act2(out))
        return x + out


class GeneralistV3ConvGRU(nn.Module):
    def __init__(
        self,
        num_actions: int = NUM_GEN_V3_ACTIONS,
        gru_dim: int = 320,
        grid_c: int = GRID_V3_C,
        ego_dim: int = EGO_V3_DIM,
    ) -> None:
        super().__init__()
        self.num_actions = num_actions
        self.gru_dim = gru_dim
        self.grid_c = grid_c
        self.ego_dim = ego_dim
        self.grid_flat = grid_c * GRID_V3_H * GRID_V3_W

        # IMPALA-style 2D ConvNet: (6,13,19) -> (24,7,10) -> (48,4,5) -> Res(48) -> (64,4,5) -> Res(64)
        self.conv = nn.Sequential(
            nn.Conv2d(grid_c, 24, kernel_size=3, stride=2, padding=1),
            nn.SiLU(inplace=True),
            nn.Conv2d(24, 48, kernel_size=3, stride=2, padding=1),
            _ImpalaResBlock(48),
            nn.SiLU(inplace=False),
            nn.Conv2d(48, 64, kernel_size=3, stride=1, padding=1),
            _ImpalaResBlock(64),
            nn.SiLU(inplace=False),
        )
        self.spatial_proj = nn.Sequential(
            nn.Linear(64 * 4 * 5, 256),
            nn.LayerNorm(256),
            nn.SiLU(inplace=True),
        )

        # Enriched ego + prev-action + 10-object vector branch
        self.ego_net = nn.Sequential(
            nn.Linear(ego_dim, 128),
            nn.LayerNorm(128),
            nn.SiLU(inplace=True),
            nn.Linear(128, 128),
            nn.LayerNorm(128),
            nn.SiLU(inplace=True),
        )

        # Recurrent memory core: 256 + 128 = 384 -> 320
        self.gru = nn.GRU(256 + 128, gru_dim, batch_first=True)
        self.post_ln = nn.LayerNorm(gru_dim)

        # Decoupled actor, critic, and auxiliary BFS-progress heads
        self.actor = nn.Sequential(
            nn.Linear(gru_dim, 128),
            nn.SiLU(inplace=True),
            nn.Linear(128, num_actions),
        )
        self.critic = nn.Sequential(
            nn.Linear(gru_dim, 128),
            nn.LayerNorm(128),
            nn.SiLU(inplace=True),
            nn.Linear(128, 1),
        )
        self.aux_prog = nn.Sequential(
            nn.Linear(gru_dim, 64),
            nn.SiLU(inplace=True),
            nn.Linear(64, 1),
        )

        self.init_ortho()

    def init_ortho(self) -> None:
        for name, mod in self.named_modules():
            if isinstance(mod, (nn.Conv2d, nn.Linear)):
                gain = math.sqrt(2.0)
                if name.endswith(".conv2"):
                    gain = 0.5
                elif name == "actor.2":
                    gain = 0.01
                elif name in ("critic.3", "aux_prog.2"):
                    gain = 1.0
                nn.init.orthogonal_(mod.weight, gain=gain)
                if mod.bias is not None:
                    nn.init.zeros_(mod.bias)
            elif isinstance(mod, nn.GRU):
                for pn, p in mod.named_parameters():
                    if "weight" in pn:
                        nn.init.orthogonal_(p)
                    elif "bias" in pn:
                        nn.init.zeros_(p)

    def initial_state(self, batch_size: int, device: torch.device) -> torch.Tensor:
        return torch.zeros(1, batch_size, self.gru_dim, device=device)

    def encode_features(
        self,
        obs: torch.Tensor,
        hx: torch.Tensor | None = None,
        done_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, bool]:
        """Encode `(B, D)` or `(B, T, D)` observations through ConvNet + Ego + boundary-masked GRU."""
        squeeze_t = False
        if obs.ndim == 2:
            obs = obs.unsqueeze(1)
            squeeze_t = True
        bsz, tlen, _ = obs.shape
        bt = bsz * tlen

        grid = obs[:, :, : self.grid_flat].reshape(bt, self.grid_c, GRID_V3_H, GRID_V3_W)
        ego = obs[:, :, self.grid_flat :].reshape(bt, self.ego_dim)

        s_emb = self.spatial_proj(self.conv(grid).reshape(bt, -1))
        e_emb = self.ego_net(ego)
        fused = torch.cat([s_emb, e_emb], dim=-1).reshape(bsz, tlen, -1)

        if hx is None:
            hx = self.initial_state(bsz, obs.device)

        if done_mask is None or tlen == 1:
            gru_out, hx_next = self.gru(fused, hx)
        else:
            # Find timesteps t in 0..tlen-2 where ANY batch item ended an episode
            any_done_t = (done_mask[:, :-1] > 0.5).any(dim=0)
            if not bool(any_done_t.any().item()):
                gru_out, hx_next = self.gru(fused, hx)
            else:
                cut_indices = torch.nonzero(any_done_t, as_tuple=True)[0].tolist()
                outs: list[torch.Tensor] = []
                h = hx
                start = 0
                for cut in cut_indices:
                    seg_end = cut + 1
                    o_seg, h = self.gru(fused[:, start:seg_end, :], h)
                    outs.append(o_seg)
                    keep = (1.0 - done_mask[:, cut]).to(dtype=h.dtype).view(1, bsz, 1)
                    h = h * keep
                    start = seg_end
                if start < tlen:
                    o_seg, h = self.gru(fused[:, start:tlen, :], h)
                    outs.append(o_seg)
                gru_out = torch.cat(outs, dim=1)
                hx_next = h

        feat = self.post_ln(gru_out)
        return feat, hx_next, squeeze_t

    @overload
    def forward(
        self,
        obs: torch.Tensor,
        hx: torch.Tensor | None = None,
        done_mask: torch.Tensor | None = None,
        return_aux: Literal[False] = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]: ...

    @overload
    def forward(
        self,
        obs: torch.Tensor,
        hx: torch.Tensor | None = None,
        done_mask: torch.Tensor | None = None,
        *,
        return_aux: Literal[True],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]: ...

    def forward(
        self,
        obs: torch.Tensor,
        hx: torch.Tensor | None = None,
        done_mask: torch.Tensor | None = None,
        return_aux: bool = False,
    ) -> (
        tuple[torch.Tensor, torch.Tensor, torch.Tensor]
        | tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
    ):
        """Forward pass with exact episode-boundary GRU resets when `done_mask` `(B, T)` is given.

        `done_mask[b, t] == 1.0` means step `t` ended an episode, so `hx` is zeroed BEFORE
        processing step `t + 1` (exact parity with step-by-step rollout execution).
        Pass `return_aux=True` to additionally return `aux_prog` (BFS progress prediction).
        """
        feat, hx_next, squeeze_t = self.encode_features(obs, hx=hx, done_mask=done_mask)
        logits = self.actor(feat)
        values = self.critic(feat).squeeze(-1)
        if return_aux:
            aux = self.aux_prog(feat).squeeze(-1)
            if squeeze_t:
                logits = logits.squeeze(1)
                values = values.squeeze(1)
                aux = aux.squeeze(1)
            return logits, values, hx_next, aux
        if squeeze_t:
            logits = logits.squeeze(1)
            values = values.squeeze(1)
        return logits, values, hx_next

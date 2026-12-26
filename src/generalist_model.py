"""Fast IMPALA-style 2D Spatial ConvNet + Ego MLP + GRU policy for Kid Chameleon Generalist.

Processes:
- Spatial branch: (B, T, 5, 13, 19) full-screen tile + enemy + gravity-flow grid via
  3 lean strided Conv2d layers (zero slow GroupNorms, 9x fewer MACs than full-res ResBlocks,
  full 9x9-tile spatial receptive field with 2D translation equivariance) -> 256-dim embedding
- Ego branch: (B, T, 94) kinematics + helmet one-hot + 8 nearest objects -> 128-dim MLP
- Memory core: GRU(384, 256)
- Decoupled Actor (256 -> 128 -> 16) and Critic (256 -> 128 -> 1) heads

Total parameters: ~890k (~1.78 MB FP16) - ultra-fast for M5 PPO, browser JS, and Blood SIMD.
"""
from __future__ import annotations

import math
import torch
import torch.nn as nn

from src.generalist_obs import EGO_DIM, GRID_C, GRID_FLAT, GRID_H, GRID_W, NUM_GEN_ACTIONS


class GeneralistConvGRU(nn.Module):
    def __init__(
        self,
        num_actions: int = NUM_GEN_ACTIONS,
        gru_dim: int = 256,
        grid_c: int = GRID_C,
        ego_dim: int = EGO_DIM,
    ) -> None:
        super().__init__()
        self.num_actions = num_actions
        self.gru_dim = gru_dim
        self.grid_c = grid_c
        self.ego_dim = ego_dim

        # Fast 3-layer spatial Conv2d: (5,13,19) -> (24,7,10) -> (48,4,5) -> (48,4,5) = 960
        self.conv = nn.Sequential(
            nn.Conv2d(grid_c, 24, kernel_size=3, stride=2, padding=1),
            nn.SiLU(inplace=True),
            nn.Conv2d(24, 48, kernel_size=3, stride=2, padding=1),
            nn.SiLU(inplace=True),
            nn.Conv2d(48, 48, kernel_size=3, stride=1, padding=1),
            nn.SiLU(inplace=True),
        )
        self.spatial_proj = nn.Sequential(
            nn.Linear(48 * 4 * 5, 256),
            nn.LayerNorm(256),
            nn.SiLU(inplace=True),
        )

        # Ego + object vector branch
        self.ego_net = nn.Sequential(
            nn.Linear(ego_dim, 128),
            nn.LayerNorm(128),
            nn.SiLU(inplace=True),
            nn.Linear(128, 128),
            nn.LayerNorm(128),
            nn.SiLU(inplace=True),
        )

        # Recurrent memory core
        self.gru = nn.GRU(256 + 128, gru_dim, batch_first=True)
        self.post_ln = nn.LayerNorm(gru_dim)

        # Decoupled actor & critic heads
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

        self.init_ortho()

    def init_ortho(self) -> None:
        for name, mod in self.named_modules():
            if isinstance(mod, (nn.Conv2d, nn.Linear)):
                gain = math.sqrt(2.0)
                if name == "actor.2":
                    gain = 0.01
                elif name == "critic.3":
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

    def forward(
        self,
        obs: torch.Tensor,
        hx: torch.Tensor | None = None,
        done_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Forward pass with exact episode-boundary GRU resets when `done_mask` (B, T) is given.

        `done_mask[b, t] == 1.0` means step `t` ended an episode, so `hx` is zeroed BEFORE
        processing step `t + 1` (exact match with step-by-step rollout execution!).
        """
        squeeze_t = False
        if obs.ndim == 2:
            obs = obs.unsqueeze(1)
            squeeze_t = True
        bsz, tlen, _ = obs.shape
        bt = bsz * tlen

        grid = obs[:, :, :GRID_FLAT].reshape(bt, self.grid_c, GRID_H, GRID_W)
        ego = obs[:, :, GRID_FLAT:].reshape(bt, self.ego_dim)

        s_emb = self.spatial_proj(self.conv(grid).reshape(bt, -1))
        e_emb = self.ego_net(ego)

        fused = torch.cat([s_emb, e_emb], dim=-1).reshape(bsz, tlen, -1)
        if hx is None:
            hx = self.initial_state(bsz, obs.device)

        if done_mask is None or tlen == 1 or not bool((done_mask[:, :-1] > 0.5).any().item()):
            gru_out, hx_next = self.gru(fused, hx)
        else:
            # Exact boundary-masked GRU scan (only runs when a chunk actually crosses an episode end)
            outs = []
            h = hx
            for t in range(tlen):
                o_t, h = self.gru(fused[:, t : t + 1, :], h)
                outs.append(o_t)
                if t + 1 < tlen:
                    keep = (1.0 - done_mask[:, t]).view(1, bsz, 1)
                    h = h * keep
            gru_out = torch.cat(outs, dim=1)
            hx_next = h

        feat = self.post_ln(gru_out)

        logits = self.actor(feat)
        values = self.critic(feat).squeeze(-1)
        if squeeze_t:
            logits = logits.squeeze(1)
            values = values.squeeze(1)
        return logits, values, hx_next

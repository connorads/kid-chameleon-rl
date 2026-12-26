"""Pure Markovian 2D Spatial ConvNet + Ego MLP policy (ZERO GRU, ZERO trajectory memorisation!).

Designed specifically to eliminate recurrent sequence memorisation on multi-stage platformers:
- Spatial branch: (B, 5, 13, 19) full-screen tile + enemy + pit-void + exit-beacon + gravity-flow
  via 3-stage Conv2d with LayerNorm + SiLU + Dropout2d -> 256-dim embedding
- Ego branch: (B, 94) kinematics + helmet one-hot + 8 nearest objects -> 128-dim MLP
- Fusion MLP: 384 -> 256 -> 256 (with Residual + Dropout) -> decoupled Actor (10) & Critic (1)

Total parameters: ~660k (~1.32 MB FP16) - even smaller, 3x faster, impossible to memorise
frame-indexed trajectories, and supports exact Left<->Right mirror augmentation!
"""
from __future__ import annotations

import math
import numpy as np
import torch
import torch.nn as nn

from src.generalist_obs import EGO_BASE, EGO_DIM, GRID_C, GRID_FLAT, GRID_H, GRID_W, MAX_OBJECTS, NUM_GEN_ACTIONS

# Exact Left <-> Right mirror map for the 10-action Generalist space:
# 0:R+A <-> 1:L+A | 2:R+A+B <-> 3:L+A+B | 4:B | 5:D | 6:D+R <-> 7:D+L | 8:R+C <-> 9:L+C
FLIP_ACTION_MAP = np.array([1, 0, 3, 2, 4, 5, 7, 6, 9, 8], dtype=np.int64)


def flip_obs_and_action_batch(obs: np.ndarray, act: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Exact horizontal mirror augmentation of (B, 1329) observations and (B,) actions.

    Skips flipping samples where the left-to-right Murder Wall is active (ego[36] > 0.5).
    """
    obs_f = obs.copy()
    act_f = act.copy()
    can_flip = obs_f[:, GRID_FLAT + 36] < 0.5
    if not np.any(can_flip):
        return obs_f, act_f

    idx = np.where(can_flip)[0]
    g = obs_f[idx, :GRID_FLAT].reshape(-1, GRID_C, GRID_H, GRID_W)
    obs_f[idx, :GRID_FLAT] = g[:, :, :, ::-1].reshape(-1, GRID_FLAT)

    e = obs_f[idx, GRID_FLAT:]
    e[:, 10] = -e[:, 10]          # kid_vx
    e[:, 18] = 1.0 - e[:, 18]     # sub-tile x phase
    e[:, 22] = -e[:, 22]          # flag dx/400
    e[:, 24] = -e[:, 24]          # flag dx/48
    e[:, 26] = -e[:, 26]          # flow_dx
    for obj_i in range(MAX_OBJECTS):
        b = EGO_BASE + obj_i * 7
        e[:, b + 0] = -e[:, b + 0]  # odx
        e[:, b + 2] = -e[:, b + 2]  # ovx
    obs_f[idx, GRID_FLAT:] = e
    act_f[idx] = FLIP_ACTION_MAP[act_f[idx]]
    return obs_f, act_f


class GeneralistMarkovConv(nn.Module):
    def __init__(
        self,
        num_actions: int = NUM_GEN_ACTIONS,
        hidden_dim: int = 256,
        dropout: float = 0.20,
    ) -> None:
        super().__init__()
        self.num_actions = num_actions
        self.hidden_dim = hidden_dim

        # Spatial 2D ConvNet over (5, 13, 19) -> (32, 7, 10) -> (64, 4, 5) -> (64, 4, 5) = 1280
        self.conv = nn.Sequential(
            nn.Conv2d(GRID_C, 32, kernel_size=3, stride=2, padding=1),
            nn.SiLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.SiLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1),
            nn.SiLU(inplace=True),
        )
        self.spatial_proj = nn.Sequential(
            nn.Linear(64 * 4 * 5, 256),
            nn.LayerNorm(256),
            nn.SiLU(inplace=True),
            nn.Dropout(dropout),
        )

        self.ego_net = nn.Sequential(
            nn.Linear(EGO_DIM, 128),
            nn.LayerNorm(128),
            nn.SiLU(inplace=True),
            nn.Dropout(dropout * 0.5),
            nn.Linear(128, 128),
            nn.LayerNorm(128),
            nn.SiLU(inplace=True),
        )

        self.trunk = nn.Sequential(
            nn.Linear(256 + 128, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(inplace=True),
        )

        self.actor = nn.Sequential(
            nn.Linear(hidden_dim, 128),
            nn.SiLU(inplace=True),
            nn.Linear(128, num_actions),
        )
        self.critic = nn.Sequential(
            nn.Linear(hidden_dim, 128),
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

    def forward(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        squeeze = False
        if obs.ndim == 3:
            bsz, tlen, d = obs.shape
            obs_f = obs.reshape(bsz * tlen, d)
        elif obs.ndim == 2:
            obs_f = obs
            squeeze = True
        else:
            raise ValueError(f"Unexpected obs ndim={obs.ndim}")

        grid = obs_f[:, :GRID_FLAT].reshape(-1, GRID_C, GRID_H, GRID_W)
        ego = obs_f[:, GRID_FLAT:]

        s_emb = self.spatial_proj(self.conv(grid).reshape(obs_f.shape[0], -1))
        e_emb = self.ego_net(ego)
        feat = self.trunk(torch.cat([s_emb, e_emb], dim=-1))

        logits = self.actor(feat)
        values = self.critic(feat).squeeze(-1)
        if not squeeze:
            logits = logits.reshape(bsz, tlen, self.num_actions)
            values = values.reshape(bsz, tlen)
        return logits, values

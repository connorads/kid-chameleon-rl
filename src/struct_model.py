"""Decoupled Structured-State ResMLP-GRU Actor-Critic for Kid Chameleon (~840k params).

Mirrors the proven ChinUp-PPO-KL architecture with strictly decoupled actor and critic trunks:
- Actor trunk: LayerNorm -> Linear(256) -> 2x SiLU ResBlocks -> 128-unit GRU -> Actor head
- Critic trunk: LayerNorm -> Linear(256) -> 1x SiLU ResBlock -> 128-unit GRU -> Critic head
- Zero gradient path from value loss into actor weights, so critic warmup preserves BC policy
  at KL == 0.0000 and boss/death value spikes never corrupt actor representations.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.struct_obs import NUM_PPO_ACTIONS, STRUCT_OBS_DIM


class ResBlock1D(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, dim)
        self.fc2 = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.fc1(self.norm(x)))
        return x + self.fc2(F.silu(h))


def _run_gru_chunked(
    gru: nn.GRU,
    h: torch.Tensor,
    hx: torch.Tensor,
    dones: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    B, T, _ = h.shape
    if dones is None or T == 1 or float(dones[:, :-1].sum().item()) == 0.0:
        g, next_hx = gru(h, hx)
        if dones is not None and float(dones[:, -1].sum().item()) > 0.0:
            next_hx = next_hx * (1.0 - dones[:, -1]).view(1, B, 1)
        return g, next_hx

    any_done = torch.nonzero(dones[:, :-1].any(dim=0), as_tuple=False).flatten().tolist()
    chunks = []
    start = 0
    h_cur = hx
    for d_t in any_done:
        end = d_t + 1
        g_c, h_cur = gru(h[:, start:end, :], h_cur)
        chunks.append(g_c)
        h_cur = h_cur * (1.0 - dones[:, d_t]).view(1, B, 1)
        start = end
    if start < T:
        g_c, h_cur = gru(h[:, start:T, :], h_cur)
        chunks.append(g_c)
    if float(dones[:, -1].sum().item()) > 0.0:
        h_cur = h_cur * (1.0 - dones[:, -1]).view(1, B, 1)
    return torch.cat(chunks, dim=1), h_cur


class StructKidPolicy(nn.Module):
    def __init__(
        self,
        obs_dim: int = STRUCT_OBS_DIM,
        num_actions: int = NUM_PPO_ACTIONS,
        hidden_dim: int = 256,
        gru_dim: int = 128,
    ) -> None:
        super().__init__()
        self.obs_dim = obs_dim
        self.num_actions = num_actions
        self.hidden_dim = hidden_dim
        self.gru_dim = gru_dim

        # Independent Actor trunk
        self.in_norm = nn.LayerNorm(obs_dim)
        self.in_fc = nn.Linear(obs_dim, hidden_dim)
        self.res1 = ResBlock1D(hidden_dim)
        self.res2 = ResBlock1D(hidden_dim)
        self.gru = nn.GRU(hidden_dim, gru_dim, batch_first=True)
        self.actor = nn.Sequential(
            nn.LayerNorm(gru_dim),
            nn.Linear(gru_dim, num_actions),
        )

        # Completely independent Critic trunk (zero shared weights with Actor!)
        self.c_in_norm = nn.LayerNorm(obs_dim)
        self.c_in_fc = nn.Linear(obs_dim, hidden_dim)
        self.c_res1 = ResBlock1D(hidden_dim)
        self.c_gru = nn.GRU(hidden_dim, gru_dim, batch_first=True)
        self.critic = nn.Sequential(
            nn.LayerNorm(gru_dim),
            nn.Linear(gru_dim, 128),
            nn.SiLU(),
            nn.Linear(128, 1),
        )

    def initial_state(self, batch_size: int, device: torch.device) -> torch.Tensor:
        # Dim 0: slot 0 = actor GRU state, slot 1 = critic GRU state
        return torch.zeros(2, batch_size, self.gru_dim, device=device)

    def forward_actor(
        self,
        obs: torch.Tensor,
        hx_actor: torch.Tensor | None = None,
        dones: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B = obs.shape[0]
        if hx_actor is None:
            hx_actor = torch.zeros(1, B, self.gru_dim, device=obs.device)
        h = F.silu(self.in_fc(self.in_norm(obs)))
        h = self.res2(self.res1(h))
        g, next_hx_a = _run_gru_chunked(self.gru, h, hx_actor, dones)
        return self.actor(g), next_hx_a

    def forward_critic(
        self,
        obs: torch.Tensor,
        hx_critic: torch.Tensor | None = None,
        dones: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B = obs.shape[0]
        if hx_critic is None:
            hx_critic = torch.zeros(1, B, self.gru_dim, device=obs.device)
        ch = F.silu(self.c_in_fc(self.c_in_norm(obs)))
        ch = self.c_res1(ch)
        cg, next_hx_c = _run_gru_chunked(self.c_gru, ch, hx_critic, dones)
        return self.critic(cg).squeeze(-1), next_hx_c

    def forward(
        self,
        obs: torch.Tensor,
        hx: torch.Tensor | None = None,
        dones: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """obs: (B, T, obs_dim), hx: (2, B, gru_dim) or None, dones: (B, T) float."""
        B = obs.shape[0]
        if hx is None:
            hx = self.initial_state(B, obs.device)
        logits, next_hx_a = self.forward_actor(obs, hx[0:1], dones)
        values, next_hx_c = self.forward_critic(obs, hx[1:2], dones)
        return logits, values, torch.cat([next_hx_a, next_hx_c], dim=0)

    def actor_parameters(self):
        for m in (self.in_norm, self.in_fc, self.res1, self.res2, self.gru, self.actor):
            yield from m.parameters()

    def critic_parameters(self):
        for m in (self.c_in_norm, self.c_in_fc, self.c_res1, self.c_gru, self.critic):
            yield from m.parameters()

    def param_count(self) -> int:
        return sum(p.numel() for p in self.parameters())

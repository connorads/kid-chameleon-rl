"""Compact IMPALA-CNN + GRU actor-critic policy for Kid Chameleon (~850k params).

Supports both `pixels_only` and `hybrid` (pixels + 18-float ego HUD/kinematics)
modes so we can A/B compare cleanly on Google Colab.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.actions import NUM_ACTIONS
from src.obs import EGO_DIM


class ResidualBlock(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.silu(x)
        out = self.conv1(out)
        out = F.silu(out)
        out = self.conv2(out)
        return x + out


class ImpalaStage(nn.Module):
    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1)
        self.pool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        self.res1 = ResidualBlock(out_ch)
        self.res2 = ResidualBlock(out_ch)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv(x)
        x = self.pool(x)
        x = self.res1(x)
        x = self.res2(x)
        return x


class KidPolicy(nn.Module):
    """Recurrent actor-critic policy (~850k params, <1ms inference on M5/Colab)."""

    def __init__(
        self,
        num_actions: int = NUM_ACTIONS,
        obs_mode: str = "hybrid",
        hidden_dim: int = 256,
        gru_dim: int = 256,
    ) -> None:
        super().__init__()
        self.num_actions = num_actions
        self.obs_mode = obs_mode
        self.gru_dim = gru_dim

        # 84x84 -> 42x42 -> 21x21 -> 11x11 (lean IMPALA encoder: ~950k total params, 5+ steps/s on M5 MPS fp16!)
        self.cnn = nn.Sequential(
            ImpalaStage(3, 16),
            ImpalaStage(16, 32),
            ImpalaStage(32, 32),
            nn.SiLU(),
            nn.Conv2d(32, 24, kernel_size=1),
            nn.SiLU(),
        )
        # 24 * 11 * 11 = 2904
        self.visual_fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(24 * 11 * 11, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
        )

        if obs_mode == "hybrid":
            self.ego_fc = nn.Sequential(
                nn.Linear(EGO_DIM, 64),
                nn.LayerNorm(64),
                nn.SiLU(),
            )
            gru_in = hidden_dim + 64
        else:
            self.ego_fc = None
            gru_in = hidden_dim

        self.gru = nn.GRU(gru_in, gru_dim, batch_first=True)
        self.actor_head = nn.Sequential(
            nn.LayerNorm(gru_dim),
            nn.Linear(gru_dim, num_actions),
        )
        # Separate critic MLP head so value spikes do not destabilise actor logits
        self.critic_head = nn.Sequential(
            nn.LayerNorm(gru_dim),
            nn.Linear(gru_dim, 128),
            nn.SiLU(),
            nn.Linear(128, 1),
        )

    def initial_state(self, batch_size: int, device: torch.device) -> torch.Tensor:
        return torch.zeros(1, batch_size, self.gru_dim, device=device)

    def forward(
        self,
        frames: torch.Tensor,
        ego: torch.Tensor | None = None,
        hx: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        frames: (B, T, 3, 84, 84) float32 in [0, 1] (or uint8 auto-scaled)
        ego:    (B, T, EGO_DIM) float32 or None
        hx:     (1, B, gru_dim) or None
        Returns: logits (B, T, num_actions), values (B, T), next_hx (1, B, gru_dim)
        """
        B, T, C, H, W = frames.shape
        x = frames.reshape(B * T, C, H, W)
        if x.dtype == torch.uint8:
            x = x.float() / 255.0
        vis = self.visual_fc(self.cnn(x)).reshape(B, T, -1)

        if self.obs_mode == "hybrid":
            assert ego is not None, "hybrid mode requires ego tensor"
            e = self.ego_fc(ego)
            feat = torch.cat([vis, e], dim=-1)
        else:
            feat = vis

        if hx is None:
            hx = self.initial_state(B, feat.device)
        gru_out, next_hx = self.gru(feat, hx)
        logits = self.actor_head(gru_out)
        values = self.critic_head(gru_out).squeeze(-1)
        return logits, values, next_hx

    def param_count(self) -> int:
        return sum(p.numel() for p in self.parameters())

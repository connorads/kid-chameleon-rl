"""Hard-decoupled Actor-Critic backbone for Kid Chameleon Generalist v4.

Architecture (`GeneralistV4Decoupled`):
- Compatible with v3 1616-dim observations (`6x13x19` spatial + `134` ego) and 14-action space.
- Completely independent Actor and Critic `_SpatialEgoGRUTrunk` encoders (zero shared weights or
  gradient interference between policy and value updates):
  1. IMPALA-style 2D Residual ConvNet (`6 -> 32 -> 64 -> 64`, 2 strided downsamples + residual
     blocks) with 2D LayerNorm (`GroupNorm(1, C)`) -> `256` spatial embedding.
  2. Permutation-invariant DeepSets dynamic-object encoder over `ego[..., 54:134]` (`10 x 8`):
     shared MLP `8 -> 64 -> 64` masked by `is_active` (`[..., 7:8]`), concatenated masked mean +
     masked max pooling -> `128` object embedding.
  3. SimBa-style Residual LayerNorm MLP over base ego `ego[..., :54]` (`54 -> 128`) -> `128`.
  4. Fusion `[spatial(256), ego(128), objects(128)] = 512 -> 384 -> GRU(384, 320) -> LN(320)`
     with exact segment-fused episode-boundary `done_mask` resets.
- Heads:
  - Actor trunk -> `actor_head (320 -> 128 -> 14)` + `aux_v_head (320 -> 128 -> 51)` (used strictly
    during PPG auxiliary phases with `beta_clone=1.0`, never during PPO policy updates).
  - Critic trunk -> 51-bin `HL-Gauss` symlog categorical value head (`320 -> 128 -> 51`,
    `v_min=-3.0, v_max=4.0, sigma=0.75 * bin_width`).
- Hidden state `hx` has shape `(2, B, gru_dim)` (`hx[0]` = actor GRU, `hx[1]` = critic GRU).
"""
from __future__ import annotations

import math
from typing import Iterator

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.generalist_v3_obs import (
    EGO_V3_DIM,
    EGO_V3_OBJ_OFFSET,
    GRID_V3_C,
    GRID_V3_H,
    GRID_V3_W,
    MAX_V3_OBJECTS,
    NUM_GEN_V3_ACTIONS,
    OBJ_V3_FEAT_DIM,
)


def symlog(x: torch.Tensor) -> torch.Tensor:
    """Symmetric logarithm transform: sign(x) * ln(1 + |x|)."""
    return torch.sign(x) * torch.log1p(torch.abs(x))


def symexp(x: torch.Tensor) -> torch.Tensor:
    """Inverse of symlog: sign(x) * (exp(|x|) - 1)."""
    return torch.sign(x) * torch.expm1(torch.abs(x))


class _ImpalaLNResBlock(nn.Module):
    """Pre-activation IMPALA 2D residual block with fast 2D LayerNorm (`GroupNorm(1, C)`)."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.norm1 = nn.GroupNorm(1, channels)
        self.act1 = nn.SiLU(inplace=False)
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, stride=1, padding=1)
        self.norm2 = nn.GroupNorm(1, channels)
        self.act2 = nn.SiLU(inplace=True)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, stride=1, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.conv1(self.act1(self.norm1(x)))
        out = self.conv2(self.act2(self.norm2(out)))
        return x + out


class _SimBaResBlock(nn.Module):
    """SimBa-style pre-LayerNorm inverted-bottleneck residual MLP block."""

    def __init__(self, dim: int, hidden_mult: int = 2) -> None:
        super().__init__()
        hidden = dim * hidden_mult
        self.norm = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, hidden)
        self.act = nn.SiLU(inplace=True)
        self.fc2 = nn.Linear(hidden, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.fc2(self.act(self.fc1(self.norm(x))))


class _DeepSetsObjectEncoder(nn.Module):
    """Permutation-invariant DeepSets encoder over up to 10 dynamic objects `(..., 10, 8)`."""

    def __init__(self, in_dim: int = OBJ_V3_FEAT_DIM, hidden_dim: int = 64) -> None:
        super().__init__()
        self.phi = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(inplace=True),
        )
        self.out_dim = hidden_dim * 2  # masked mean + masked max

    def forward(self, objs: torch.Tensor) -> torch.Tensor:
        # objs: (BT, 10, 8), slot 7 is `is_active` in {0.0, 1.0}
        active_bool = objs[..., 7:8] > 0.5
        h = self.phi(objs)
        mask = active_bool.to(dtype=h.dtype)

        denom = mask.sum(dim=1).clamp_min(1.0)
        mean_pool = (h * mask).sum(dim=1) / denom

        # Use -1e4 sentinel (safe across float32/bfloat16) and zero out empty sets cleanly
        h_masked = h.masked_fill(~active_bool, -1e4)
        has_any = active_bool.any(dim=1).to(dtype=h.dtype)
        max_pool = h_masked.max(dim=1).values * has_any

        return torch.cat([mean_pool, max_pool], dim=-1)


class _SpatialEgoGRUTrunk(nn.Module):
    """Independent spatial + SimBa ego + DeepSets objects + boundary-masked GRU trunk."""

    def __init__(
        self,
        gru_dim: int = 320,
        grid_c: int = GRID_V3_C,
        ego_dim: int = EGO_V3_DIM,
    ) -> None:
        super().__init__()
        self.gru_dim = gru_dim
        self.grid_c = grid_c
        self.ego_dim = ego_dim
        self.grid_flat = grid_c * GRID_V3_H * GRID_V3_W
        self.base_ego_dim = EGO_V3_OBJ_OFFSET  # 54

        # IMPALA-style 2D ConvNet with 2D LayerNorm (`GroupNorm(1, C)`):
        # (6, 13, 19) -> (32, 7, 10) -> (64, 4, 5) -> (64, 4, 5) -> flatten(1280) -> 256
        self.conv = nn.Sequential(
            nn.Conv2d(grid_c, 32, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(1, 32),
            nn.SiLU(inplace=False),
            _ImpalaLNResBlock(32),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(1, 64),
            nn.SiLU(inplace=False),
            _ImpalaLNResBlock(64),
            nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1),
            nn.GroupNorm(1, 64),
            nn.SiLU(inplace=False),
            _ImpalaLNResBlock(64),
            nn.GroupNorm(1, 64),
            nn.SiLU(inplace=False),
        )
        self.spatial_proj = nn.Sequential(
            nn.Linear(64 * 4 * 5, 256),
            nn.LayerNorm(256),
            nn.SiLU(inplace=True),
        )

        # SimBa-style residual LayerNorm ego MLP: 54 -> 128
        self.ego_in = nn.Linear(self.base_ego_dim, 128)
        self.ego_res = _SimBaResBlock(128, hidden_mult=2)
        self.ego_out = nn.Sequential(
            nn.LayerNorm(128),
            nn.SiLU(inplace=True),
        )

        # Permutation-invariant DeepSets dynamic object encoder: (10, 8) -> 128
        self.obj_net = _DeepSetsObjectEncoder(in_dim=OBJ_V3_FEAT_DIM, hidden_dim=64)

        # Fusion: [spatial(256), ego(128), objects(128)] = 512 -> 384 -> GRU(384, gru_dim) -> LN
        self.fuse = nn.Sequential(
            nn.Linear(256 + 128 + 128, 384),
            nn.LayerNorm(384),
            nn.SiLU(inplace=True),
        )
        self.gru = nn.GRU(384, gru_dim, batch_first=True)
        self.post_ln = nn.LayerNorm(gru_dim)

    def initial_state(self, batch_size: int, device: torch.device) -> torch.Tensor:
        return torch.zeros(1, batch_size, self.gru_dim, device=device)

    def forward(
        self,
        obs: torch.Tensor,
        hx: torch.Tensor | None = None,
        done_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, bool]:
        """Encode `(B, D)` or `(B, T, D)` obs with exact `done_mask` boundary resets."""
        squeeze_t = False
        if obs.ndim == 2:
            obs = obs.unsqueeze(1)
            squeeze_t = True
        bsz, tlen, _ = obs.shape
        bt = bsz * tlen

        grid = obs[:, :, : self.grid_flat].reshape(bt, self.grid_c, GRID_V3_H, GRID_V3_W)
        ego_all = obs[:, :, self.grid_flat :].reshape(bt, self.ego_dim)
        ego_base = ego_all[:, : self.base_ego_dim]
        ego_objs = ego_all[:, self.base_ego_dim :].reshape(bt, MAX_V3_OBJECTS, OBJ_V3_FEAT_DIM)

        s_emb = self.spatial_proj(self.conv(grid).reshape(bt, -1))
        e_emb = self.ego_out(self.ego_res(self.ego_in(ego_base)))
        o_emb = self.obj_net(ego_objs)

        fused = self.fuse(torch.cat([s_emb, e_emb, o_emb], dim=-1)).reshape(bsz, tlen, -1)

        if hx is None:
            hx = self.initial_state(bsz, obs.device)
        hx = hx.to(dtype=fused.dtype).contiguous()

        if done_mask is None or tlen == 1:
            gru_out, hx_next = self.gru(fused, hx)
        else:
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
                    h = (h * keep).contiguous()
                    start = seg_end
                if start < tlen:
                    o_seg, h = self.gru(fused[:, start:tlen, :], h)
                    outs.append(o_seg)
                gru_out = torch.cat(outs, dim=1)
                hx_next = h

        feat = self.post_ln(gru_out)
        return feat, hx_next, squeeze_t


class GeneralistV4Decoupled(nn.Module):
    """Hard-decoupled Actor-Critic with IMPALA+LN, DeepSets, SimBa Ego, GRU, and HL-Gauss Critic."""

    def __init__(
        self,
        num_actions: int = NUM_GEN_V3_ACTIONS,
        gru_dim: int = 320,
        grid_c: int = GRID_V3_C,
        ego_dim: int = EGO_V3_DIM,
        num_bins: int = 51,
        v_min: float = -3.0,
        v_max: float = 4.0,
        hl_sigma_ratio: float = 0.75,
    ) -> None:
        super().__init__()
        self.num_actions = num_actions
        self.gru_dim = gru_dim
        self.grid_c = grid_c
        self.ego_dim = ego_dim
        self.num_bins = num_bins
        self.v_min = float(v_min)
        self.v_max = float(v_max)
        self.hl_sigma_ratio = float(hl_sigma_ratio)

        # HL-Gauss histogram bins over symlog return range [v_min, v_max]
        edges = torch.linspace(self.v_min, self.v_max, num_bins + 1, dtype=torch.float32)
        centers = 0.5 * (edges[:-1] + edges[1:])
        self.bin_width = (self.v_max - self.v_min) / float(num_bins)
        self.hl_sigma = self.hl_sigma_ratio * self.bin_width
        self.register_buffer("hl_edges", edges, persistent=False)
        self.register_buffer("hl_centers", centers, persistent=False)

        # Hard-decoupled Actor trunk + heads
        self.actor_trunk = _SpatialEgoGRUTrunk(gru_dim=gru_dim, grid_c=grid_c, ego_dim=ego_dim)
        self.actor_head = nn.Sequential(
            nn.Linear(gru_dim, 128),
            nn.SiLU(inplace=True),
            nn.Linear(128, num_actions),
        )
        # Auxiliary value head used strictly in PPG auxiliary phase (never during PPO policy updates)
        self.aux_v_head = nn.Sequential(
            nn.Linear(gru_dim, 128),
            nn.LayerNorm(128),
            nn.SiLU(inplace=True),
            nn.Linear(128, num_bins),
        )

        # Completely independent Critic trunk + 51-bin HL-Gauss head
        self.critic_trunk = _SpatialEgoGRUTrunk(gru_dim=gru_dim, grid_c=grid_c, ego_dim=ego_dim)
        self.critic_head = nn.Sequential(
            nn.Linear(gru_dim, 128),
            nn.LayerNorm(128),
            nn.SiLU(inplace=True),
            nn.Linear(128, num_bins),
        )

        self.init_ortho()

    def init_ortho(self) -> None:
        for name, mod in self.named_modules():
            if isinstance(mod, (nn.Conv2d, nn.Linear)):
                gain = math.sqrt(2.0)
                if name.endswith(".conv2") or name.endswith(".fc2"):
                    gain = 0.5
                elif name == "actor_head.2":
                    gain = 0.01
                elif name in ("critic_head.3", "aux_v_head.3"):
                    gain = 0.1
                nn.init.orthogonal_(mod.weight, gain=gain)
                if mod.bias is not None:
                    nn.init.zeros_(mod.bias)
            elif isinstance(mod, nn.GRU):
                for pn, p in mod.named_parameters():
                    if "weight" in pn:
                        nn.init.orthogonal_(p)
                    elif "bias" in pn:
                        nn.init.zeros_(p)

    def actor_parameters(self, include_aux: bool = True) -> Iterator[nn.Parameter]:
        """Yield parameters belonging exclusively to the Actor trunk & heads."""
        yield from self.actor_trunk.parameters()
        yield from self.actor_head.parameters()
        if include_aux:
            yield from self.aux_v_head.parameters()

    def critic_parameters(self) -> Iterator[nn.Parameter]:
        """Yield parameters belonging exclusively to the Critic trunk & HL-Gauss head."""
        yield from self.critic_trunk.parameters()
        yield from self.critic_head.parameters()

    def initial_state(self, batch_size: int, device: torch.device) -> torch.Tensor:
        """Combined hidden state `(2, B, gru_dim)`: `hx[0]` = actor GRU, `hx[1]` = critic GRU."""
        return torch.zeros(2, batch_size, self.gru_dim, device=device)

    def initial_actor_state(self, batch_size: int, device: torch.device) -> torch.Tensor:
        """Actor-only hidden state `(1, B, gru_dim)` for fast rollouts & evaluation."""
        return torch.zeros(1, batch_size, self.gru_dim, device=device)

    def initial_critic_state(self, batch_size: int, device: torch.device) -> torch.Tensor:
        """Critic-only hidden state `(1, B, gru_dim)`."""
        return torch.zeros(1, batch_size, self.gru_dim, device=device)

    def logits_to_value(self, v_logits: torch.Tensor) -> torch.Tensor:
        """Convert 51-bin HL-Gauss logits `(..., 51)` into scalar return estimates via symexp."""
        probs = F.softmax(v_logits.float(), dim=-1)
        symlog_val = (probs * self.hl_centers.to(device=v_logits.device, dtype=torch.float32)).sum(dim=-1)
        return symexp(symlog_val)

    def hl_gauss_targets(self, target_returns: torch.Tensor) -> torch.Tensor:
        """Compute Gaussian-smoothed 51-bin target distributions over symlog returns."""
        z = symlog(target_returns.float()).clamp(self.v_min, self.v_max)
        edges = self.hl_edges.to(device=target_returns.device, dtype=torch.float32)
        denom = math.sqrt(2.0) * self.hl_sigma
        cdf = 0.5 * (1.0 + torch.erf((edges - z.unsqueeze(-1)) / denom))
        probs = (cdf[..., 1:] - cdf[..., :-1]).clamp_min(0.0)
        return probs / probs.sum(dim=-1, keepdim=True).clamp_min(1e-8)

    def hl_gauss_loss(
        self,
        logits: torch.Tensor,
        target_returns: torch.Tensor,
        reduction: str = "mean",
    ) -> torch.Tensor:
        """HL-Gauss categorical cross-entropy loss against scalar target returns."""
        target_probs = self.hl_gauss_targets(target_returns)
        log_probs = F.log_softmax(logits.float(), dim=-1)
        loss = -(target_probs * log_probs).sum(dim=-1)
        if reduction == "none":
            return loss
        if reduction == "sum":
            return loss.sum()
        return loss.mean()

    def act_step(
        self,
        obs: torch.Tensor,
        hx_actor: torch.Tensor | None = None,
        done_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Ultra-fast actor-only forward pass (zero Critic compute) for rollouts & evaluation.

        Accepts `hx_actor` of shape `(1, B, gru_dim)` (or `(2, B, gru_dim)` using `hx_actor[0:1]`).
        Returns `(logits, hx_actor_next)` where `hx_actor_next` has shape `(1, B, gru_dim)`.
        """
        if hx_actor is not None and hx_actor.shape[0] == 2:
            hx_actor = hx_actor[0:1]
        feat_a, hx_a_next, squeeze_t = self.actor_trunk(obs, hx=hx_actor, done_mask=done_mask)
        logits = self.actor_head(feat_a)
        if squeeze_t:
            logits = logits.squeeze(1)
        return logits, hx_a_next

    def actor_forward(
        self,
        obs: torch.Tensor,
        hx_actor: torch.Tensor | None = None,
        done_mask: torch.Tensor | None = None,
        return_aux_v: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor] | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Actor-only forward pass with optional `aux_v_head` (strictly for PPG auxiliary phase)."""
        if hx_actor is not None and hx_actor.shape[0] == 2:
            hx_actor = hx_actor[0:1]
        feat_a, hx_a_next, squeeze_t = self.actor_trunk(obs, hx=hx_actor, done_mask=done_mask)
        logits = self.actor_head(feat_a)
        if return_aux_v:
            aux_v_logits = self.aux_v_head(feat_a)
            if squeeze_t:
                logits = logits.squeeze(1)
                aux_v_logits = aux_v_logits.squeeze(1)
            return logits, aux_v_logits, hx_a_next
        if squeeze_t:
            logits = logits.squeeze(1)
        return logits, hx_a_next

    def critic_forward(
        self,
        obs: torch.Tensor,
        hx_critic: torch.Tensor | None = None,
        done_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Critic-only forward pass returning `(values, v_logits, hx_critic_next)`."""
        if hx_critic is not None and hx_critic.shape[0] == 2:
            hx_critic = hx_critic[1:2]
        feat_c, hx_c_next, squeeze_t = self.critic_trunk(obs, hx=hx_critic, done_mask=done_mask)
        v_logits = self.critic_head(feat_c)
        values = self.logits_to_value(v_logits)
        if squeeze_t:
            v_logits = v_logits.squeeze(1)
            values = values.squeeze(1)
        return values, v_logits, hx_c_next

    def forward(
        self,
        obs: torch.Tensor,
        hx: torch.Tensor | None = None,
        done_mask: torch.Tensor | None = None,
        return_v_logits: bool = False,
        return_aux_v: bool = False,
    ) -> tuple[torch.Tensor, ...]:
        """Combined Actor + Critic forward with `hx` of shape `(2, B, gru_dim)`.

        `done_mask[b, t] == 1.0` resets both actor and critic GRU states BEFORE step `t + 1`.
        Default return is `(logits, values, hx_next)`.
        """
        bsz = obs.shape[0]
        if hx is None:
            hx = self.initial_state(bsz, obs.device)
        if hx.shape[0] != 2:
            raise ValueError(f"Expected hx shape (2, B, {self.gru_dim}), got {tuple(hx.shape)}")

        hx_a = hx[0:1]
        hx_c = hx[1:2]

        feat_a, hx_a_next, squeeze_t = self.actor_trunk(obs, hx=hx_a, done_mask=done_mask)
        feat_c, hx_c_next, _ = self.critic_trunk(obs, hx=hx_c, done_mask=done_mask)

        logits = self.actor_head(feat_a)
        v_logits = self.critic_head(feat_c)
        values = self.logits_to_value(v_logits)
        hx_next = torch.cat([hx_a_next, hx_c_next], dim=0)

        aux_v_logits = self.aux_v_head(feat_a) if return_aux_v else None
        if squeeze_t:
            logits = logits.squeeze(1)
            v_logits = v_logits.squeeze(1)
            values = values.squeeze(1)
            if aux_v_logits is not None:
                aux_v_logits = aux_v_logits.squeeze(1)

        if return_v_logits and return_aux_v:
            assert aux_v_logits is not None
            return logits, values, v_logits, hx_next, aux_v_logits
        if return_v_logits:
            return logits, values, v_logits, hx_next
        if return_aux_v:
            assert aux_v_logits is not None
            return logits, values, hx_next, aux_v_logits
        return logits, values, hx_next


def infer_v4_model_kwargs(sd: dict[str, torch.Tensor]) -> dict[str, int]:
    """Infer constructor kwargs from a `GeneralistV4Decoupled` state dict."""
    kw: dict[str, int] = {}
    if "actor_trunk.post_ln.weight" in sd:
        kw["gru_dim"] = int(sd["actor_trunk.post_ln.weight"].shape[0])
    if "actor_head.2.weight" in sd:
        kw["num_actions"] = int(sd["actor_head.2.weight"].shape[0])
    if "critic_head.3.weight" in sd:
        kw["num_bins"] = int(sd["critic_head.3.weight"].shape[0])
    return kw

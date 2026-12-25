"""Behavioural Cloning + Moving-KL trainer for Kid Chameleon IMPALA-CNN-GRU.

Runs locally on Apple Silicon (MPS/CPU) for $0 smoke tests and on Google Colab
CUDA GPUs (L4/A100/T4/G4) with bf16/fp16 autocast and atomic checkpointing.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.actions import NUM_ACTIONS
from src.model import KidPolicy


def pick_device(requested: str = "auto") -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class SequenceDataset:
    """Samples fixed-length contiguous chunks (T) from packed episode trajectories."""

    def __init__(self, npz_path: Path, seq_len: int = 64) -> None:
        d = np.load(npz_path)
        self.frames = d["frames"]          # (N, 3, 84, 84) uint8
        self.egos = d["egos"]              # (N, 18) float32
        self.actions = d["actions"]        # (N,) int64
        self.ep_starts = d["ep_starts"]
        self.ep_lengths = d["ep_lengths"]
        self.frame_skip = int(d["frame_skip"])
        self.seq_len = seq_len

        # Build valid (start, length) windows across all episodes
        self.windows: list[tuple[int, int]] = []
        for s, l in zip(self.ep_starts, self.ep_lengths):
            s, l = int(s), int(l)
            if l <= seq_len:
                self.windows.append((s, l))
            else:
                for off in range(0, l - seq_len + 1, max(1, seq_len // 4)):
                    self.windows.append((s + off, seq_len))
                if (l - seq_len) % max(1, seq_len // 4) != 0:
                    self.windows.append((s + l - seq_len, seq_len))

        # Per-step importance weight: upweight action transitions and rare actions!
        counts = np.bincount(self.actions, minlength=NUM_ACTIONS).astype(np.float64)
        inv_freq = np.where(counts > 0, (counts.sum() / np.maximum(counts, 1.0)) ** 0.35, 1.0)
        inv_freq = np.clip(inv_freq, 0.5, 5.0)
        self.step_weights = inv_freq[self.actions].astype(np.float32)
        # Boost action-change frames (key timing edges like jump onset and warp trigger)
        for s, l in zip(self.ep_starts, self.ep_lengths):
            s, l = int(s), int(l)
            if l > 1:
                changed = self.actions[s + 1 : s + l] != self.actions[s : s + l - 1]
                self.step_weights[s + 1 : s + l][changed] *= 2.0

    def sample_batch(
        self, batch_size: int, rng: np.random.Generator, augment: bool = True
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        idxs = rng.integers(0, len(self.windows), size=batch_size)
        T = self.seq_len
        B_frames = np.zeros((batch_size, T, 3, 84, 84), dtype=np.uint8)
        B_egos = np.zeros((batch_size, T, self.egos.shape[-1]), dtype=np.float32)
        B_actions = np.full((batch_size, T), -100, dtype=np.int64)
        B_weights = np.zeros((batch_size, T), dtype=np.float32)

        for bi, wi in enumerate(idxs):
            s, l = self.windows[int(wi)]
            # Randomise window start by +/- 8 frames inside episode for dense shift-free coverage
            if l == T:
                jitter = int(rng.integers(-8, 9))
                s_try = s + jitter
                if 0 <= s_try and s_try + l <= len(self.actions):
                    s = s_try
            fr = self.frames[s : s + l]
            B_frames[bi, :l] = fr
            B_egos[bi, :l] = self.egos[s : s + l]
            B_actions[bi, :l] = self.actions[s : s + l]
            w = self.step_weights[s : s + l].copy()
            # GRU burn-in: downweight first 16 frames of chunk so policy relies on warm GRU state
            if l > 24:
                w[:16] *= 0.25
            B_weights[bi, :l] = w

        return (
            torch.from_numpy(B_frames),
            torch.from_numpy(B_egos),
            torch.from_numpy(B_actions),
            torch.from_numpy(B_weights),
        )


def train_bc(
    dataset_path: Path,
    out_dir: Path,
    obs_mode: str = "hybrid",
    seq_len: int = 64,
    batch_size: int = 32,
    steps: int = 1500,
    lr: float = 3e-4,
    init_ckpt: Path | None = None,
    kl_coef: float = 0.0,
    device_str: str = "auto",
    augment: bool = True,
) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    device = pick_device(device_str)
    ds = SequenceDataset(dataset_path, seq_len=seq_len)
    model = KidPolicy(num_actions=NUM_ACTIONS, obs_mode=obs_mode).to(device)
    if init_ckpt is not None and init_ckpt.exists():
        sd = torch.load(init_ckpt, map_location=device, weights_only=True)
        model.load_state_dict(sd["model"])
        print(f"[train_bc] Loaded init weights from {init_ckpt}")

    anchor = None
    if kl_coef > 0.0 and init_ckpt is not None and init_ckpt.exists():
        anchor = KidPolicy(num_actions=NUM_ACTIONS, obs_mode=obs_mode).to(device)
        anchor.load_state_dict(model.state_dict())
        anchor.eval()
        for p in anchor.parameters():
            p.requires_grad_(False)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(steps, 1), eta_min=lr * 0.05)
    use_amp = device.type in ("cuda", "mps")
    if device.type == "cuda":
        amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    else:
        amp_dtype = torch.float16

    print(
        f"[train_bc] device={device} mode={obs_mode} params={model.param_count():,} "
        f"windows={len(ds.windows)} steps={steps} bs={batch_size} seq={seq_len} amp={use_amp}"
    )

    rng = np.random.default_rng(123)
    t0 = time.perf_counter()
    best_loss = float("inf")
    metrics = []

    model.train()
    for step in range(1, steps + 1):
        frames, egos, actions, weights = ds.sample_batch(batch_size, rng, augment=augment)
        frames = frames.to(device, non_blocking=True)
        egos = egos.to(device, non_blocking=True)
        actions = actions.to(device, non_blocking=True)
        weights = weights.to(device, non_blocking=True)

        # Mild random hidden-state noise on half the batches so GRU handles long warm rollouts
        hx0 = model.initial_state(batch_size, device)
        if augment and (step % 2 == 0):
            hx0 = torch.randn_like(hx0) * 0.15

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            logits, _, _ = model(frames, egos, hx=hx0)
            # Weighted cross entropy ignoring -100 padding
            ce = F.cross_entropy(
                logits.reshape(-1, NUM_ACTIONS),
                actions.reshape(-1),
                ignore_index=-100,
                reduction="none",
            ).reshape(actions.shape)
            valid = (actions != -100).float()
            loss = (ce * weights * valid).sum() / (weights * valid).sum().clamp_min(1.0)

            if anchor is not None:
                with torch.no_grad():
                    a_logits, _, _ = anchor(frames, egos, hx=hx0)
                kl = F.kl_div(
                    F.log_softmax(logits, dim=-1),
                    F.softmax(a_logits, dim=-1),
                    reduction="none",
                ).sum(dim=-1)
                loss = loss + kl_coef * (kl * valid).sum() / valid.sum().clamp_min(1.0)

        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()

        if step % max(1, steps // 15) == 0 or step == steps or step == 1:
            with torch.no_grad():
                preds = logits.argmax(dim=-1)
                acc = ((preds == actions) & (actions != -100)).float().sum() / valid.sum().clamp_min(1.0)
            dt = time.perf_counter() - t0
            rec = {"step": step, "loss": float(loss.item()), "acc": float(acc.item()), "sec": round(dt, 2)}
            metrics.append(rec)
            print(
                f"[step {step:5d}/{steps}] loss={rec['loss']:.4f} acc={rec['acc']*100:5.1f}% "
                f"lr={sched.get_last_lr()[0]:.2e} elapsed={dt:.1f}s",
                flush=True,
            )
            if rec["loss"] < best_loss:
                best_loss = rec["loss"]
                tmp = out_dir / "best.pt.tmp"
                torch.save(
                    {
                        "model": model.state_dict(),
                        "obs_mode": obs_mode,
                        "frame_skip": ds.frame_skip,
                        "num_actions": NUM_ACTIONS,
                        "step": step,
                        "loss": best_loss,
                    },
                    tmp,
                )
                os.replace(tmp, out_dir / "best.pt")

    tmp_last = out_dir / "last.pt.tmp"
    torch.save(
        {
            "model": model.state_dict(),
            "obs_mode": obs_mode,
            "frame_skip": ds.frame_skip,
            "num_actions": NUM_ACTIONS,
            "step": steps,
            "loss": float(loss.item()),
        },
        tmp_last,
    )
    os.replace(tmp_last, out_dir / "last.pt")
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print("__STEP_OK__")
    return {"best_loss": best_loss, "final_acc": metrics[-1]["acc"], "elapsed_sec": time.perf_counter() - t0}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", required=True)
    p.add_argument("--out-dir", default="checkpoints/bc")
    p.add_argument("--obs-mode", choices=("hybrid", "pixels_only"), default="hybrid")
    p.add_argument("--seq-len", type=int, default=64)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--steps", type=int, default=1500)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--init-ckpt", default=None)
    p.add_argument("--kl-coef", type=float, default=0.0)
    p.add_argument("--device", default="auto")
    p.add_argument("--no-augment", action="store_true")
    args = p.parse_args()
    train_bc(
        dataset_path=Path(args.dataset),
        out_dir=Path(args.out_dir),
        obs_mode=args.obs_mode,
        seq_len=args.seq_len,
        batch_size=args.batch_size,
        steps=args.steps,
        lr=args.lr,
        init_ckpt=Path(args.init_ckpt) if args.init_ckpt else None,
        kl_coef=args.kl_coef,
        device_str=args.device,
        augment=not args.no_augment,
    )


if __name__ == "__main__":
    main()

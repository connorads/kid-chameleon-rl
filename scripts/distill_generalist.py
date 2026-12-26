#!/usr/bin/env python3
"""Sequence-level Distillation (BC + Spatial Noise Augmentation) of Go-Explore Teacher
solutions into GeneralistConvGRU (STRICTLY trained on TRAIN stages, evaluated on the
16 locked UNSEEN test stages!).

Zero human demos. Zero unseen leakage. Zero absolute stage coordinates.
Takes ~90 seconds on Apple M5 MPS.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.eval_generalist import evaluate_generalist, evaluate_sequential_campaign
from src.generalist_model import GeneralistConvGRU
from src.generalist_obs import GEN_OBS_DIM, GRID_FLAT, NUM_GEN_ACTIONS


def load_episodes(dataset_paths: list[str]) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    eps: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    for dp in dataset_paths:
        with np.load(dp) as zf:
            idx = 0
            while f"obs_{idx}" in zf.files:
                o = zf[f"obs_{idx}"].astype(np.float32)
                a = zf[f"act_{idx}"].astype(np.int64)
                m = zf[f"meta_{idx}"].astype(np.int32)
                if len(a) >= 12:
                    eps.append((o, a, m))
                idx += 1
    return eps


def sample_seq_batch(
    eps: list[tuple[np.ndarray, np.ndarray, np.ndarray]],
    batch_size: int,
    seq_len: int,
    rng: np.random.Generator,
    noise_std: float = 0.02,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    obs_b = np.zeros((batch_size, seq_len, GEN_OBS_DIM), dtype=np.float32)
    act_b = np.zeros((batch_size, seq_len), dtype=np.int64)
    mask_b = np.zeros((batch_size, seq_len), dtype=np.float32)

    # Weight episodes inversely by stage count so every solved stage contributes equally!
    stage_ids = [int(e[2][0]) for e in eps]
    counts: dict[int, int] = {}
    for s in stage_ids:
        counts[s] = counts.get(s, 0) + 1
    weights = np.array([1.0 / counts[s] for s in stage_ids], dtype=np.float64)
    weights /= weights.sum()

    chosen = rng.choice(len(eps), size=batch_size, p=weights)
    for i, ep_i in enumerate(chosen):
        o, a, _ = eps[int(ep_i)]
        n = len(a)
        if n >= seq_len:
            # 25% start from frame 0 (sharp spawn behaviour!), 75% random slice including flag finish
            if rng.random() < 0.25:
                s0 = 0
            elif rng.random() < 0.35:
                s0 = n - seq_len
            else:
                s0 = int(rng.integers(0, n - seq_len + 1))
            obs_b[i] = o[s0 : s0 + seq_len]
            act_b[i] = a[s0 : s0 + seq_len]
            mask_b[i] = 1.0
        else:
            obs_b[i, :n] = o
            act_b[i, :n] = a
            mask_b[i, :n] = 1.0

    if noise_std > 0.0:
        # Light Gaussian jitter on continuous ego features + mild spatial enemy/flow dropout
        # so the 2D ConvNet learns robust, invariant platforming instead of memorising traces!
        obs_b[:, :, GRID_FLAT + 10 :] += rng.normal(0.0, noise_std, size=obs_b[:, :, GRID_FLAT + 10 :].shape).astype(np.float32)
        if rng.random() < 0.35:
            obs_b[:, :, :GRID_FLAT] += rng.normal(0.0, 0.015, size=obs_b[:, :, :GRID_FLAT].shape).astype(np.float32)

    return obs_b, act_b, mask_b


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--init-ckpt", default="")
    ap.add_argument("--steps", type=int, default=1800)
    ap.add_argument("--batch-size", type=int, default=48)
    ap.add_argument("--seq-len", type=int, default=64)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--weight-decay", type=float, default=5e-3)
    ap.add_argument("--label-smooth", type=float, default=0.08)
    ap.add_argument("--noise-std", type=float, default=0.03)
    ap.add_argument("--eval-every", type=int, default=450)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)

    eps = load_episodes(args.datasets)
    stages = sorted({int(e[2][1]) for e in eps})
    total_frames = sum(len(e[1]) for e in eps)
    print(f"Loaded {len(eps)} winning episodes across {len(stages)} distinct TRAIN stages ({total_frames:,} steps) on {dev}")

    policy = GeneralistConvGRU().to(dev)
    if args.init_ckpt and Path(args.init_ckpt).exists():
        ck = torch.load(args.init_ckpt, map_location="cpu", weights_only=False)
        policy.load_state_dict(ck["model"] if "model" in ck else ck)
        print(f"Warm-started from {args.init_ckpt}")

    opt = torch.optim.AdamW(policy.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps, eta_min=5e-5)

    best_comp = -1.0
    t0 = time.perf_counter()
    for step in range(1, args.steps + 1):
        policy.train()
        obs_b, act_b, mask_b = sample_seq_batch(eps, args.batch_size, args.seq_len, rng, noise_std=args.noise_std)
        ot = torch.from_numpy(obs_b).to(dev)
        at = torch.from_numpy(act_b).to(dev)
        mt = torch.from_numpy(mask_b).to(dev)

        logits, _, _ = policy(ot, policy.initial_state(args.batch_size, dev))
        ce = F.cross_entropy(
            logits.reshape(-1, NUM_GEN_ACTIONS),
            at.reshape(-1),
            reduction="none",
            label_smoothing=args.label_smooth,
        ).reshape(args.batch_size, args.seq_len)
        loss = (ce * mt).sum() / mt.sum().clamp_min(1.0)

        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
        opt.step()
        sched.step()

        if step == 1 or step % 150 == 0 or step == args.steps:
            with torch.no_grad():
                acc = ((logits.argmax(-1) == at).float() * mt).sum() / mt.sum().clamp_min(1.0)
            print(f"[bc {step:4d}/{args.steps} | {time.perf_counter()-t0:5.1f}s] loss={loss.item():.4f} acc={acc.item()*100:5.1f}% lr={sched.get_last_lr()[0]:.1e}")

        if step % args.eval_every == 0 or step == args.steps:
            sd = {k: v.detach().cpu() for k, v in policy.state_dict().items()}
            ev = evaluate_generalist(sd, workers=8, quick=(step < args.steps))
            td = ev["train_direct"]
            ud = ev["unseen_direct"]
            uh = ev["unseen_helmet"]
            print(
                f"  === EVAL step={step} | comp={ev['composite']:5.2f} | "
                f"TR_DIR={td['win']*100:5.1f}% ({td['bfs']*100:4.1f}% bfs) | "
                f"UN_DIR={ud['win']*100:5.1f}% ({ud['bfs']*100:4.1f}% bfs) | "
                f"UN_HLM={uh['win']*100:5.1f}% ({uh['bfs']*100:4.1f}% bfs) ==="
            )
            payload = {"model": sd, "step": step, "best_composite": max(best_comp, ev["composite"]), "eval": ev}
            torch.save(payload, out_dir / "latest.pt")
            if ev["composite"] > best_comp:
                best_comp = ev["composite"]
                payload["best_composite"] = best_comp
                torch.save(payload, out_dir / "best.pt")
                print(f"  *** NEW BEST DISTILLED GENERALIST (comp={best_comp:.2f}) ***")

    # Run full sequential campaign test on best checkpoint!
    best_ck = torch.load(out_dir / "best.pt", map_location="cpu", weights_only=False)
    camp = evaluate_sequential_campaign(best_ck["model"])
    print("\n=== SEQUENTIAL CAMPAIGN (NO L2 WARP) ===", json.dumps(camp))
    (out_dir / "campaign.json").write_text(json.dumps(camp, indent=2) + "\n")


if __name__ == "__main__":
    main()

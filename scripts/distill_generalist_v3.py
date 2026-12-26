#!/usr/bin/env python3
"""Sequence-level v3 Distillation (BC + Exact Horizontal Mirror + Aux BFS Progress)
of Go-Explore v3 and DAgger v3 datasets into `GeneralistV3ConvGRU`.

Zero human demos. Zero unseen training leakage. Zero unseen checkpoint selection bias.
Checkpoints (`best.pt`) are selected strictly on `train_direct` + `train_clean` rollout
scores (or held-out/training loss when `--no-eval` is set); `unseen` metrics are logged
honestly for tracking only.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.eval_generalist_v3 import evaluate_generalist_v3, evaluate_sequential_campaign_v3
from src.generalist_v3_model import GeneralistV3ConvGRU
from src.generalist_v3_obs import (
    EGO_V3_OBJ_OFFSET,
    GEN_V3_OBS_DIM,
    GRID_V3_FLAT,
    MAX_V3_OBJECTS,
    NUM_GEN_V3_ACTIONS,
    OBJ_V3_FEAT_DIM,
    mirror_v3_batch,
)

# Continuous scalar ego indices safe to jitter (excludes binary/one-hot flags and zeroed abs coords 28..29)
_CONT_BASE_EGO_INDICES = np.array([10, 11, 18, 19, 22, 23, 24, 25, 26, 27], dtype=np.intp)


@dataclass(slots=True)
class EpisodeV3:
    obs: np.ndarray        # (T, 1616) float32
    act: np.ndarray        # (T,) int64
    prog: np.ndarray       # (T,) float32 in [0, 1]
    stage_idx: int
    level_id: int
    helmet_id: int
    is_proc: int           # 0=real train stage, 1=procedural WRAM stage
    proc_id: int           # -1 for real stages


def parse_dataset_paths(raw_args: list[str]) -> list[str]:
    paths: list[str] = []
    for item in raw_args:
        for part in item.split(","):
            p = part.strip()
            if p:
                paths.append(p)
    if not paths:
        raise ValueError("No dataset paths provided via --datasets")
    return paths


def load_v3_episodes(dataset_paths: list[str], min_len: int = 2) -> list[EpisodeV3]:
    """Load one or more v3 `.npz` datasets saved by `solve_train_stages_v3.py` or `harvest_dagger_v3.py`."""
    episodes: list[EpisodeV3] = []
    for dp in dataset_paths:
        p = Path(dp)
        if not p.exists():
            raise FileNotFoundError(f"Dataset file not found: {dp}")
        with np.load(p) as zf:
            files = set(zf.files)
            idx = 0
            while f"obs_{idx}" in files:
                obs = zf[f"obs_{idx}"].astype(np.float32, copy=False)
                act = zf[f"act_{idx}"].astype(np.int64, copy=False)
                meta = zf[f"meta_{idx}"].astype(np.int32, copy=False) if f"meta_{idx}" in files else np.zeros(5, dtype=np.int32)

                if obs.ndim != 2 or obs.shape[1] != GEN_V3_OBS_DIM:
                    raise ValueError(
                        f"{dp} obs_{idx} has shape {obs.shape}, expected (T, {GEN_V3_OBS_DIM})"
                    )
                tlen = len(act)
                if len(obs) != tlen:
                    raise ValueError(f"{dp} episode {idx}: len(obs)={len(obs)} != len(act)={tlen}")

                if tlen >= min_len:
                    prog: np.ndarray | None = None
                    for prog_key in (f"bfs_prog_{idx}", f"bfs_progress_{idx}", f"prog_{idx}"):
                        if prog_key in files:
                            cand = zf[prog_key].astype(np.float32, copy=False)
                            if cand.shape == (tlen,):
                                prog = np.clip(cand, 0.0, 1.0)
                                break
                    if prog is None:
                        prog = ((np.arange(tlen, dtype=np.float32) + 1.0) / float(tlen)).astype(np.float32)

                    stage_idx = int(meta[0]) if len(meta) > 0 else idx
                    level_id = int(meta[1]) if len(meta) > 1 else stage_idx
                    helmet_id = int(meta[2]) if len(meta) > 2 else 0
                    is_proc = int(meta[3]) if len(meta) > 3 else 0
                    proc_id = int(meta[4]) if len(meta) > 4 else (-1 if not is_proc else stage_idx)

                    episodes.append(
                        EpisodeV3(
                            obs=obs,
                            act=act,
                            prog=prog,
                            stage_idx=stage_idx,
                            level_id=level_id,
                            helmet_id=helmet_id,
                            is_proc=is_proc,
                            proc_id=proc_id,
                        )
                    )
                idx += 1
    return episodes


def compute_episode_weights(episodes: list[EpisodeV3], real_sample_prob: float = -1.0) -> np.ndarray:
    """Inverse-stage-frequency episode weights so every real & proc stage contributes fairly."""
    n = len(episodes)
    if n == 0:
        raise ValueError("Cannot compute weights for an empty episode list")

    real_counts: dict[int, int] = {}
    proc_counts: dict[int, int] = {}
    for ep in episodes:
        if ep.is_proc:
            proc_counts[ep.proc_id] = proc_counts.get(ep.proc_id, 0) + 1
        else:
            real_counts[ep.level_id] = real_counts.get(ep.level_id, 0) + 1

    has_real = len(real_counts) > 0
    has_proc = len(proc_counts) > 0

    if has_real and has_proc:
        if real_sample_prob > 0.0:
            p_real = float(np.clip(real_sample_prob, 0.05, 0.95))
        else:
            # Keep real train stages at >=50% weight even when hundreds of proc episodes are mixed in
            raw_share = len(real_counts) / float(len(real_counts) + len(proc_counts))
            p_real = float(np.clip(max(0.50, raw_share), 0.50, 0.75))
        p_proc = 1.0 - p_real
    elif has_real:
        p_real, p_proc = 1.0, 0.0
    else:
        p_real, p_proc = 0.0, 1.0

    weights = np.zeros(n, dtype=np.float64)
    n_real_stages = max(len(real_counts), 1)
    n_proc_stages = max(len(proc_counts), 1)
    for i, ep in enumerate(episodes):
        if ep.is_proc:
            weights[i] = p_proc / float(n_proc_stages * proc_counts[ep.proc_id])
        else:
            weights[i] = p_real / float(n_real_stages * real_counts[ep.level_id])
    weights /= weights.sum()
    return weights


def apply_ego_jitter(obs_b: np.ndarray, rng: np.random.Generator, ego_jitter_std: float) -> None:
    """In-place mild Gaussian jitter strictly on continuous ego + active object kinematics."""
    if ego_jitter_std <= 0.0:
        return
    ego = obs_b[:, :, GRID_V3_FLAT:]
    base_noise = rng.normal(
        0.0,
        ego_jitter_std,
        size=(obs_b.shape[0], obs_b.shape[1], len(_CONT_BASE_EGO_INDICES)),
    ).astype(np.float32)
    ego[:, :, _CONT_BASE_EGO_INDICES] += base_noise

    # Jitter (odx, ody, ovx, ovy) ONLY for active dynamic object slots (flag at offset +7 > 0.5)
    objs = ego[:, :, EGO_V3_OBJ_OFFSET:].reshape(
        obs_b.shape[0], obs_b.shape[1], MAX_V3_OBJECTS, OBJ_V3_FEAT_DIM
    )
    active = (objs[:, :, :, 7:8] > 0.5).astype(np.float32)
    obj_noise = rng.normal(
        0.0,
        ego_jitter_std,
        size=(obs_b.shape[0], obs_b.shape[1], MAX_V3_OBJECTS, 4),
    ).astype(np.float32)
    objs[:, :, :, :4] += obj_noise * active


def sample_seq_batch(
    episodes: list[EpisodeV3],
    ep_weights: np.ndarray,
    batch_size: int,
    seq_len: int,
    rng: np.random.Generator,
    mirror_prob: float = 0.5,
    ego_jitter_std: float = 0.015,
    pack_short: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Sample `(B, T)` sequence chunks with exact episode-boundary `done_mask`, horizontal mirror, and ego jitter."""
    obs_b = np.zeros((batch_size, seq_len, GEN_V3_OBS_DIM), dtype=np.float32)
    act_b = np.zeros((batch_size, seq_len), dtype=np.int64)
    prog_b = np.zeros((batch_size, seq_len), dtype=np.float32)
    loss_mask_b = np.zeros((batch_size, seq_len), dtype=np.float32)
    done_mask_b = np.zeros((batch_size, seq_len), dtype=np.float32)

    chosen = rng.choice(len(episodes), size=batch_size, p=ep_weights)
    for i, ep_i in enumerate(chosen):
        ep = episodes[int(ep_i)]
        n = len(ep.act)
        if n >= seq_len:
            r = rng.random()
            if r < 0.25:
                s0 = 0
            elif r < 0.50:
                s0 = n - seq_len
            else:
                s0 = int(rng.integers(0, n - seq_len + 1))
            obs_b[i] = ep.obs[s0 : s0 + seq_len]
            act_b[i] = ep.act[s0 : s0 + seq_len]
            prog_b[i] = ep.prog[s0 : s0 + seq_len]
            loss_mask_b[i] = 1.0
            if s0 + seq_len == n:
                done_mask_b[i, seq_len - 1] = 1.0
        else:
            # Place episode and optionally pack subsequent short slices with exact GRU done_mask resets
            pos = 0
            cur_ep = ep
            while pos < seq_len:
                rem = seq_len - pos
                cn = len(cur_ep.act)
                take = min(cn, rem)
                obs_b[i, pos : pos + take] = cur_ep.obs[:take]
                act_b[i, pos : pos + take] = cur_ep.act[:take]
                prog_b[i, pos : pos + take] = cur_ep.prog[:take]
                loss_mask_b[i, pos : pos + take] = 1.0
                if take == cn:
                    done_mask_b[i, pos + take - 1] = 1.0
                pos += take
                if not pack_short or pos >= seq_len:
                    break
                next_i = int(rng.choice(len(episodes), p=ep_weights))
                cur_ep = episodes[next_i]

    # Exact Left<->Right horizontal mirror augmentation (skips murder-wall frames automatically)
    if mirror_prob > 0.0:
        flip_mask = rng.random(batch_size) < mirror_prob
        if np.any(flip_mask):
            mir_o, mir_a = mirror_v3_batch(obs_b[flip_mask], act_b[flip_mask], skip_murder_wall=True)
            obs_b[flip_mask] = mir_o
            assert mir_a is not None
            act_b[flip_mask] = mir_a

    # Apply mild continuous ego Gaussian jitter AFTER mirroring (preserves exact murder-wall flag check)
    if ego_jitter_std > 0.0:
        apply_ego_jitter(obs_b, rng, ego_jitter_std)

    return obs_b, act_b, prog_b, loss_mask_b, done_mask_b


@torch.no_grad()
def evaluate_val_loss(
    policy: GeneralistV3ConvGRU,
    val_episodes: list[EpisodeV3],
    val_weights: np.ndarray,
    device: torch.device,
    batch_size: int,
    seq_len: int,
    aux_weight: float,
    num_batches: int = 8,
    seed: int = 12345,
) -> dict[str, float]:
    if not val_episodes:
        return {}
    policy.eval()
    rng = np.random.default_rng(seed)
    tot_loss = 0.0
    tot_ce = 0.0
    tot_aux = 0.0
    tot_acc = 0.0
    for _ in range(num_batches):
        obs_b, act_b, prog_b, mask_b, done_b = sample_seq_batch(
            val_episodes,
            val_weights,
            batch_size=min(batch_size, max(len(val_episodes), 1)),
            seq_len=seq_len,
            rng=rng,
            mirror_prob=0.0,
            ego_jitter_std=0.0,
            pack_short=True,
        )
        ot = torch.from_numpy(obs_b).to(device)
        at = torch.from_numpy(act_b).to(device)
        pt = torch.from_numpy(prog_b).to(device)
        mt = torch.from_numpy(mask_b).to(device)
        dt = torch.from_numpy(done_b).to(device)
        bsz = ot.shape[0]

        logits, _, _, aux_pred = policy(ot, policy.initial_state(bsz, device), done_mask=dt, return_aux=True)
        denom = mt.sum().clamp_min(1.0)
        ce = F.cross_entropy(logits.reshape(-1, NUM_GEN_V3_ACTIONS), at.reshape(-1), reduction="none").reshape(bsz, seq_len)
        ce_loss = (ce * mt).sum() / denom
        aux_loss = (F.mse_loss(aux_pred, pt, reduction="none") * mt).sum() / denom
        loss = ce_loss + aux_weight * aux_loss
        acc = ((logits.argmax(-1) == at).float() * mt).sum() / denom

        tot_loss += float(loss.item())
        tot_ce += float(ce_loss.item())
        tot_aux += float(aux_loss.item())
        tot_acc += float(acc.item())

    return {
        "val_loss": round(tot_loss / num_batches, 5),
        "val_ce": round(tot_ce / num_batches, 5),
        "val_aux": round(tot_aux / num_batches, 5),
        "val_acc": round(tot_acc / num_batches, 4),
    }


def compute_train_selection_score(ev: dict[str, Any]) -> float:
    """Strictly train-only checkpoint selection score (ZERO unseen metrics ever used)."""
    td = ev["train_direct"]
    tc = ev["train_clean"]
    return round(
        10.0 * float(td["win"])
        + 4.0 * float(td["bfs"])
        + 5.0 * float(tc["win"])
        + 2.0 * float(tc["bfs"]),
        4,
    )


def _select_device(requested: str) -> torch.device:
    if requested == "cpu":
        return torch.device("cpu")
    if requested == "mps":
        if not torch.backends.mps.is_available():
            raise RuntimeError("Requested --device mps but MPS is not available")
        return torch.device("mps")
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Distill v3 Go-Explore + DAgger datasets into GeneralistV3ConvGRU.")
    ap.add_argument(
        "--datasets",
        nargs="+",
        required=True,
        help="One or more v3 dataset .npz paths (comma-separated and/or space-separated)",
    )
    ap.add_argument("--out-dir", required=True, help="Output directory for best.pt, latest.pt, metrics.json")
    ap.add_argument("--init-ckpt", default="", help="Optional checkpoint path to warm-start from (e.g. DAgger rounds)")
    ap.add_argument("--bench-dir", default="archives/generalist_bench")
    ap.add_argument("--steps", type=int, default=2400, help="Total gradient steps (ignored if --epochs > 0)")
    ap.add_argument("--epochs", type=int, default=0, help="If > 0, overrides --steps based on dataset frame count")
    ap.add_argument("--batch-size", type=int, default=48)
    ap.add_argument("--seq-len", type=int, default=64)
    ap.add_argument("--gru-dim", type=int, default=320)
    ap.add_argument("--lr", type=float, default=4e-4)
    ap.add_argument("--lr-min", type=float, default=2e-5)
    ap.add_argument("--weight-decay", type=float, default=3e-3)
    ap.add_argument("--label-smooth", type=float, default=0.06)
    ap.add_argument("--aux-weight", type=float, default=0.25, help="Weight for auxiliary BFS-progress head")
    ap.add_argument("--mirror-prob", type=float, default=0.5, help="Per-sequence Left<->Right mirror probability")
    ap.add_argument("--ego-jitter", type=float, default=0.015, help="Gaussian noise std on continuous ego features")
    ap.add_argument("--real-sample-prob", type=float, default=-1.0, help="Sampling share for real stages (<0 = auto)")
    ap.add_argument("--val-frac", type=float, default=0.0, help="Optional fraction of episodes held out for val loss")
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--eval-every", type=int, default=600)
    ap.add_argument("--eval-workers", type=int, default=8)
    ap.add_argument("--no-eval", action="store_true", help="Skip live emulator evaluation (select best.pt by loss)")
    ap.add_argument("--no-3life", action="store_true", help="Skip 3-life unseen tracking during evaluation")
    ap.add_argument("--campaign", action="store_true", help="Run sequential campaign evaluation on best.pt at end")
    ap.add_argument("--log-every", type=int, default=100)
    ap.add_argument("--device", choices=("auto", "mps", "cpu"), default="auto")
    ap.add_argument("--seed", type=int, default=42)
    return ap


def main() -> None:
    args = build_arg_parser().parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    dev = _select_device(args.device)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)

    dataset_paths = parse_dataset_paths(args.datasets)
    all_eps = load_v3_episodes(dataset_paths)
    if not all_eps:
        raise RuntimeError(f"Loaded 0 valid episodes from {dataset_paths}")

    # Optional episode-level train/val split (strictly within train/proc dataset)
    if args.val_frac > 0.0 and len(all_eps) >= 10:
        perm = rng.permutation(len(all_eps))
        n_val = max(1, int(round(len(all_eps) * args.val_frac)))
        val_eps = [all_eps[int(i)] for i in perm[:n_val]]
        train_eps = [all_eps[int(i)] for i in perm[n_val:]]
    else:
        train_eps = all_eps
        val_eps = []

    train_weights = compute_episode_weights(train_eps, real_sample_prob=args.real_sample_prob)
    val_weights = compute_episode_weights(val_eps, real_sample_prob=-1.0) if val_eps else np.array([], dtype=np.float64)

    real_stages = sorted({ep.level_id for ep in train_eps if not ep.is_proc})
    proc_stages = sorted({ep.proc_id for ep in train_eps if ep.is_proc})
    total_frames = sum(len(ep.act) for ep in train_eps)

    if args.epochs > 0:
        steps_per_epoch = max(1, math.ceil(total_frames / float(args.batch_size * args.seq_len)))
        total_steps = args.epochs * steps_per_epoch
    else:
        total_steps = max(1, args.steps)

    print(
        f"Loaded {len(all_eps)} episodes ({len(train_eps)} train, {len(val_eps)} val) across "
        f"{len(real_stages)} real train stages + {len(proc_stages)} proc stages "
        f"({total_frames:,} train frames) on {dev} | steps={total_steps}",
        flush=True,
    )

    policy = GeneralistV3ConvGRU(num_actions=NUM_GEN_V3_ACTIONS, gru_dim=args.gru_dim).to(dev)
    if args.init_ckpt:
        init_path = Path(args.init_ckpt)
        if not init_path.exists():
            raise FileNotFoundError(f"--init-ckpt not found: {args.init_ckpt}")
        ck = torch.load(init_path, map_location="cpu", weights_only=False)
        sd_init = ck["model"] if isinstance(ck, dict) and "model" in ck else ck
        policy.load_state_dict(sd_init)
        print(f"Warm-started GeneralistV3ConvGRU from {args.init_ckpt}", flush=True)

    opt = torch.optim.AdamW(policy.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=args.lr_min)

    metrics: dict[str, Any] = {
        "config": vars(args),
        "datasets": dataset_paths,
        "device": str(dev),
        "total_steps": total_steps,
        "dataset_stats": {
            "total_episodes": len(all_eps),
            "train_episodes": len(train_eps),
            "val_episodes": len(val_eps),
            "real_train_stages": len(real_stages),
            "proc_stages": len(proc_stages),
            "train_frames": total_frames,
        },
        "selection_rule": "train_direct+train_clean (ZERO unseen leakage)" if not args.no_eval else "neg_loss (--no-eval)",
        "train_log": [],
        "eval_log": [],
        "best_step": 0,
        "best_select_score": None,
    }

    best_select_score = -float("inf")
    last_train_loss = float("inf")
    t0 = time.perf_counter()

    for step in range(1, total_steps + 1):
        policy.train()
        obs_b, act_b, prog_b, mask_b, done_b = sample_seq_batch(
            train_eps,
            train_weights,
            batch_size=args.batch_size,
            seq_len=args.seq_len,
            rng=rng,
            mirror_prob=args.mirror_prob,
            ego_jitter_std=args.ego_jitter,
            pack_short=True,
        )

        ot = torch.from_numpy(obs_b).to(dev)
        at = torch.from_numpy(act_b).to(dev)
        pt = torch.from_numpy(prog_b).to(dev)
        mt = torch.from_numpy(mask_b).to(dev)
        dt = torch.from_numpy(done_b).to(dev)

        logits, _, _, aux_pred = policy(
            ot,
            policy.initial_state(args.batch_size, dev),
            done_mask=dt,
            return_aux=True,
        )

        denom = mt.sum().clamp_min(1.0)
        ce = F.cross_entropy(
            logits.reshape(-1, NUM_GEN_V3_ACTIONS),
            at.reshape(-1),
            reduction="none",
            label_smoothing=args.label_smooth,
        ).reshape(args.batch_size, args.seq_len)
        ce_loss = (ce * mt).sum() / denom
        aux_loss = (F.mse_loss(aux_pred, pt, reduction="none") * mt).sum() / denom
        loss = ce_loss + args.aux_weight * aux_loss

        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(policy.parameters(), args.grad_clip)
        opt.step()
        sched.step()

        last_train_loss = float(loss.item())

        if step == 1 or step % args.log_every == 0 or step == total_steps:
            with torch.no_grad():
                acc = float((((logits.argmax(-1) == at).float() * mt).sum() / denom).item())
            lr_now = float(sched.get_last_lr()[0])
            elapsed = time.perf_counter() - t0
            row = {
                "step": step,
                "elapsed_s": round(elapsed, 2),
                "loss": round(last_train_loss, 5),
                "ce_loss": round(float(ce_loss.item()), 5),
                "aux_loss": round(float(aux_loss.item()), 5),
                "acc": round(acc, 4),
                "lr": lr_now,
            }
            metrics["train_log"].append(row)
            print(
                f"[v3-bc {step:4d}/{total_steps} | {elapsed:5.1f}s] "
                f"loss={row['loss']:.4f} (ce={row['ce_loss']:.4f} aux={row['aux_loss']:.4f}) "
                f"acc={acc*100:5.1f}% lr={lr_now:.1e}",
                flush=True,
            )

        do_eval = (not args.no_eval) and (
            (args.eval_every > 0 and step % args.eval_every == 0) or step == total_steps
        )
        if do_eval:
            sd = {k: v.detach().cpu() for k, v in policy.state_dict().items()}
            val_stats = evaluate_val_loss(
                policy,
                val_eps,
                val_weights,
                dev,
                args.batch_size,
                args.seq_len,
                args.aux_weight,
            )
            ev = evaluate_generalist_v3(
                sd,
                bench_dir=args.bench_dir,
                workers=args.eval_workers,
                include_3life=(not args.no_3life) and (step == total_steps),
                quick=(step < total_steps),
            )
            select_score = compute_train_selection_score(ev)
            td = ev["train_direct"]
            tc = ev["train_clean"]
            ud = ev["unseen_direct"]
            uh = ev["unseen_helmet"]
            print(
                f"  === EVAL step={step} | train_sel={select_score:5.2f} (best={max(best_select_score, select_score):5.2f}) | "
                f"TR_DIR={td['win']*100:5.1f}% ({td['bfs']*100:4.1f}% bfs) | "
                f"TR_CLN={tc['win']*100:5.1f}% ({tc['bfs']*100:4.1f}% bfs) || "
                f"[LOG-ONLY] UN_DIR={ud['win']*100:5.1f}% ({ud['bfs']*100:4.1f}% bfs) | "
                f"UN_HLM={uh['win']*100:5.1f}% ({uh['bfs']*100:4.1f}% bfs) ===",
                flush=True,
            )
            if (not args.no_3life) and (step == total_steps) and ev["unseen_3life"]["n"] > 0:
                u3 = ev["unseen_3life"]
                print(
                    f"  === [LOG-ONLY] UN_3LIFE={u3['wins']}/{u3['n']} ({u3['win']*100:5.1f}%, {u3['bfs']*100:4.1f}% bfs) ===",
                    flush=True,
                )

            is_best = select_score > best_select_score
            if is_best:
                best_select_score = select_score
                metrics["best_step"] = step
                metrics["best_select_score"] = best_select_score

            payload = {
                "model": sd,
                "step": step,
                "obs_dim": GEN_V3_OBS_DIM,
                "num_actions": NUM_GEN_V3_ACTIONS,
                "gru_dim": args.gru_dim,
                "select_score": select_score,
                "best_select_score": best_select_score,
                "val": val_stats,
                "eval": ev,
                "args": vars(args),
            }
            torch.save(payload, out_dir / "latest.pt")
            if is_best:
                torch.save(payload, out_dir / "best.pt")
                print(f"  *** NEW BEST v3 GENERALIST (train_sel={best_select_score:.2f}) ***", flush=True)

            ev_compact = {k: v for k, v in ev.items() if k != "rows"}
            metrics["eval_log"].append(
                {
                    "step": step,
                    "select_score": select_score,
                    "is_best": is_best,
                    "val": val_stats,
                    "eval": ev_compact,
                }
            )
            (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")

    if args.no_eval:
        sd = {k: v.detach().cpu() for k, v in policy.state_dict().items()}
        val_stats = evaluate_val_loss(
            policy,
            val_eps,
            val_weights,
            dev,
            args.batch_size,
            args.seq_len,
            args.aux_weight,
        )
        select_score = -val_stats["val_loss"] if val_stats else -last_train_loss
        best_select_score = select_score
        metrics["best_step"] = total_steps
        metrics["best_select_score"] = round(best_select_score, 5)
        payload = {
            "model": sd,
            "step": total_steps,
            "obs_dim": GEN_V3_OBS_DIM,
            "num_actions": NUM_GEN_V3_ACTIONS,
            "gru_dim": args.gru_dim,
            "select_score": select_score,
            "best_select_score": best_select_score,
            "val": val_stats,
            "eval": None,
            "args": vars(args),
        }
        torch.save(payload, out_dir / "latest.pt")
        torch.save(payload, out_dir / "best.pt")
        (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
        print(
            f"Saved latest.pt, best.pt, and metrics.json to {out_dir} (--no-eval, select_score={select_score:.5f})",
            flush=True,
        )
    elif args.campaign and (out_dir / "best.pt").exists():
        best_ck = torch.load(out_dir / "best.pt", map_location="cpu", weights_only=False)
        camp = evaluate_sequential_campaign_v3(best_ck["model"])
        print("\n=== SEQUENTIAL CAMPAIGN v3 (NO WARP) ===", json.dumps(camp), flush=True)
        (out_dir / "campaign.json").write_text(json.dumps(camp, indent=2) + "\n")
        metrics["campaign"] = camp
        (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")


if __name__ == "__main__":
    main()

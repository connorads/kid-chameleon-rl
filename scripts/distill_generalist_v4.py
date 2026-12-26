#!/usr/bin/env python3
"""Sequence-level v4 Distillation with 16-Step GRU Burn-In & Exact Horizontal Mirror.

Distils `archives/exit_v4_h0/dataset.npz` (and any v3/v4 `.npz` trajectories) into
`GeneralistV4Decoupled` (Actor trunk + Actor head + optional Critic HL-Gauss init on returns)
on `cuda | mps | cpu`:
- 16-step GRU burn-in (`--burn-in 16` + `--seq-len 64`, total slice 80 steps): runs the first 16
  steps under `torch.no_grad()` to warm up `hx`, then computes CE loss strictly on the last 64 steps.
- Exact Left<->Right horizontal mirror augmentation (`mirror_v3_batch`, `p=0.5`),
  `label_smooth=0.05`, `weight_decay=3e-3`, `AdamW` cosine LR (`4e-4 -> 2e-5`).
- ZERO LEAKAGE: NEVER loads `split="unseen"` unless `--eval-unseen` is explicitly passed
  (and never if `--no-unseen-eval` or `--no-eval` is passed). Checkpoint selection (`best.pt`)
  uses strictly `split="train"` (`train_direct` + `train_clean`) or loss when `--no-eval`.
"""
from __future__ import annotations

import argparse
import contextlib
import json
import math
import multiprocessing as mp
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

from src.generalist_v3_obs import (
    EGO_V3_OBJ_OFFSET,
    GEN_V3_OBS_DIM,
    GRID_V3_FLAT,
    MAX_V3_OBJECTS,
    NUM_GEN_V3_ACTIONS,
    OBJ_V3_FEAT_DIM,
    mirror_v3_batch,
)
from src.generalist_v4_env import GeneralistV4KidEnv
from src.generalist_v4_model import GeneralistV4Decoupled, infer_v4_model_kwargs

# Continuous scalar ego indices safe to jitter (excludes binary/one-hot flags and zeroed abs coords)
_CONT_BASE_EGO_INDICES = np.array([10, 11, 18, 19, 22, 23, 24, 25, 26, 27], dtype=np.intp)


@dataclass(slots=True)
class EpisodeV4:
    obs: np.ndarray        # (T, 1616) float32
    act: np.ndarray        # (T,) int64
    ret: np.ndarray        # (T,) float32 discounted return targets (for optional critic init)
    stage_idx: int
    level_id: int
    helmet_id: int
    is_proc: int
    proc_id: int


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


def _discounted_returns(rewards: np.ndarray, gamma: float) -> np.ndarray:
    out = np.zeros_like(rewards, dtype=np.float32)
    running = 0.0
    for t in range(len(rewards) - 1, -1, -1):
        running = float(rewards[t]) + gamma * running
        out[t] = running
    return out


def load_v4_episodes(
    dataset_paths: list[str],
    min_len: int = 2,
    critic_gamma: float = 0.997,
) -> list[EpisodeV4]:
    """Load one or more v3/v4 `.npz` datasets into `EpisodeV4` records."""
    episodes: list[EpisodeV4] = []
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
                meta = (
                    zf[f"meta_{idx}"].astype(np.int32, copy=False)
                    if f"meta_{idx}" in files
                    else np.zeros(5, dtype=np.int32)
                )
                if obs.ndim != 2 or obs.shape[1] != GEN_V3_OBS_DIM:
                    raise ValueError(
                        f"{dp} obs_{idx} has shape {obs.shape}, expected (T, {GEN_V3_OBS_DIM})"
                    )
                tlen = len(act)
                if len(obs) != tlen:
                    raise ValueError(f"{dp} episode {idx}: len(obs)={len(obs)} != len(act)={tlen}")

                if tlen >= min_len:
                    ret: np.ndarray | None = None
                    for rk in (f"ret_{idx}", f"returns_{idx}"):
                        if rk in files and zf[rk].shape == (tlen,):
                            ret = zf[rk].astype(np.float32, copy=False)
                            break
                    if ret is None:
                        for wk in (f"rew_{idx}", f"rewards_{idx}"):
                            if wk in files and zf[wk].shape == (tlen,):
                                ret = _discounted_returns(zf[wk].astype(np.float32, copy=False), critic_gamma)
                                break
                    if ret is None:
                        # Winning demonstration fallback: discounted PBRS+flag return (+11.5 terminal)
                        steps_to_go = np.arange(tlen - 1, -1, -1, dtype=np.float32)
                        ret = (11.5 * (critic_gamma ** steps_to_go)).astype(np.float32)

                    stage_idx = int(meta[0]) if len(meta) > 0 else idx
                    level_id = int(meta[1]) if len(meta) > 1 else stage_idx
                    helmet_id = int(meta[2]) if len(meta) > 2 else 0
                    is_proc = int(meta[3]) if len(meta) > 3 else 0
                    proc_id = int(meta[4]) if len(meta) > 4 else (-1 if not is_proc else stage_idx)

                    episodes.append(
                        EpisodeV4(
                            obs=obs,
                            act=act,
                            ret=ret,
                            stage_idx=stage_idx,
                            level_id=level_id,
                            helmet_id=helmet_id,
                            is_proc=is_proc,
                            proc_id=proc_id,
                        )
                    )
                idx += 1
    return episodes


def compute_episode_weights(episodes: list[EpisodeV4], real_sample_prob: float = -1.0) -> np.ndarray:
    """Inverse-stage-frequency episode weights across real and synthetic/proc stages."""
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


def sample_burnin_seq_batch(
    episodes: list[EpisodeV4],
    ep_weights: np.ndarray,
    batch_size: int,
    burn_in: int,
    seq_len: int,
    rng: np.random.Generator,
    mirror_prob: float = 0.5,
    ego_jitter_std: float = 0.015,
    pack_short: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Sample `(B, burn_in + seq_len)` chunks with real burn-in context and exact `done_mask` resets.

    - Returns `(obs_b, act_b, ret_b, loss_mask_b, done_mask_b)`:
      * `obs_b`: `(B, burn_in + seq_len, 1616)`
      * `act_b`: `(B, burn_in + seq_len)` (actions for the last `seq_len` steps used for CE loss)
      * `ret_b`: `(B, seq_len)` return targets aligned with the last `seq_len` steps
      * `loss_mask_b`: `(B, seq_len)` valid-step mask over the last `seq_len` steps
      * `done_mask_b`: `(B, burn_in + seq_len)` exact episode-boundary resets
    - When `s0 == 0`, the burn-in prefix is zero-padded with `done_mask[burn_in - 1] = 1.0`,
      guaranteeing exact zero GRU state at spawn while still training on spawn frames `0..15`.
    - When `s0 > 0`, up to `burn_in` genuine preceding episode frames warm up `hx` under `no_grad`.
    """
    total_len = burn_in + seq_len
    obs_b = np.zeros((batch_size, total_len, GEN_V3_OBS_DIM), dtype=np.float32)
    act_b = np.zeros((batch_size, total_len), dtype=np.int64)
    ret_b = np.zeros((batch_size, seq_len), dtype=np.float32)
    loss_mask_b = np.zeros((batch_size, seq_len), dtype=np.float32)
    done_mask_b = np.zeros((batch_size, total_len), dtype=np.float32)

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

            # Fill real burn-in prefix [0..burn_in-1] and pad with exact done reset if s0 < burn_in
            if burn_in > 0:
                avail = min(s0, burn_in)
                pad = burn_in - avail
                if avail > 0:
                    obs_b[i, pad:burn_in] = ep.obs[s0 - avail : s0]
                    act_b[i, pad:burn_in] = ep.act[s0 - avail : s0]
                if pad > 0:
                    done_mask_b[i, pad - 1] = 1.0

            obs_b[i, burn_in:total_len] = ep.obs[s0 : s0 + seq_len]
            act_b[i, burn_in:total_len] = ep.act[s0 : s0 + seq_len]
            ret_b[i] = ep.ret[s0 : s0 + seq_len]
            loss_mask_b[i] = 1.0
            if s0 + seq_len == n:
                done_mask_b[i, total_len - 1] = 1.0
        else:
            if burn_in > 0:
                done_mask_b[i, burn_in - 1] = 1.0
            pos = 0
            cur_ep = ep
            while pos < seq_len:
                rem = seq_len - pos
                cn = len(cur_ep.act)
                take = min(cn, rem)
                obs_b[i, burn_in + pos : burn_in + pos + take] = cur_ep.obs[:take]
                act_b[i, burn_in + pos : burn_in + pos + take] = cur_ep.act[:take]
                ret_b[i, pos : pos + take] = cur_ep.ret[:take]
                loss_mask_b[i, pos : pos + take] = 1.0
                if take == cn:
                    done_mask_b[i, burn_in + pos + take - 1] = 1.0
                pos += take
                if not pack_short or pos >= seq_len:
                    break
                next_i = int(rng.choice(len(episodes), p=ep_weights))
                cur_ep = episodes[next_i]

    # Mirror the ENTIRE (burn_in + seq_len) window consistently so burn-in matches train chirality
    if mirror_prob > 0.0:
        flip_mask = rng.random(batch_size) < mirror_prob
        if np.any(flip_mask):
            mir_o, mir_a = mirror_v3_batch(obs_b[flip_mask], act_b[flip_mask], skip_murder_wall=True)
            obs_b[flip_mask] = mir_o
            assert mir_a is not None
            act_b[flip_mask] = mir_a

    if ego_jitter_std > 0.0:
        apply_ego_jitter(obs_b, rng, ego_jitter_std)

    return obs_b, act_b, ret_b, loss_mask_b, done_mask_b


# --- Zero-leakage parallel evaluator for GeneralistV4Decoupled ---
_EVAL_SD: dict[str, torch.Tensor] | None = None
_EVAL_KW: dict[str, int] = {}
_EVAL_BENCH_DIR: str = "archives/generalist_bench"


def _eval_init_worker(sd: dict[str, torch.Tensor], kw: dict[str, int], bench_dir: str) -> None:
    global _EVAL_SD, _EVAL_KW, _EVAL_BENCH_DIR
    torch.set_num_threads(1)
    _EVAL_SD = sd
    _EVAL_KW = kw
    _EVAL_BENCH_DIR = bench_dir


def _eval_run_job(job: tuple[str, int, int, int]) -> dict[str, Any]:
    split, stage_idx, helmet_id, max_steps = job
    assert _EVAL_SD is not None
    policy = GeneralistV4Decoupled(**_EVAL_KW)
    policy.load_state_dict(_EVAL_SD)
    policy.eval()

    env = GeneralistV4KidEnv(
        bench_dir=_EVAL_BENCH_DIR,
        split=split,
        proc_pool_dir=None,
        proc_prob=0.0,
        frame_skip=4,
        max_steps=max_steps,
        stall_steps=220,
        sticky_prob=0.0,
        random_helmet_prob=0.0,
        start_jitter_max=0,
        frontier_prob=0.0,
        seed=3000 + stage_idx * 37,
    )
    obs, _ = env.reset(stage_idx=stage_idx, helmet_id=helmet_id, jitter_frames=0)
    hx_a = policy.initial_actor_state(1, torch.device("cpu"))
    with torch.no_grad():
        while True:
            x = torch.from_numpy(obs).view(1, 1, -1)
            logits, hx_a = policy.act_step(x, hx_a)
            act = int(logits[0, 0].argmax().item())
            obs, _, term, trunc, info = env.step(act)
            if term or trunc:
                break
    env.close()
    return {
        "split": split,
        "stage_idx": stage_idx,
        "tier": info["tier"],
        "won": bool(info["won"]),
        "died": bool(info["died"]),
        "warp_trap": bool(info["warp_trap"]),
        "bfs_progress": float(info["bfs_progress"]),
        "steps": int(info["steps"]),
    }


def _agg_eval(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {"n": 0, "win": 0.0, "bfs": 0.0, "died": 0.0}
    return {
        "n": len(rows),
        "win": round(float(np.mean([r["won"] for r in rows])), 4),
        "bfs": round(float(np.mean([r["bfs_progress"] for r in rows])), 4),
        "died": round(float(np.mean([r["died"] for r in rows])), 4),
    }


def evaluate_v4_policy(
    state_dict: dict[str, torch.Tensor],
    bench_dir: str,
    workers: int = 8,
    max_steps: int = 900,
    eval_unseen: bool = False,
) -> dict[str, Any]:
    """Evaluate `GeneralistV4Decoupled` on `split='train'` (and optionally log-only `split='unseen'`)."""
    manifest = json.loads((Path(bench_dir) / "manifest.json").read_text())
    n_train = len(manifest["train"])
    jobs: list[tuple[str, int, int, int]] = [("train", i, 0, max_steps) for i in range(n_train)]

    if eval_unseen:
        n_unseen = len(manifest.get("unseen", []))
        for i in range(n_unseen):
            jobs.append(("unseen", i, 0, max_steps))

    cpu_sd = {k: v.detach().cpu() for k, v in state_dict.items()}
    kw = infer_v4_model_kwargs(cpu_sd)

    t0 = time.perf_counter()
    ctx = mp.get_context("spawn")
    with ctx.Pool(
        processes=max(1, min(workers, len(jobs))),
        initializer=_eval_init_worker,
        initargs=(cpu_sd, kw, bench_dir),
    ) as pool:
        results = pool.map(_eval_run_job, jobs)
    elapsed = time.perf_counter() - t0

    train_c = [r for r in results if r["split"] == "train"]
    train_d = [r for r in train_c if r["tier"] != "gated"]
    out: dict[str, Any] = {
        "elapsed_s": round(elapsed, 2),
        "train_clean": _agg_eval(train_c),
        "train_direct": _agg_eval(train_d),
    }
    if eval_unseen:
        unseen_c = [r for r in results if r["split"] == "unseen"]
        unseen_d = [r for r in unseen_c if r["tier"] != "gated"]
        out["unseen_clean"] = _agg_eval(unseen_c)
        out["unseen_direct"] = _agg_eval(unseen_d)
    return out


def compute_train_selection_score(ev: dict[str, Any]) -> float:
    """Strictly train-only checkpoint selection score (ZERO unseen leakage)."""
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
    if requested == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("Requested --device cuda but CUDA is not available")
        return torch.device("cuda")
    if requested == "mps":
        if not torch.backends.mps.is_available():
            raise RuntimeError("Requested --device mps but MPS is not available")
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


@torch.no_grad()
def evaluate_val_loss(
    policy: GeneralistV4Decoupled,
    val_episodes: list[EpisodeV4],
    val_weights: np.ndarray,
    device: torch.device,
    batch_size: int,
    burn_in: int,
    seq_len: int,
    num_batches: int = 8,
    seed: int = 12345,
) -> dict[str, float]:
    if not val_episodes:
        return {}
    policy.eval()
    rng = np.random.default_rng(seed)
    tot_ce = 0.0
    tot_acc = 0.0
    for _ in range(num_batches):
        obs_b, act_b, _, mask_b, done_b = sample_burnin_seq_batch(
            val_episodes,
            val_weights,
            batch_size=min(batch_size, max(len(val_episodes), 1)),
            burn_in=burn_in,
            seq_len=seq_len,
            rng=rng,
            mirror_prob=0.0,
            ego_jitter_std=0.0,
            pack_short=True,
        )
        ot = torch.from_numpy(obs_b).to(device)
        at = torch.from_numpy(act_b[:, burn_in:]).to(device)
        mt = torch.from_numpy(mask_b).to(device)
        dt = torch.from_numpy(done_b).to(device)
        bsz = ot.shape[0]

        hx_a = policy.initial_actor_state(bsz, device)
        if burn_in > 0:
            _, hx_a = policy.act_step(ot[:, :burn_in], hx_a, done_mask=dt[:, :burn_in])
            keep = (1.0 - dt[:, burn_in - 1]).to(dtype=hx_a.dtype).view(1, bsz, 1)
            hx_a = hx_a * keep
        logits, _ = policy.act_step(ot[:, burn_in:], hx_a, done_mask=dt[:, burn_in:])
        denom = mt.sum().clamp_min(1.0)
        ce = F.cross_entropy(
            logits.float().reshape(-1, NUM_GEN_V3_ACTIONS),
            at.reshape(-1),
            reduction="none",
        ).reshape(bsz, seq_len)
        ce_loss = (ce * mt).sum() / denom
        acc = ((logits.argmax(-1) == at).float() * mt).sum() / denom
        tot_ce += float(ce_loss.item())
        tot_acc += float(acc.item())

    return {
        "val_ce": round(tot_ce / num_batches, 5),
        "val_acc": round(tot_acc / num_batches, 4),
    }


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Distil bare-Kid ExIt / v3/v4 datasets into GeneralistV4Decoupled with 16-step GRU burn-in."
    )
    ap.add_argument(
        "--datasets",
        nargs="+",
        default=["archives/exit_v4_h0/dataset.npz"],
        help="One or more v3/v4 dataset .npz paths (space and/or comma separated)",
    )
    ap.add_argument("--out-dir", required=True, help="Output directory for best.pt, latest.pt, metrics.json")
    ap.add_argument("--init-ckpt", default="", help="Optional v4 checkpoint path to warm-start from")
    ap.add_argument("--bench-dir", default="archives/generalist_bench")
    ap.add_argument("--steps", type=int, default=3000, help="Total gradient steps (ignored if --epochs > 0)")
    ap.add_argument("--epochs", type=int, default=0, help="If > 0, overrides --steps based on dataset frame count")
    ap.add_argument("--batch-size", type=int, default=48)
    ap.add_argument("--burn-in", type=int, default=16, help="Non-grad GRU burn-in prefix length")
    ap.add_argument("--seq-len", type=int, default=64, help="Trained sequence length after burn-in")
    ap.add_argument("--gru-dim", type=int, default=320)
    ap.add_argument("--lr", type=float, default=4e-4)
    ap.add_argument("--lr-min", type=float, default=2e-5)
    ap.add_argument("--weight-decay", type=float, default=3e-3)
    ap.add_argument("--label-smooth", type=float, default=0.05)
    ap.add_argument("--mirror-prob", type=float, default=0.5)
    ap.add_argument("--ego-jitter", type=float, default=0.015)
    ap.add_argument("--real-sample-prob", type=float, default=-1.0)
    ap.add_argument("--val-frac", type=float, default=0.0)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument(
        "--init-critic",
        action="store_true",
        help="Optionally pretrain the decoupled Critic trunk via HL-Gauss on episode returns",
    )
    ap.add_argument("--critic-gamma", type=float, default=0.997)
    ap.add_argument("--eval-every", type=int, default=600)
    ap.add_argument("--eval-workers", type=int, default=8)
    ap.add_argument("--no-eval", action="store_true", help="Skip live emulator evaluation (fast on Colab/smoke)")
    ap.add_argument(
        "--eval-unseen",
        action="store_true",
        help="Optional log-only unseen eval (OFF by default; NEVER used for checkpoint selection)",
    )
    ap.add_argument("--no-unseen-eval", action="store_true", help="Explicitly disable unseen eval (Colab safe)")
    ap.add_argument("--log-every", type=int, default=100)
    ap.add_argument("--device", choices=("auto", "cuda", "mps", "cpu"), default="auto")
    ap.add_argument("--no-amp", action="store_true", help="Disable CUDA bfloat16 autocast")
    ap.add_argument("--seed", type=int, default=42)
    return ap


def main() -> None:
    args = build_arg_parser().parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    dev = _select_device(args.device)
    use_amp = (dev.type == "cuda") and (not args.no_amp)
    eval_unseen = bool(args.eval_unseen) and (not args.no_unseen_eval)

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)

    dataset_paths = parse_dataset_paths(args.datasets)
    all_eps = load_v4_episodes(dataset_paths, critic_gamma=args.critic_gamma)
    if not all_eps:
        raise RuntimeError(f"Loaded 0 valid episodes from {dataset_paths}")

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
        f"{len(real_stages)} real + {len(proc_stages)} proc stages ({total_frames:,} frames) "
        f"on {dev} (amp={use_amp}) | steps={total_steps} burn_in={args.burn_in} seq={args.seq_len} "
        f"init_critic={args.init_critic}",
        flush=True,
    )

    policy = GeneralistV4Decoupled(num_actions=NUM_GEN_V3_ACTIONS, gru_dim=args.gru_dim).to(dev)
    if args.init_ckpt:
        init_path = Path(args.init_ckpt)
        if not init_path.exists():
            raise FileNotFoundError(f"--init-ckpt not found: {args.init_ckpt}")
        ck = torch.load(init_path, map_location="cpu", weights_only=False)
        sd_init = ck["model"] if isinstance(ck, dict) and "model" in ck else ck
        policy.load_state_dict(sd_init)
        print(f"Warm-started GeneralistV4Decoupled from {args.init_ckpt}", flush=True)

    # Strict decoupled optimizers: Actor never shares grads with Critic
    actor_opt = torch.optim.AdamW(
        policy.actor_parameters(include_aux=False),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    actor_sched = torch.optim.lr_scheduler.CosineAnnealingLR(actor_opt, T_max=total_steps, eta_min=args.lr_min)

    critic_opt: torch.optim.AdamW | None = None
    critic_sched: torch.optim.lr_scheduler.CosineAnnealingLR | None = None
    if args.init_critic:
        critic_opt = torch.optim.AdamW(
            policy.critic_parameters(),
            lr=args.lr,
            weight_decay=args.weight_decay,
        )
        critic_sched = torch.optim.lr_scheduler.CosineAnnealingLR(critic_opt, T_max=total_steps, eta_min=args.lr_min)

    metrics: dict[str, Any] = {
        "config": vars(args),
        "datasets": dataset_paths,
        "device": str(dev),
        "amp_bf16": use_amp,
        "total_steps": total_steps,
        "param_count": sum(p.numel() for p in policy.parameters()),
        "dataset_stats": {
            "total_episodes": len(all_eps),
            "train_episodes": len(train_eps),
            "val_episodes": len(val_eps),
            "real_train_stages": len(real_stages),
            "proc_stages": len(proc_stages),
            "train_frames": total_frames,
        },
        "selection_rule": "train_direct+train_clean (ZERO unseen leakage)" if not args.no_eval else "neg_ce (--no-eval)",
        "train_log": [],
        "eval_log": [],
        "best_step": 0,
        "best_select_score": None,
    }

    best_select_score = -float("inf")
    last_ce_loss = float("inf")
    last_vf_loss = 0.0
    t0 = time.perf_counter()

    for step in range(1, total_steps + 1):
        policy.train()
        obs_b, act_b, ret_b, mask_b, done_b = sample_burnin_seq_batch(
            train_eps,
            train_weights,
            batch_size=args.batch_size,
            burn_in=args.burn_in,
            seq_len=args.seq_len,
            rng=rng,
            mirror_prob=args.mirror_prob,
            ego_jitter_std=args.ego_jitter,
            pack_short=True,
        )

        ot = torch.from_numpy(obs_b).to(dev)
        at = torch.from_numpy(act_b[:, args.burn_in :]).to(dev)
        rt = torch.from_numpy(ret_b).to(dev)
        mt = torch.from_numpy(mask_b).to(dev)
        dt = torch.from_numpy(done_b).to(dev)
        bsz = ot.shape[0]
        denom = mt.sum().clamp_min(1.0)

        amp_ctx = (
            torch.amp.autocast("cuda", dtype=torch.bfloat16)
            if use_amp
            else contextlib.nullcontext()
        )

        # 1. Actor burn-in under no_grad -> CE loss strictly on last `seq_len` steps
        hx_a = policy.initial_actor_state(bsz, dev)
        if args.burn_in > 0:
            with torch.no_grad(), amp_ctx:
                _, hx_a = policy.act_step(ot[:, : args.burn_in], hx_a, done_mask=dt[:, : args.burn_in])
                keep = (1.0 - dt[:, args.burn_in - 1]).to(dtype=hx_a.dtype).view(1, bsz, 1)
                hx_a = (hx_a * keep).detach()

        with amp_ctx:
            logits, _ = policy.act_step(ot[:, args.burn_in :], hx_a, done_mask=dt[:, args.burn_in :])
            ce = F.cross_entropy(
                logits.float().reshape(-1, NUM_GEN_V3_ACTIONS),
                at.reshape(-1),
                reduction="none",
                label_smoothing=args.label_smooth,
            ).reshape(bsz, args.seq_len)
            ce_loss = (ce * mt).sum() / denom

        actor_opt.zero_grad(set_to_none=True)
        ce_loss.backward()
        nn.utils.clip_grad_norm_(policy.actor_parameters(include_aux=False), args.grad_clip)
        actor_opt.step()
        actor_sched.step()
        last_ce_loss = float(ce_loss.item())

        # 2. Optional independent Critic HL-Gauss initialisation on episode returns
        if critic_opt is not None and critic_sched is not None:
            hx_c = policy.initial_critic_state(bsz, dev)
            if args.burn_in > 0:
                with torch.no_grad(), amp_ctx:
                    _, _, hx_c = policy.critic_forward(ot[:, : args.burn_in], hx_c, done_mask=dt[:, : args.burn_in])
                    keep_c = (1.0 - dt[:, args.burn_in - 1]).to(dtype=hx_c.dtype).view(1, bsz, 1)
                    hx_c = (hx_c * keep_c).detach()
            with amp_ctx:
                _, v_logits, _ = policy.critic_forward(ot[:, args.burn_in :], hx_c, done_mask=dt[:, args.burn_in :])
                vf_per_step = policy.hl_gauss_loss(v_logits, rt, reduction="none")
                vf_loss = (vf_per_step * mt).sum() / denom
            critic_opt.zero_grad(set_to_none=True)
            vf_loss.backward()
            nn.utils.clip_grad_norm_(policy.critic_parameters(), args.grad_clip)
            critic_opt.step()
            critic_sched.step()
            last_vf_loss = float(vf_loss.item())

        if step == 1 or step % args.log_every == 0 or step == total_steps:
            with torch.no_grad():
                acc = float((((logits.argmax(-1) == at).float() * mt).sum() / denom).item())
            lr_now = float(actor_sched.get_last_lr()[0])
            elapsed = time.perf_counter() - t0
            row = {
                "step": step,
                "elapsed_s": round(elapsed, 2),
                "ce_loss": round(last_ce_loss, 5),
                "vf_loss": round(last_vf_loss, 5),
                "acc": round(acc, 4),
                "lr": lr_now,
            }
            metrics["train_log"].append(row)
            vf_str = f" vf={row['vf_loss']:.4f}" if args.init_critic else ""
            print(
                f"[v4-bc {step:4d}/{total_steps} | {elapsed:5.1f}s] "
                f"ce={row['ce_loss']:.4f}{vf_str} acc={acc*100:5.1f}% lr={lr_now:.1e}",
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
                args.burn_in,
                args.seq_len,
            )
            ev = evaluate_v4_policy(
                sd,
                bench_dir=args.bench_dir,
                workers=args.eval_workers,
                eval_unseen=eval_unseen,
            )
            select_score = compute_train_selection_score(ev)
            td = ev["train_direct"]
            tc = ev["train_clean"]
            un_msg = ""
            if eval_unseen and "unseen_direct" in ev:
                ud = ev["unseen_direct"]
                un_msg = f" || [LOG-ONLY] UN_DIR={ud['win']*100:5.1f}% ({ud['bfs']*100:4.1f}% bfs)"
            print(
                f"  === EVAL step={step} | train_sel={select_score:5.2f} (best={max(best_select_score, select_score):5.2f}) | "
                f"TR_DIR={td['win']*100:5.1f}% ({td['bfs']*100:4.1f}% bfs) | "
                f"TR_CLN={tc['win']*100:5.1f}% ({tc['bfs']*100:4.1f}% bfs){un_msg} ===",
                flush=True,
            )

            is_best = select_score > best_select_score
            if is_best:
                best_select_score = select_score
                metrics["best_step"] = step
                metrics["best_select_score"] = best_select_score

            payload = {
                "model": sd,
                "arch": "GeneralistV4Decoupled",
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
                print(f"  *** NEW BEST v4 GENERALIST (train_sel={best_select_score:.2f}) ***", flush=True)

            metrics["eval_log"].append(
                {
                    "step": step,
                    "select_score": select_score,
                    "is_best": is_best,
                    "val": val_stats,
                    "eval": ev,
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
            args.burn_in,
            args.seq_len,
        )
        select_score = -val_stats["val_ce"] if val_stats else -last_ce_loss
        metrics["best_step"] = total_steps
        metrics["best_select_score"] = round(select_score, 5)
        payload = {
            "model": sd,
            "arch": "GeneralistV4Decoupled",
            "step": total_steps,
            "obs_dim": GEN_V3_OBS_DIM,
            "num_actions": NUM_GEN_V3_ACTIONS,
            "gru_dim": args.gru_dim,
            "select_score": select_score,
            "best_select_score": select_score,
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


if __name__ == "__main__":
    main()

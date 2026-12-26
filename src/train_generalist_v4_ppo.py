"""Generalist v4 Decoupled PPO + PPG + DrAC + Burn-In SIL Trainer (CUDA & Apple MPS).

Trains `GeneralistV4Decoupled` on `GeneralistV4KidEnv` (`split="train"` + `archives/synth_wram_pool`)
using high-throughput parallel environments (`--num-envs 16..64`, `--rollout-steps 256`):
- Hard-decoupled Actor and Critic optimizers with zero shared trunk weights or gradient interference.
- 51-bin `HL-Gauss` symlog Critic head trained against GAE returns (`gamma=0.997, gae_lambda=0.95`).
- Policy update (`E_pi=2`, `ent 0.015 -> 0.004`, `lr 3e-4 -> 3e-5`): PPO clipped loss + online
  DrAC symmetric mirror-KL (`--drac-coef 0.10`) on non-murder-wall frames; ZERO frozen BC anchor.
- PPG Auxiliary Phase (`--ppg-every 32 --ppg-epochs 4 --beta-clone 1.0`): rolling CPU ring buffer
  of the last 32 rollouts `(obs, old_logits, returns, done_mask)` distilling value features into
  the Actor's `aux_v_head` while constraining `KL(old_pi || pi)` via `beta_clone=1.0`.
- PLR (`PLRSamplerV4`) combining Positive Value Loss (PVL) regret, win-deficit, and staleness.
- Fixed Burn-In SIL (`--seed-sil`, `--sil-every 8`): exact `n_real + proc_id` stage keying and
  16-step non-grad GRU burn-in before SIL cross-entropy on the last 64 steps.
- ZERO LEAKAGE: NEVER loads `split="unseen"` unless `--eval-unseen` is explicitly passed (and never
  when `--no-unseen-eval` is set for Colab runs). `best.pt` is selected strictly on `train_direct`.
"""
from __future__ import annotations

import os

os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
import contextlib
import json
import math
import multiprocessing as mp
import sys
import time
from collections import deque
from multiprocessing.connection import Connection
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.generalist_v3_obs import (
    GEN_V3_OBS_DIM,
    GRID_V3_FLAT,
    MIRROR_V3_ACTION_MAP,
    NUM_GEN_V3_ACTIONS,
    mirror_v3_batch,
)
from src.generalist_v4_env import GeneralistV4KidEnv
from src.generalist_v4_model import GeneralistV4Decoupled, infer_v4_model_kwargs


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


def _worker_loop(
    conn: Connection,
    bench_dir: str,
    proc_pool_dir: str | None,
    proc_prob: float,
    seed: int,
    max_steps: int,
    stall_steps: int,
    sticky_prob: float,
    random_helmet_prob: float,
    start_jitter_max: int,
    frontier_prob: float,
    include_flow: bool,
    gamma: float,
) -> None:
    os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
    os.environ["OMP_NUM_THREADS"] = "1"
    torch.set_num_threads(1)

    env = GeneralistV4KidEnv(
        bench_dir=bench_dir,
        split="train",
        proc_pool_dir=proc_pool_dir,
        proc_prob=proc_prob,
        frame_skip=4,
        max_steps=max_steps,
        stall_steps=stall_steps,
        sticky_prob=sticky_prob,
        random_helmet_prob=random_helmet_prob,
        start_jitter_max=start_jitter_max,
        frontier_prob=frontier_prob,
        include_flow_ch=include_flow,
        gamma=gamma,
        seed=seed,
    )
    real_probs: np.ndarray | None = None
    proc_probs: np.ndarray | None = None
    try:
        while True:
            cmd, payload = conn.recv()
            if cmd == "reset":
                obs, info = env.reset(stage_probs=real_probs, proc_probs=proc_probs)
                conn.send((obs, info))
            elif cmd == "set_probs":
                real_probs = payload["real"]
                proc_probs = payload["proc"]
                if payload.get("proc_prob") is not None and env.proc_pool is not None:
                    env.proc_prob = float(payload["proc_prob"])
                conn.send(True)
            elif cmd == "step":
                obs, rew, term, trunc, info = env.step(int(payload))
                if term or trunc:
                    final_obs = obs
                    ep_info = info
                    obs, reset_info = env.reset(stage_probs=real_probs, proc_probs=proc_probs)
                    conn.send((obs, rew, term, trunc, final_obs, ep_info, reset_info))
                else:
                    conn.send((obs, rew, False, False, None, None, None))
            elif cmd == "close":
                break
    finally:
        env.close()
        conn.close()


class VecGeneralistV4Env:
    """Multi-process vectorised wrapper around `GeneralistV4KidEnv` (`split='train'` + synthetic pool)."""

    def __init__(
        self,
        num_envs: int,
        bench_dir: str,
        proc_pool_dir: str | None,
        proc_prob: float,
        seed: int,
        max_steps: int,
        stall_steps: int,
        sticky_prob: float,
        random_helmet_prob: float,
        start_jitter_max: int,
        frontier_prob: float,
        include_flow: bool,
        gamma: float,
    ) -> None:
        self.num_envs = num_envs
        ctx = mp.get_context("spawn")
        self.parents: list[Connection] = []
        self.procs: list[mp.Process] = []
        for i in range(num_envs):
            parent, child = ctx.Pipe()
            p = ctx.Process(
                target=_worker_loop,
                args=(
                    child,
                    bench_dir,
                    proc_pool_dir,
                    proc_prob,
                    seed + i * 101,
                    max_steps,
                    stall_steps,
                    sticky_prob,
                    random_helmet_prob,
                    start_jitter_max,
                    frontier_prob,
                    include_flow,
                    gamma,
                ),
                daemon=True,
            )
            p.start()
            child.close()
            self.parents.append(parent)
            self.procs.append(p)

    def reset(self) -> tuple[np.ndarray, list[dict[str, Any]]]:
        for c in self.parents:
            c.send(("reset", None))
        obs_l, info_l = [], []
        for c in self.parents:
            o, inf = c.recv()
            obs_l.append(o)
            info_l.append(inf)
        return np.stack(obs_l, axis=0), info_l

    def set_probs(
        self,
        real_probs: np.ndarray | None,
        proc_probs: np.ndarray | None,
        proc_prob: float | None = None,
    ) -> None:
        payload = {"real": real_probs, "proc": proc_probs, "proc_prob": proc_prob}
        for c in self.parents:
            c.send(("set_probs", payload))
        for c in self.parents:
            c.recv()

    def step(
        self,
        actions: np.ndarray,
    ) -> tuple[
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        list[np.ndarray | None],
        list[dict[str, Any] | None],
        list[dict[str, Any] | None],
    ]:
        for c, a in zip(self.parents, actions):
            c.send(("step", int(a)))
        obs_l = []
        rews = np.zeros(self.num_envs, dtype=np.float32)
        terms = np.zeros(self.num_envs, dtype=np.bool_)
        truncs = np.zeros(self.num_envs, dtype=np.bool_)
        final_obs: list[np.ndarray | None] = [None] * self.num_envs
        ep_infos: list[dict[str, Any] | None] = [None] * self.num_envs
        reset_infos: list[dict[str, Any] | None] = [None] * self.num_envs
        for i, c in enumerate(self.parents):
            o, r, tm, tr, fo, ei, ri = c.recv()
            obs_l.append(o)
            rews[i] = r
            terms[i] = tm
            truncs[i] = tr
            final_obs[i] = fo
            ep_infos[i] = ei
            reset_infos[i] = ri
        return np.stack(obs_l, axis=0), rews, terms, truncs, final_obs, ep_infos, reset_infos

    def close(self) -> None:
        for c in self.parents:
            try:
                c.send(("close", None))
            except Exception:
                pass
        for p in self.procs:
            p.join(timeout=5.0)
            if p.is_alive():
                p.terminate()


class PLRSamplerV4:
    """Prioritised Level Replay combining Positive Value Loss (PVL) regret, win-deficit, and staleness."""

    def __init__(
        self,
        real_tiers: list[str],
        num_proc: int,
        beta: float = 1.0,
        staleness_real: float = 0.15,
        staleness_proc: float = 0.20,
    ) -> None:
        self.num_real = len(real_tiers)
        self.num_proc = num_proc
        self.total = self.num_real + self.num_proc
        self.beta = beta
        self.staleness_real = staleness_real
        self.staleness_proc = staleness_proc

        self.real_base = np.array(
            [0.55 if t == "gated" else 1.0 for t in real_tiers],
            dtype=np.float64,
        )
        self.win_ema = np.zeros(self.total, dtype=np.float64)
        self.bfs_ema = np.full(self.total, 0.25, dtype=np.float64)
        self.pvl_ema = np.full(self.total, 0.25, dtype=np.float64)
        self.last_seen = np.zeros(self.total, dtype=np.int64)
        self.plays = np.zeros(self.total, dtype=np.int64)

    def update_pvl(self, stage_ids: np.ndarray, pos_adv: np.ndarray, upd: int) -> None:
        """Update per-stage Positive Value Loss regret `mean(max(0, GAE))`."""
        flat_s = stage_ids.reshape(-1)
        flat_p = pos_adv.reshape(-1)
        valid = (flat_s >= 0) & (flat_s < self.total)
        if not np.any(valid):
            return
        s_v = flat_s[valid]
        p_v = flat_p[valid]
        uniq, inv = np.unique(s_v, return_inverse=True)
        counts = np.bincount(inv)
        sums = np.bincount(inv, weights=p_v)
        means = sums / np.maximum(counts, 1)
        for s_idx, m_pvl in zip(uniq.tolist(), means.tolist()):
            self.pvl_ema[s_idx] = 0.85 * self.pvl_ema[s_idx] + 0.15 * float(m_pvl)
            self.last_seen[s_idx] = upd

    def update_episode(
        self,
        stage_idx: int,
        won: bool,
        bfs_prog: float,
        from_frontier: bool,
        upd: int,
    ) -> None:
        if not (0 <= stage_idx < self.total):
            return
        self.last_seen[stage_idx] = upd
        self.plays[stage_idx] += 1
        if not from_frontier:
            w = 1.0 if won else 0.0
            self.win_ema[stage_idx] = 0.85 * self.win_ema[stage_idx] + 0.15 * w
            self.bfs_ema[stage_idx] = 0.85 * self.bfs_ema[stage_idx] + 0.15 * float(bfs_prog)

    def _pool_probs(
        self,
        sl: slice,
        base_w: np.ndarray,
        staleness_coef: float,
        upd: int,
    ) -> np.ndarray:
        win_e = self.win_ema[sl]
        bfs_e = self.bfs_ema[sl]
        pvl_e = self.pvl_ema[sl]
        last_s = self.last_seen[sl]
        plays = self.plays[sl]

        win_deficit = 1.0 - 0.78 * win_e
        pvl_mean = max(float(np.mean(pvl_e)), 1e-4)
        pvl_norm = np.clip(pvl_e / pvl_mean, 0.35, 2.5)
        learnable = 0.70 + 0.60 * np.clip(bfs_e, 0.05, 0.95)
        raw_score = base_w * win_deficit * (0.55 + 0.45 * pvl_norm) * learnable
        raw_score = np.maximum(raw_score, 1e-6) ** self.beta
        p_score = raw_score / raw_score.sum()

        stale = np.maximum(1, upd - last_s).astype(np.float64)
        stale = np.where(plays == 0, stale * 1.5, stale)
        p_stale = stale / stale.sum()

        p = (1.0 - staleness_coef) * p_score + staleness_coef * p_stale
        p = np.maximum(p, 1e-9)
        return p / p.sum()

    def compute_probs(self, upd: int) -> tuple[np.ndarray, np.ndarray | None]:
        real_p = self._pool_probs(
            slice(0, self.num_real),
            self.real_base,
            self.staleness_real,
            upd,
        )
        proc_p: np.ndarray | None = None
        if self.num_proc > 0:
            proc_p = self._pool_probs(
                slice(self.num_real, self.total),
                np.ones(self.num_proc, dtype=np.float64),
                self.staleness_proc,
                upd,
            )
        return real_p, proc_p


class PPGRingBuffer:
    """Rolling CPU ring buffer holding the last `max_rollouts` chunks for PPG auxiliary distillation."""

    def __init__(self, max_rollouts: int = 32) -> None:
        self.max_rollouts = max(1, int(max_rollouts))
        self.entries: deque[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = deque(
            maxlen=self.max_rollouts
        )

    def add_rollout(
        self,
        obs_chunks: np.ndarray,
        old_logits_chunks: np.ndarray,
        ret_chunks: np.ndarray,
        done_chunks: np.ndarray,
        hx_init_chunks: np.ndarray,
    ) -> None:
        # Store obs in float16 on CPU to halve host RAM at 64-env x 32-rollout scale
        self.entries.append(
            (
                obs_chunks.astype(np.float16, copy=True),
                old_logits_chunks.astype(np.float32, copy=True),
                ret_chunks.astype(np.float32, copy=True),
                done_chunks.astype(np.float32, copy=True),
                hx_init_chunks.astype(np.float32, copy=True),
            )
        )

    def __len__(self) -> int:
        return len(self.entries)

    def concat(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        obs_all = np.concatenate([e[0] for e in self.entries], axis=0)
        logits_all = np.concatenate([e[1] for e in self.entries], axis=0)
        ret_all = np.concatenate([e[2] for e in self.entries], axis=0)
        done_all = np.concatenate([e[3] for e in self.entries], axis=0)
        hx_all = np.concatenate([e[4] for e in self.entries], axis=0)
        return obs_all, logits_all, ret_all, done_all, hx_all


class WinSILBufferV4:
    """Self-Imitation buffer with fixed `(is_proc, stage_key)` keying and 16-step GRU burn-in."""

    def __init__(
        self,
        num_real_stages: int,
        max_per_stage: int = 4,
        burn_in: int = 16,
        seq_len: int = 64,
        max_total_eps: int = 2000,
    ) -> None:
        self.num_real_stages = num_real_stages
        self.max_per_stage = max_per_stage
        self.burn_in = burn_in
        self.seq_len = seq_len
        self.max_total_eps = max_total_eps
        self.by_stage: dict[int, list[tuple[np.ndarray, np.ndarray]]] = {}

    def add_episode(self, stage_key: int, obs_seq: list[np.ndarray] | np.ndarray, act_seq: list[int] | np.ndarray) -> None:
        if len(obs_seq) < 16 or len(obs_seq) != len(act_seq):
            return
        obs_arr = np.asarray(obs_seq, dtype=np.float32)
        if obs_arr.ndim != 2 or obs_arr.shape[1] != GEN_V3_OBS_DIM:
            return
        act_arr = np.asarray(act_seq, dtype=np.int64)
        buf = self.by_stage.setdefault(int(stage_key), [])
        buf.append((obs_arr, act_arr))
        if len(buf) > self.max_per_stage:
            buf.pop(0)
        self._enforce_cap()

    def _enforce_cap(self) -> None:
        total = self.total_eps
        if total <= self.max_total_eps:
            return
        for st in list(self.by_stage.keys()):
            buf = self.by_stage[st]
            while len(buf) > 1 and total > self.max_total_eps:
                buf.pop(0)
                total -= 1
            if total <= self.max_total_eps:
                break

    @property
    def num_stages(self) -> int:
        return len(self.by_stage)

    @property
    def num_real_solved(self) -> int:
        return sum(1 for k in self.by_stage if k < self.num_real_stages)

    @property
    def num_proc_solved(self) -> int:
        return sum(1 for k in self.by_stage if k >= self.num_real_stages)

    @property
    def total_eps(self) -> int:
        return sum(len(v) for v in self.by_stage.values())

    def sample_batch(
        self,
        batch_size: int,
        rng: np.random.Generator,
        mirror_prob: float = 0.5,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
        """Sample `(obs_b, act_b, mask_b, done_b)` of total length `burn_in + seq_len`."""
        if not self.by_stage:
            return None
        real_keys = [k for k in self.by_stage if k < self.num_real_stages]
        proc_keys = [k for k in self.by_stage if k >= self.num_real_stages]

        total_len = self.burn_in + self.seq_len
        obs_b = np.zeros((batch_size, total_len, GEN_V3_OBS_DIM), dtype=np.float32)
        act_b = np.zeros((batch_size, total_len), dtype=np.int64)
        mask_b = np.zeros((batch_size, self.seq_len), dtype=np.float32)
        done_b = np.zeros((batch_size, total_len), dtype=np.float32)

        for i in range(batch_size):
            if real_keys and proc_keys:
                pool = real_keys if rng.random() < 0.5 else proc_keys
            elif real_keys:
                pool = real_keys
            else:
                pool = proc_keys
            st = pool[int(rng.integers(0, len(pool)))]
            eps = self.by_stage[st]
            o_arr, a_arr = eps[int(rng.integers(0, len(eps)))]
            n = len(a_arr)
            if n >= self.seq_len:
                r = rng.random()
                if r < 0.25:
                    s0 = 0
                elif r < 0.50:
                    s0 = n - self.seq_len
                else:
                    s0 = int(rng.integers(0, n - self.seq_len + 1))

                if self.burn_in > 0:
                    avail = min(s0, self.burn_in)
                    pad = self.burn_in - avail
                    if avail > 0:
                        obs_b[i, pad : self.burn_in] = o_arr[s0 - avail : s0]
                        act_b[i, pad : self.burn_in] = a_arr[s0 - avail : s0]
                    if pad > 0:
                        done_b[i, pad - 1] = 1.0

                obs_b[i, self.burn_in : total_len] = o_arr[s0 : s0 + self.seq_len]
                act_b[i, self.burn_in : total_len] = a_arr[s0 : s0 + self.seq_len]
                mask_b[i] = 1.0
                if s0 + self.seq_len == n:
                    done_b[i, total_len - 1] = 1.0
            else:
                if self.burn_in > 0:
                    done_b[i, self.burn_in - 1] = 1.0
                obs_b[i, self.burn_in : self.burn_in + n] = o_arr
                act_b[i, self.burn_in : self.burn_in + n] = a_arr
                mask_b[i, :n] = 1.0
                done_b[i, self.burn_in + n - 1] = 1.0

        if mirror_prob > 0.0:
            flip_mask = rng.random(batch_size) < mirror_prob
            if np.any(flip_mask):
                m_obs, m_act = mirror_v3_batch(obs_b[flip_mask], act_b[flip_mask], skip_murder_wall=True)
                obs_b[flip_mask] = m_obs
                assert m_act is not None
                act_b[flip_mask] = m_act

        return obs_b, act_b, mask_b, done_b


# --- Parallel train-only (and optional log-only unseen) evaluator for GeneralistV4Decoupled ---
_EV_SD: dict[str, torch.Tensor] | None = None
_EV_KW: dict[str, int] = {}
_EV_BENCH: str = "archives/generalist_bench"
_EV_FLOW: bool = True


def _ev_init_worker(sd: dict[str, torch.Tensor], kw: dict[str, int], bench_dir: str, include_flow: bool) -> None:
    global _EV_SD, _EV_KW, _EV_BENCH, _EV_FLOW
    torch.set_num_threads(1)
    _EV_SD = sd
    _EV_KW = kw
    _EV_BENCH = bench_dir
    _EV_FLOW = include_flow


def _ev_run_job(job: tuple[str, int, int]) -> dict[str, Any]:
    split, stage_idx, max_steps = job
    assert _EV_SD is not None
    policy = GeneralistV4Decoupled(**_EV_KW)
    policy.load_state_dict(_EV_SD)
    policy.eval()

    env = GeneralistV4KidEnv(
        bench_dir=_EV_BENCH,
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
        include_flow_ch=_EV_FLOW,
        seed=4000 + stage_idx * 37,
    )
    obs, _ = env.reset(stage_idx=stage_idx, helmet_id=0, jitter_frames=0)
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


def evaluate_v4_train_only(
    state_dict: dict[str, torch.Tensor],
    bench_dir: str,
    workers: int = 8,
    max_steps: int = 900,
    include_flow: bool = True,
    eval_unseen: bool = False,
) -> dict[str, Any]:
    """Evaluate `GeneralistV4Decoupled` strictly on `split='train'` (plus log-only unseen if requested)."""
    manifest = json.loads((Path(bench_dir) / "manifest.json").read_text())
    n_train = len(manifest["train"])
    jobs: list[tuple[str, int, int]] = [("train", i, max_steps) for i in range(n_train)]
    if eval_unseen:
        n_unseen = len(manifest.get("unseen", []))
        for i in range(n_unseen):
            jobs.append(("unseen", i, max_steps))

    cpu_sd = {k: v.detach().cpu() for k, v in state_dict.items()}
    kw = infer_v4_model_kwargs(cpu_sd)

    t0 = time.perf_counter()
    ctx = mp.get_context("spawn")
    with ctx.Pool(
        processes=max(1, min(workers, len(jobs))),
        initializer=_ev_init_worker,
        initargs=(cpu_sd, kw, bench_dir, include_flow),
    ) as pool:
        results = pool.map(_ev_run_job, jobs)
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


def compute_train_select_score(ev: dict[str, Any]) -> float:
    """Strict train-only checkpoint selection metric (ZERO unseen leakage)."""
    td = ev["train_direct"]
    return round(100.0 * float(td["win"]) + 25.0 * float(td["bfs"]), 4)


def compute_drac_mirror_kl(
    policy: GeneralistV4Decoupled,
    obs_mb: torch.Tensor,
    logits_orig: torch.Tensor,
    hx_a_mb: torch.Tensor,
    done_mb: torch.Tensor,
    action_perm: torch.Tensor,
) -> torch.Tensor:
    """Symmetric online DrAC mirror-KL on non-murder-wall frames (`ego[..., 36] < 0.5`)."""
    non_mw = obs_mb[:, :, GRID_V3_FLAT + 36] < 0.5
    if not bool(non_mw.any().item()):
        return logits_orig.new_zeros(())

    obs_mir, _ = mirror_v3_batch(obs_mb, None, skip_murder_wall=True)
    logits_mir, _ = policy.actor_forward(obs_mir, hx_a_mb.detach(), done_mask=done_mb, return_aux_v=False)
    logits_mir_unflipped = logits_mir[..., action_perm]

    logp_o = F.log_softmax(logits_orig.float(), dim=-1)
    p_o = logp_o.exp()
    logp_m = F.log_softmax(logits_mir_unflipped.float(), dim=-1)
    p_m = logp_m.exp()

    kl_fwd = (p_o.detach() * (logp_o.detach() - logp_m)).sum(dim=-1)
    kl_rev = (p_m.detach() * (logp_m.detach() - logp_o)).sum(dim=-1)
    sym_kl = 0.5 * (kl_fwd + kl_rev)
    mask = non_mw.float()
    return (sym_kl * mask).sum() / mask.sum().clamp_min(1.0)


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Generalist v4 Decoupled PPO + PPG + DrAC + Burn-In SIL Trainer (CUDA & MPS)"
    )
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--init-ckpt", default="", help="Optional distilled GeneralistV4Decoupled checkpoint")
    ap.add_argument("--bench-dir", default="archives/generalist_bench")
    ap.add_argument("--proc-pool-dir", default="archives/synth_wram_pool")
    ap.add_argument("--proc-prob", type=float, default=0.70)
    ap.add_argument("--total-steps", type=int, default=50_000_000)
    ap.add_argument("--num-envs", type=int, default=16)
    ap.add_argument("--rollout-steps", "--rollout-len", dest="rollout_steps", type=int, default=256)
    ap.add_argument("--seq-len", type=int, default=64)
    ap.add_argument("--gru-dim", type=int, default=320)
    ap.add_argument("--epochs", type=int, default=2, help="PPO policy epochs E_pi")
    ap.add_argument("--minibatches", type=int, default=8)
    ap.add_argument("--torch-threads", type=int, default=2)
    ap.add_argument("--lr", type=float, default=3.0e-4)
    ap.add_argument("--lr-min", type=float, default=3.0e-5)
    ap.add_argument("--critic-lr", type=float, default=0.0, help="Optional separate critic LR (0 = match --lr)")
    ap.add_argument("--weight-decay", type=float, default=1.0e-4)
    ap.add_argument("--gamma", type=float, default=0.997)
    ap.add_argument("--gae-lambda", type=float, default=0.95)
    ap.add_argument("--ent-start", type=float, default=0.015)
    ap.add_argument("--ent-end", type=float, default=0.004)
    ap.add_argument("--clip-eps", type=float, default=0.20)
    ap.add_argument("--grad-clip", type=float, default=0.50)
    ap.add_argument("--target-kl", type=float, default=0.03)
    ap.add_argument("--critic-warmup", type=int, default=12, help="Critic-only warmup updates when --init-ckpt is set")
    ap.add_argument("--drac-coef", type=float, default=0.10, help="Online symmetric mirror-KL DrAC weight")
    ap.add_argument("--ppg-every", type=int, default=32, help="Run PPG auxiliary phase every N updates (0=disable)")
    ap.add_argument("--ppg-epochs", type=int, default=4, help="PPG auxiliary phase epochs")
    ap.add_argument("--beta-clone", type=float, default=1.0, help="PPG policy cloning KL weight")
    ap.add_argument("--ppg-mb-size", type=int, default=32, help="Chunks per PPG auxiliary minibatch")
    ap.add_argument("--sil-every", type=int, default=8, help="Run fixed burn-in SIL every N updates (0=disable)")
    ap.add_argument("--sil-burn-in", type=int, default=16, help="Non-grad GRU burn-in length for SIL")
    ap.add_argument("--sil-kl", type=float, default=1.0, help="On-policy KL guard weight during SIL")
    ap.add_argument("--sil-mirror-prob", type=float, default=0.5)
    ap.add_argument("--no-sil-mirror", action="store_true")
    ap.add_argument("--seed-sil", nargs="*", default=[], help="Optional v3/v4 win .npz files to pre-seed SIL")
    ap.add_argument("--frontier-prob", type=float, default=0.0)
    ap.add_argument("--sticky-prob", type=float, default=0.02)
    ap.add_argument("--random-helmet-prob", type=float, default=0.0)
    ap.add_argument("--max-ep-steps", type=int, default=1000)
    ap.add_argument("--stall-steps", type=int, default=180)
    ap.add_argument("--plr-beta", type=float, default=1.0)
    ap.add_argument("--eval-every", type=int, default=40)
    ap.add_argument("--save-every", type=int, default=40)
    ap.add_argument("--eval-workers", type=int, default=8)
    ap.add_argument("--no-eval", action="store_true")
    ap.add_argument(
        "--eval-unseen",
        action="store_true",
        help="Optional log-only unseen eval (OFF by default; NEVER used for selection)",
    )
    ap.add_argument("--no-unseen-eval", action="store_true", help="Explicitly disable unseen eval (Colab safe)")
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "mps", "cpu"])
    ap.add_argument("--no-amp", action="store_true", help="Disable CUDA bfloat16 autocast")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--no-flow", action="store_true")
    return ap


def main() -> None:
    args = build_arg_parser().parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "train_log.jsonl"

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.set_num_threads(args.torch_threads)

    upd_dev = _select_device(args.device)
    use_amp = (upd_dev.type == "cuda") and (not args.no_amp)
    # On CUDA, keep rollout policy directly on GPU for fast batched inference; on MPS/CPU use CPU
    roll_dev = upd_dev if upd_dev.type == "cuda" else torch.device("cpu")
    eval_unseen = bool(args.eval_unseen) and (not args.no_unseen_eval)

    if args.rollout_steps % args.seq_len != 0:
        raise ValueError(f"--rollout-steps ({args.rollout_steps}) must be divisible by --seq-len ({args.seq_len})")

    manifest = json.loads((Path(args.bench_dir) / "manifest.json").read_text())
    train_stages = manifest["train"]
    n_real = len(train_stages)
    real_tiers = [str(s["tier"]) for s in train_stages]

    proc_pool_dir: str | None = None
    n_proc = 0
    if args.proc_pool_dir and args.proc_prob > 0.0:
        pp = Path(args.proc_pool_dir)
        if not (pp / "manifest.json").exists():
            raise FileNotFoundError(f"Synthetic/proc WRAM pool manifest not found at {pp / 'manifest.json'}")
        proc_manifest = json.loads((pp / "manifest.json").read_text())
        if proc_manifest.get("source_split") != "train":
            raise AssertionError(f"ZERO LEAKAGE VIOLATION: pool source_split={proc_manifest.get('source_split')!r}")
        n_proc = len(proc_manifest["levels"])
        proc_pool_dir = str(pp)
    proc_prob = float(args.proc_prob) if proc_pool_dir is not None else 0.0

    model_kwargs: dict[str, int] = {"gru_dim": args.gru_dim}
    init_sd: dict[str, torch.Tensor] | None = None
    best_train_score = -1.0
    if args.init_ckpt:
        ck = torch.load(args.init_ckpt, map_location="cpu", weights_only=False)
        init_sd = ck["model"] if isinstance(ck, dict) and "model" in ck else ck
        model_kwargs.update(infer_v4_model_kwargs(init_sd))
        if isinstance(ck, dict) and "best_train_score" in ck:
            best_train_score = float(ck["best_train_score"])

    policy = GeneralistV4Decoupled(**model_kwargs).to(upd_dev)
    if init_sd is not None:
        policy.load_state_dict(init_sd)
        print(f"Loaded initial v4 weights from {args.init_ckpt} (best_train_score={best_train_score:.2f})", flush=True)

    if roll_dev == upd_dev:
        roll_policy = policy
    else:
        roll_policy = GeneralistV4Decoupled(**model_kwargs).to(roll_dev)
        roll_policy.load_state_dict({k: v.detach().cpu() for k, v in policy.state_dict().items()})
        roll_policy.eval()

    effective_warmup = args.critic_warmup if args.init_ckpt else 0
    base_critic_lr = args.critic_lr if args.critic_lr > 0.0 else args.lr

    # Strict hard-decoupled Actor & Critic optimizers
    actor_opt = torch.optim.AdamW(
        policy.actor_parameters(include_aux=True),
        lr=args.lr,
        eps=1e-5,
        weight_decay=args.weight_decay,
    )
    critic_opt = torch.optim.AdamW(
        policy.critic_parameters(),
        lr=base_critic_lr,
        eps=1e-5,
        weight_decay=args.weight_decay,
    )

    action_perm_t = torch.tensor(MIRROR_V3_ACTION_MAP.tolist(), dtype=torch.long, device=upd_dev)

    batch_size = args.num_envs * args.rollout_steps
    total_updates = max(1, args.total_steps // batch_size)
    n_chunks_per_env = args.rollout_steps // args.seq_len

    plr = PLRSamplerV4(real_tiers=real_tiers, num_proc=n_proc, beta=args.plr_beta)
    real_probs, proc_probs = plr.compute_probs(upd=1)

    vec = VecGeneralistV4Env(
        num_envs=args.num_envs,
        bench_dir=args.bench_dir,
        proc_pool_dir=proc_pool_dir,
        proc_prob=proc_prob,
        seed=args.seed,
        max_steps=args.max_ep_steps,
        stall_steps=args.stall_steps,
        sticky_prob=args.sticky_prob,
        random_helmet_prob=args.random_helmet_prob,
        start_jitter_max=8,
        frontier_prob=args.frontier_prob,
        include_flow=not args.no_flow,
        gamma=args.gamma,
    )
    vec.set_probs(real_probs, proc_probs, proc_prob=proc_prob)
    obs_np, init_infos = vec.reset()
    cur_stage_idx = np.array([int(inf["stage_idx"]) for inf in init_infos], dtype=np.int32)
    hx_roll = roll_policy.initial_state(args.num_envs, roll_dev)

    ep_obs_buf: list[list[np.ndarray]] = [[] for _ in range(args.num_envs)]
    ep_act_buf: list[list[int]] = [[] for _ in range(args.num_envs)]
    sil_buf = WinSILBufferV4(
        num_real_stages=n_real,
        max_per_stage=4,
        burn_in=args.sil_burn_in,
        seq_len=args.seq_len,
    )
    sil_rng = np.random.default_rng(args.seed + 777)
    sil_mirror_prob = 0.0 if args.no_sil_mirror else args.sil_mirror_prob

    # Fixed seed-SIL loading: key proc/synth episodes as `n_real + proc_id` (fixes v3 Defect 5 collision!)
    for dp in args.seed_sil:
        if dp and Path(dp).exists():
            with np.load(dp) as zf:
                k = 0
                while f"obs_{k}" in zf.files:
                    o_a = zf[f"obs_{k}"].astype(np.float32)
                    a_a = zf[f"act_{k}"].astype(np.int64)
                    m_a = zf[f"meta_{k}"].astype(np.int32) if f"meta_{k}" in zf.files else np.zeros(5, dtype=np.int32)
                    if o_a.ndim == 2 and o_a.shape[1] == GEN_V3_OBS_DIM:
                        is_proc_flag = int(m_a[3]) if len(m_a) > 3 else 0
                        if is_proc_flag == 1:
                            pid = int(m_a[4]) if (len(m_a) > 4 and int(m_a[4]) >= 0) else int(m_a[0])
                            stage_key = n_real + pid
                        else:
                            stage_key = int(m_a[0])
                        sil_buf.add_episode(stage_key, o_a, a_a)
                    k += 1
    if sil_buf.total_eps > 0:
        print(
            f"Pre-seeded SIL buffer with {sil_buf.total_eps} wins across {sil_buf.num_stages} stages "
            f"({sil_buf.num_real_solved}r/{sil_buf.num_proc_solved}p)",
            flush=True,
        )

    ppg_buf = PPGRingBuffer(max_rollouts=max(1, args.ppg_every))

    # Rollout buffers
    b_obs = np.zeros((args.rollout_steps, args.num_envs, GEN_V3_OBS_DIM), dtype=np.float32)
    b_act = np.zeros((args.rollout_steps, args.num_envs), dtype=np.int64)
    b_logits = np.zeros((args.rollout_steps, args.num_envs, NUM_GEN_V3_ACTIONS), dtype=np.float32)
    b_logp = np.zeros((args.rollout_steps, args.num_envs), dtype=np.float32)
    b_val = np.zeros((args.rollout_steps, args.num_envs), dtype=np.float32)
    b_rew = np.zeros((args.rollout_steps, args.num_envs), dtype=np.float32)
    b_done = np.zeros((args.rollout_steps, args.num_envs), dtype=np.float32)
    b_boot = np.zeros((args.rollout_steps, args.num_envs), dtype=np.float32)
    b_stage = np.zeros((args.rollout_steps, args.num_envs), dtype=np.int32)
    b_hx_init = np.zeros((n_chunks_per_env, 2, args.num_envs, policy.gru_dim), dtype=np.float32)

    recent_tr_wins: list[float] = []
    recent_tr_bfs: list[float] = []
    recent_proc_wins: list[float] = []
    recent_proc_bfs: list[float] = []

    t_start = time.perf_counter()
    print(
        f"Starting GeneralistV4Decoupled PPO+PPG: {total_updates} updates ({total_updates * batch_size:,} steps), "
        f"params={sum(p.numel() for p in policy.parameters()):,}, envs={args.num_envs}, "
        f"rollout={args.rollout_steps}, seq={args.seq_len}, upd_dev={upd_dev} (amp={use_amp}), "
        f"real={n_real}, proc={n_proc} (proc_prob={proc_prob:.2f}), warmup={effective_warmup}, "
        f"drac={args.drac_coef:.2f}, ppg_every={args.ppg_every}, sil_every={args.sil_every}",
        flush=True,
    )

    try:
        for upd in range(1, total_updates + 1):
            frac = (upd - 1) / max(1, total_updates - 1)
            lr_actor = args.lr_min + 0.5 * (args.lr - args.lr_min) * (1.0 + math.cos(math.pi * frac))
            lr_critic = args.lr_min + 0.5 * (base_critic_lr - args.lr_min) * (1.0 + math.cos(math.pi * frac))
            ent_coef = args.ent_start + (args.ent_end - args.ent_start) * frac
            in_warmup = upd <= effective_warmup

            for pg in actor_opt.param_groups:
                pg["lr"] = lr_actor
            for pg in critic_opt.param_groups:
                pg["lr"] = lr_critic

            if roll_policy is not policy:
                roll_policy.load_state_dict({k: v.detach().cpu() for k, v in policy.state_dict().items()})
            roll_policy.eval()

            amp_roll_ctx = (
                torch.amp.autocast("cuda", dtype=torch.bfloat16)
                if (use_amp and roll_dev.type == "cuda")
                else contextlib.nullcontext()
            )
            amp_upd_ctx = (
                torch.amp.autocast("cuda", dtype=torch.bfloat16)
                if use_amp
                else contextlib.nullcontext()
            )

            t_r0 = time.perf_counter()
            with torch.no_grad():
                for t in range(args.rollout_steps):
                    if t % args.seq_len == 0:
                        b_hx_init[t // args.seq_len] = hx_roll.detach().cpu().numpy()
                    b_obs[t] = obs_np
                    b_stage[t] = cur_stage_idx

                    x_t = torch.from_numpy(obs_np).to(roll_dev).unsqueeze(1)
                    with amp_roll_ctx:
                        logits, val, hx_next = roll_policy(x_t, hx_roll)
                    logits_f = logits[:, 0].float()
                    dist = torch.distributions.Categorical(logits=logits_f)
                    act = dist.sample()
                    logp = dist.log_prob(act)

                    act_np = act.cpu().numpy()
                    b_act[t] = act_np
                    b_logits[t] = logits_f.cpu().numpy()
                    b_logp[t] = logp.cpu().numpy()
                    b_val[t] = val[:, 0].float().cpu().numpy()

                    for i in range(args.num_envs):
                        ep_obs_buf[i].append(obs_np[i].copy())
                        ep_act_buf[i].append(int(act_np[i]))

                    next_obs, rew, term, trunc, final_obs, ep_infos, reset_infos = vec.step(act_np)
                    b_rew[t] = rew
                    done_mask = term | trunc
                    b_done[t] = done_mask.astype(np.float32)

                    # True value bootstrap on truncated (timeout) episodes only
                    b_boot[t] = 0.0
                    trunc_idx = [
                        i for i in range(args.num_envs) if trunc[i] and not term[i] and final_obs[i] is not None
                    ]
                    if trunc_idx:
                        f_x = torch.from_numpy(np.stack([final_obs[i] for i in trunc_idx], axis=0)).to(roll_dev).unsqueeze(1)
                        f_hx_c = hx_next[1:2, trunc_idx, :]
                        with amp_roll_ctx:
                            f_v, _, _ = roll_policy.critic_forward(f_x, f_hx_c)
                        f_v_np = f_v[:, 0].float().cpu().numpy()
                        for k_i, env_i in enumerate(trunc_idx):
                            b_boot[t, env_i] = float(f_v_np[k_i])

                    for i in range(args.num_envs):
                        if done_mask[i]:
                            hx_next[:, i].zero_()
                            inf = ep_infos[i]
                            if inf is not None:
                                s_idx = int(inf["stage_idx"])
                                is_proc = bool(inf["is_proc"])
                                won = bool(inf["won"])
                                from_frontier = bool(inf["from_frontier"])
                                b_f = float(inf["bfs_progress"])
                                plr.update_episode(s_idx, won, b_f, from_frontier, upd)
                                w_f = 1.0 if won else 0.0
                                if is_proc:
                                    recent_proc_wins.append(w_f)
                                    recent_proc_bfs.append(b_f)
                                else:
                                    recent_tr_wins.append(w_f)
                                    recent_tr_bfs.append(b_f)
                                if won and not from_frontier:
                                    sil_buf.add_episode(s_idx, ep_obs_buf[i], ep_act_buf[i])
                            ep_obs_buf[i].clear()
                            ep_act_buf[i].clear()
                            r_inf = reset_infos[i]
                            if r_inf is not None:
                                cur_stage_idx[i] = int(r_inf["stage_idx"])

                    obs_np = next_obs
                    hx_roll = hx_next

                with amp_roll_ctx:
                    next_val, _, _ = roll_policy.critic_forward(
                        torch.from_numpy(obs_np).to(roll_dev).unsqueeze(1),
                        hx_roll[1:2],
                    )
                next_val_np = next_val[:, 0].float().cpu().numpy()

            roll_ms = (time.perf_counter() - t_r0) * 1000.0

            # GAE + Positive Value Loss (PVL) regret for PLR
            adv = np.zeros_like(b_rew)
            last_gae = np.zeros(args.num_envs, dtype=np.float32)
            for t in reversed(range(args.rollout_steps)):
                non_term = 1.0 - b_done[t]
                nv = next_val_np if t == args.rollout_steps - 1 else b_val[t + 1]
                nv_eff = np.where(b_done[t] > 0.5, b_boot[t], nv)
                delta = b_rew[t] + args.gamma * nv_eff - b_val[t]
                last_gae = delta + args.gamma * args.gae_lambda * non_term * last_gae
                adv[t] = last_gae
            ret = adv + b_val

            pvl_regret = np.maximum(0.0, adv)
            plr.update_pvl(b_stage, pvl_regret, upd)

            def to_chunks(arr: np.ndarray) -> np.ndarray:
                rest = arr.shape[2:]
                x = arr.reshape(n_chunks_per_env, args.seq_len, args.num_envs, *rest)
                axes = (0, 2, 1) + tuple(range(3, x.ndim))
                return np.transpose(x, axes).reshape(n_chunks_per_env * args.num_envs, args.seq_len, *rest)

            obs_ch = to_chunks(b_obs)
            act_ch = to_chunks(b_act)
            logits_ch = to_chunks(b_logits)
            logp_ch = to_chunks(b_logp)
            adv_ch = to_chunks(adv)
            ret_ch = to_chunks(ret)
            done_ch = to_chunks(b_done)
            # Align (n_chunks, 2, num_envs, gru_dim) -> (n_chunks * num_envs, 2, gru_dim)
            hx_ch = np.transpose(b_hx_init, (0, 2, 1, 3)).reshape(
                n_chunks_per_env * args.num_envs, 2, policy.gru_dim
            )

            if args.ppg_every > 0 and not in_warmup:
                ppg_buf.add_rollout(obs_ch, logits_ch, ret_ch, done_ch, hx_ch)

            c_obs = torch.from_numpy(obs_ch).to(upd_dev)
            c_act = torch.from_numpy(act_ch).to(upd_dev)
            c_old_logp = torch.from_numpy(logp_ch).to(upd_dev)
            c_adv = torch.from_numpy(adv_ch).to(upd_dev)
            c_ret = torch.from_numpy(ret_ch).to(upd_dev)
            c_done = torch.from_numpy(done_ch).to(upd_dev)
            c_hx = torch.from_numpy(hx_ch).to(upd_dev)

            c_adv = (c_adv - c_adv.mean()) / (c_adv.std(unbiased=False) + 1e-8)
            n_seq = c_obs.shape[0]
            mb_size = max(1, n_seq // args.minibatches)

            t_u0 = time.perf_counter()
            policy.train()

            last_ent = last_kl = last_vf = last_clip = last_drac = last_ppg = last_sil = 0.0
            stop_actor = False

            for _ in range(args.epochs):
                perm = torch.randperm(n_seq, device=upd_dev)
                for s0 in range(0, n_seq, mb_size):
                    idx = perm[s0 : s0 + mb_size]
                    obs_mb = c_obs[idx]
                    done_mb = c_done[idx]
                    hx_a_mb = c_hx[idx, 0].unsqueeze(0)
                    hx_c_mb = c_hx[idx, 1].unsqueeze(0)

                    # 1. Independent Critic Update (HL-Gauss over symlog returns)
                    with amp_upd_ctx:
                        _, v_logits, _ = policy.critic_forward(obs_mb, hx_c_mb, done_mask=done_mb)
                        vf_loss = policy.hl_gauss_loss(v_logits, c_ret[idx])
                    critic_opt.zero_grad(set_to_none=True)
                    vf_loss.backward()
                    nn.utils.clip_grad_norm_(policy.critic_parameters(), args.grad_clip)
                    critic_opt.step()
                    last_vf = float(vf_loss.item())

                    # 2. Independent Actor Update (PPO + DrAC mirror-KL; ZERO aux_v_head, ZERO frozen anchor)
                    if (not in_warmup) and (not stop_actor):
                        with amp_upd_ctx:
                            logits, _ = policy.actor_forward(
                                obs_mb,
                                hx_a_mb,
                                done_mask=done_mb,
                                return_aux_v=False,
                            )
                            logits_f = logits.float()
                            dist = torch.distributions.Categorical(logits=logits_f)
                            logp = dist.log_prob(c_act[idx])
                            ent = dist.entropy().mean()

                            log_ratio = logp - c_old_logp[idx]
                            ratio = log_ratio.exp()
                            with torch.no_grad():
                                approx_kl = ((ratio - 1.0) - log_ratio).mean().item()
                                clip_frac = ((ratio - 1.0).abs() > args.clip_eps).float().mean().item()

                            a_mb = c_adv[idx]
                            pg1 = -a_mb * ratio
                            pg2 = -a_mb * torch.clamp(ratio, 1.0 - args.clip_eps, 1.0 + args.clip_eps)
                            pg_loss = torch.max(pg1, pg2).mean()

                            if args.drac_coef > 0.0:
                                drac_loss = compute_drac_mirror_kl(
                                    policy,
                                    obs_mb,
                                    logits_f,
                                    hx_a_mb,
                                    done_mb,
                                    action_perm_t,
                                )
                            else:
                                drac_loss = logits_f.new_zeros(())

                            actor_loss = pg_loss - ent_coef * ent + args.drac_coef * drac_loss

                        actor_opt.zero_grad(set_to_none=True)
                        actor_loss.backward()
                        nn.utils.clip_grad_norm_(policy.actor_parameters(include_aux=False), args.grad_clip)
                        actor_opt.step()

                        last_ent = float(ent.item())
                        last_kl = float(approx_kl)
                        last_clip = float(clip_frac)
                        last_drac = float(drac_loss.item())

                        if approx_kl > args.target_kl * 1.6:
                            stop_actor = True

            # 3. PPG Auxiliary Phase every --ppg-every updates
            if (
                (not in_warmup)
                and args.ppg_every > 0
                and upd % args.ppg_every == 0
                and len(ppg_buf) > 0
            ):
                p_obs_np, _, p_ret_np, p_done_np, p_hx_np = ppg_buf.concat()
                n_ppg = p_obs_np.shape[0]
                ppg_mb = max(1, min(args.ppg_mb_size, n_ppg))

                # Compute exact reference policy logits right before the auxiliary phase (PPG Alg. 1)
                ref_logits_list: list[np.ndarray] = []
                policy.eval()
                with torch.no_grad():
                    for s0 in range(0, n_ppg, ppg_mb):
                        mb_o = torch.from_numpy(p_obs_np[s0 : s0 + ppg_mb].astype(np.float32)).to(upd_dev)
                        mb_d = torch.from_numpy(p_done_np[s0 : s0 + ppg_mb]).to(upd_dev)
                        mb_ha = torch.from_numpy(p_hx_np[s0 : s0 + ppg_mb, 0]).to(upd_dev).unsqueeze(0)
                        with amp_upd_ctx:
                            rl, _ = policy.actor_forward(mb_o, mb_ha, done_mask=mb_d, return_aux_v=False)
                        ref_logits_list.append(rl.float().cpu().numpy())
                ref_logits_np = np.concatenate(ref_logits_list, axis=0)

                policy.train()
                ppg_rng = np.random.default_rng(args.seed + upd * 31)
                for _ in range(args.ppg_epochs):
                    order = ppg_rng.permutation(n_ppg)
                    for s0 in range(0, n_ppg, ppg_mb):
                        idx_np = order[s0 : s0 + ppg_mb]
                        mb_o = torch.from_numpy(p_obs_np[idx_np].astype(np.float32)).to(upd_dev)
                        mb_r = torch.from_numpy(p_ret_np[idx_np]).to(upd_dev)
                        mb_d = torch.from_numpy(p_done_np[idx_np]).to(upd_dev)
                        mb_ha = torch.from_numpy(p_hx_np[idx_np, 0]).to(upd_dev).unsqueeze(0)
                        mb_hc = torch.from_numpy(p_hx_np[idx_np, 1]).to(upd_dev).unsqueeze(0)
                        mb_ref = torch.from_numpy(ref_logits_np[idx_np]).to(upd_dev)

                        # Distil value features into Actor's aux_v_head while preserving pi via beta_clone
                        with amp_upd_ctx:
                            logits_a, aux_v_logits, _ = policy.actor_forward(
                                mb_o, mb_ha, done_mask=mb_d, return_aux_v=True
                            )
                            aux_v_loss = policy.hl_gauss_loss(aux_v_logits, mb_r)
                            ref_logp = F.log_softmax(mb_ref.float(), dim=-1)
                            ref_probs = ref_logp.exp()
                            cur_logp = F.log_softmax(logits_a.float(), dim=-1)
                            kl_clone = (ref_probs * (ref_logp - cur_logp)).sum(dim=-1).mean()
                            ppg_actor_loss = aux_v_loss + args.beta_clone * kl_clone

                        actor_opt.zero_grad(set_to_none=True)
                        ppg_actor_loss.backward()
                        nn.utils.clip_grad_norm_(policy.actor_parameters(include_aux=True), args.grad_clip)
                        actor_opt.step()

                        # Extra Critic HL-Gauss pass on the PPG buffer
                        with amp_upd_ctx:
                            _, v_logits_c, _ = policy.critic_forward(mb_o, mb_hc, done_mask=mb_d)
                            ppg_critic_loss = policy.hl_gauss_loss(v_logits_c, mb_r)
                        critic_opt.zero_grad(set_to_none=True)
                        ppg_critic_loss.backward()
                        nn.utils.clip_grad_norm_(policy.critic_parameters(), args.grad_clip)
                        critic_opt.step()

                        last_ppg = float(ppg_actor_loss.item())

            # 4. Fixed Burn-In SIL Pass every --sil-every updates (Actor ONLY!)
            if (
                (not in_warmup)
                and args.sil_every > 0
                and upd % args.sil_every == 0
                and sil_buf.total_eps > 0
            ):
                sb = sil_buf.sample_batch(
                    min(16, max(4, sil_buf.total_eps * 2)),
                    sil_rng,
                    mirror_prob=sil_mirror_prob,
                )
                if sb is not None:
                    so_np, sa_np, sm_np, sd_np = sb
                    so_t = torch.from_numpy(so_np).to(upd_dev)
                    sa_t = torch.from_numpy(sa_np[:, args.sil_burn_in :]).to(upd_dev)
                    sm_t = torch.from_numpy(sm_np).to(upd_dev)
                    sd_t = torch.from_numpy(sd_np).to(upd_dev)
                    s_bsz = so_t.shape[0]
                    s_denom = sm_t.sum().clamp_min(1.0)

                    anchor_idx = torch.randperm(n_seq, device=upd_dev)[: min(12, n_seq)]
                    with torch.no_grad(), amp_upd_ctx:
                        ref_logits, _ = policy.actor_forward(
                            c_obs[anchor_idx],
                            c_hx[anchor_idx, 0].unsqueeze(0),
                            done_mask=c_done[anchor_idx],
                            return_aux_v=False,
                        )
                        ref_logp = F.log_softmax(ref_logits.float(), dim=-1)
                        ref_probs = ref_logp.exp()

                    for _ in range(2):
                        hx_sil = policy.initial_actor_state(s_bsz, upd_dev)
                        if args.sil_burn_in > 0:
                            with torch.no_grad(), amp_upd_ctx:
                                _, hx_sil = policy.act_step(
                                    so_t[:, : args.sil_burn_in],
                                    hx_sil,
                                    done_mask=sd_t[:, : args.sil_burn_in],
                                )
                                keep_s = (1.0 - sd_t[:, args.sil_burn_in - 1]).to(dtype=hx_sil.dtype).view(1, s_bsz, 1)
                                hx_sil = (hx_sil * keep_s).detach()

                        with amp_upd_ctx:
                            s_logits, _ = policy.actor_forward(
                                so_t[:, args.sil_burn_in :],
                                hx_sil,
                                done_mask=sd_t[:, args.sil_burn_in :],
                                return_aux_v=False,
                            )
                            ce_per = F.cross_entropy(
                                s_logits.float().reshape(-1, NUM_GEN_V3_ACTIONS),
                                sa_t.reshape(-1),
                                reduction="none",
                                label_smoothing=0.05,
                            ).reshape(s_bsz, args.seq_len)
                            sil_ce = (ce_per * sm_t).sum() / s_denom

                            cur_a_logits, _ = policy.actor_forward(
                                c_obs[anchor_idx],
                                c_hx[anchor_idx, 0].unsqueeze(0),
                                done_mask=c_done[anchor_idx],
                                return_aux_v=False,
                            )
                            cur_a_logp = F.log_softmax(cur_a_logits.float(), dim=-1)
                            kl_onpol = (ref_probs * (ref_logp - cur_a_logp)).sum(dim=-1).mean()
                            sil_total_loss = 0.25 * sil_ce + args.sil_kl * kl_onpol

                        actor_opt.zero_grad(set_to_none=True)
                        sil_total_loss.backward()
                        nn.utils.clip_grad_norm_(policy.actor_parameters(include_aux=False), args.grad_clip)
                        actor_opt.step()
                        last_sil = float(sil_ce.item())

            if upd_dev.type == "cuda":
                torch.cuda.synchronize()
            elif upd_dev.type == "mps":
                torch.mps.synchronize()
            upd_ms = (time.perf_counter() - t_u0) * 1000.0

            if upd % 5 == 0:
                real_probs, proc_probs = plr.compute_probs(upd=upd)
                vec.set_probs(real_probs, proc_probs)

            steps_done = upd * batch_size
            elapsed = time.perf_counter() - t_start
            if upd == 1 or upd % 10 == 0 or upd == total_updates:
                tr_win = float(np.mean(recent_tr_wins[-150:])) if recent_tr_wins else 0.0
                tr_bfs = float(np.mean(recent_tr_bfs[-150:])) if recent_tr_bfs else 0.0
                proc_win = float(np.mean(recent_proc_wins[-150:])) if recent_proc_wins else 0.0
                proc_bfs = float(np.mean(recent_proc_bfs[-150:])) if recent_proc_bfs else 0.0
                sps = steps_done / max(elapsed, 1e-6)
                rec = {
                    "upd": upd,
                    "steps": steps_done,
                    "elapsed_s": round(elapsed, 1),
                    "sps": round(sps, 1),
                    "warmup": in_warmup,
                    "lr": round(lr_actor, 7),
                    "tr_win": round(tr_win, 4),
                    "tr_bfs": round(tr_bfs, 4),
                    "proc_win": round(proc_win, 4),
                    "proc_bfs": round(proc_bfs, 4),
                    "vf_hl": round(last_vf, 4),
                    "drac_kl": round(last_drac, 4),
                    "ppg_loss": round(last_ppg, 4),
                    "ent": round(last_ent, 3),
                    "kl": round(last_kl, 4),
                    "clip": round(last_clip, 3),
                    "sil_stages": sil_buf.num_stages,
                    "sil_real_stages": sil_buf.num_real_solved,
                    "sil_proc_stages": sil_buf.num_proc_solved,
                    "sil_eps": sil_buf.total_eps,
                    "sil_loss": round(last_sil, 3),
                    "roll_ms": round(roll_ms, 1),
                    "upd_ms": round(upd_ms, 1),
                }
                with log_path.open("a") as f:
                    f.write(json.dumps(rec) + "\n")
                mode_tag = "WARM" if in_warmup else f"drac={last_drac:.3f}"
                print(
                    f"[v4 u={upd:4d}/{total_updates} | {steps_done/1e6:5.2f}M | {sps:6.0f} sps | {mode_tag}] "
                    f"tr_win={tr_win*100:5.1f}% proc_win={proc_win*100:5.1f}% "
                    f"vf_hl={last_vf:.3f} ent={last_ent:.2f} kl={last_kl:.4f} ppg={last_ppg:.3f} "
                    f"sil={sil_buf.num_stages}({sil_buf.num_real_solved}r/{sil_buf.num_proc_solved}p) "
                    f"roll={roll_ms:.0f}ms upd={upd_ms:.0f}ms",
                    flush=True,
                )

            do_eval = (not args.no_eval) and (upd % args.eval_every == 0 or upd == total_updates)
            if do_eval:
                cpu_sd = {k: v.detach().cpu() for k, v in policy.state_dict().items()}
                ev = evaluate_v4_train_only(
                    cpu_sd,
                    bench_dir=args.bench_dir,
                    workers=min(args.eval_workers, max(1, args.num_envs)),
                    include_flow=not args.no_flow,
                    eval_unseen=eval_unseen,
                )
                train_score = compute_train_select_score(ev)
                ev_log = {
                    "eval_upd": upd,
                    "steps": steps_done,
                    "train_select_score": train_score,
                    **ev,
                }
                with log_path.open("a") as f:
                    f.write(json.dumps(ev_log) + "\n")
                un_msg = ""
                if eval_unseen and "unseen_direct" in ev:
                    ud = ev["unseen_direct"]
                    un_msg = f" | [LOG-ONLY] UN_DIR={ud['win']*100:4.1f}% ({ud['bfs']*100:4.1f}% bfs)"
                print(
                    f"  === EVAL u={upd} ({steps_done/1e6:.2f}M) | tr_sel={train_score:6.2f} | "
                    f"TR_DIR={ev['train_direct']['win']*100:4.1f}% ({ev['train_direct']['bfs']*100:4.1f}% bfs){un_msg} ===",
                    flush=True,
                )
                payload = {
                    "model": cpu_sd,
                    "arch": "GeneralistV4Decoupled",
                    "steps": steps_done,
                    "upd": upd,
                    "best_train_score": max(best_train_score, train_score),
                    "train_select_score": train_score,
                    "eval": ev_log,
                    "args": vars(args),
                }
                torch.save(payload, out_dir / "latest.pt")
                if train_score > best_train_score:
                    best_train_score = train_score
                    payload["best_train_score"] = best_train_score
                    torch.save(payload, out_dir / "best.pt")
                    print(f"  *** NEW BEST v4 CHECKPOINT saved by train_direct (score={best_train_score:.2f}) ***", flush=True)
            elif (args.save_every > 0 and upd % args.save_every == 0) or upd == total_updates:
                cpu_sd = {k: v.detach().cpu() for k, v in policy.state_dict().items()}
                payload = {
                    "model": cpu_sd,
                    "arch": "GeneralistV4Decoupled",
                    "steps": steps_done,
                    "upd": upd,
                    "best_train_score": best_train_score,
                    "args": vars(args),
                }
                torch.save(payload, out_dir / "latest.pt")
                if not (out_dir / "best.pt").exists():
                    torch.save(payload, out_dir / "best.pt")
    finally:
        vec.close()


if __name__ == "__main__":
    main()

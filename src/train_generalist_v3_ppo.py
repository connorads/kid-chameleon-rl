"""Generalist v3 Multi-Stage + Procedural-WRAM PPO with PLR, Annealed KL, Critic Warmup & Phasic SIL.

Trains `GeneralistV3ConvGRU` on Apple Silicon (CPU multi-process rollout workers + MPS learner):
- Samples episodes from BOTH the 35 real `train` stages and the 500 procedural WRAM stages
  in `archives/proc_wram_pool` (`--proc-prob 0.65`) via Prioritised Level Replay (PLR) combining
  recent per-stage TD-error, win-deficit, learning headroom, and staleness.
- Never touches the 16 strictly held-out `unseen` stages during training OR checkpoint selection:
  `best.pt` is selected strictly by `train_direct` win rate + BFS progress (zero unseen bias).
- Supports `--init-ckpt` (distilled/DAgger v3 checkpoint) with `--critic-warmup 12` (critic-only
  updates before unfreezing actor + trunk) and annealed KL anchor (`--kl-start 0.25 -> --kl-end 0.02`
  over `--kl-anneal-updates 400`).
- 0.1x reward scaling, clipped Huber critic loss, exact segment-fused `done_mask` GRU resets
  (`seq_len=64`), auxiliary BFS-progress regression loss (`aux_coef=0.15`), and KL-guarded
  full-stage Self-Imitation Learning (SIL) with optional exact horizontal mirror augmentation.
"""
from __future__ import annotations

import os

os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
import json
import math
import multiprocessing as mp
import sys
import time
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

from src.eval_generalist_v3 import evaluate_generalist_v3
from src.generalist_v3_env import GeneralistV3KidEnv
from src.generalist_v3_model import GeneralistV3ConvGRU
from src.generalist_v3_obs import GEN_V3_OBS_DIM, NUM_GEN_V3_ACTIONS, mirror_v3_batch


def _infer_model_kwargs(sd: dict[str, torch.Tensor]) -> dict[str, Any]:
    kw: dict[str, Any] = {}
    if "post_ln.weight" in sd:
        kw["gru_dim"] = int(sd["post_ln.weight"].shape[0])
    if "actor.2.weight" in sd:
        kw["num_actions"] = int(sd["actor.2.weight"].shape[0])
    return kw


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
) -> None:
    os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
    os.environ["OMP_NUM_THREADS"] = "1"
    torch.set_num_threads(1)

    env = GeneralistV3KidEnv(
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
            elif cmd == "set_dr":
                env.sticky_prob = float(payload["sticky"])
                env.random_helmet_prob = float(payload["helmet"])
                conn.send(True)
            elif cmd == "step":
                obs, rew, term, trunc, info = env.step(int(payload))
                bfs_prog = float(info["bfs_progress"])
                if term or trunc:
                    final_obs = obs
                    ep_info = info
                    obs, reset_info = env.reset(stage_probs=real_probs, proc_probs=proc_probs)
                    conn.send((obs, rew, term, trunc, bfs_prog, final_obs, ep_info, reset_info))
                else:
                    conn.send((obs, rew, False, False, bfs_prog, None, None, None))
            elif cmd == "close":
                break
    finally:
        env.close()
        conn.close()


class VecGeneralistV3Env:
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

    def set_dr(self, sticky: float, helmet: float) -> None:
        payload = {"sticky": sticky, "helmet": helmet}
        for c in self.parents:
            c.send(("set_dr", payload))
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
        bfs_progs = np.zeros(self.num_envs, dtype=np.float32)
        final_obs: list[np.ndarray | None] = [None] * self.num_envs
        ep_infos: list[dict[str, Any] | None] = [None] * self.num_envs
        reset_infos: list[dict[str, Any] | None] = [None] * self.num_envs
        for i, c in enumerate(self.parents):
            o, r, tm, tr, bp, fo, ei, ri = c.recv()
            obs_l.append(o)
            rews[i] = r
            terms[i] = tm
            truncs[i] = tr
            bfs_progs[i] = bp
            final_obs[i] = fo
            ep_infos[i] = ei
            reset_infos[i] = ri
        return np.stack(obs_l, axis=0), rews, terms, truncs, bfs_progs, final_obs, ep_infos, reset_infos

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


class PLRSampler:
    """Prioritised Level Replay across real train stages and procedural WRAM stages.

    Combines per-stage recent TD-error (`|delta|`), win-deficit (`1 - 0.78 * win_ema`),
    learning headroom (`bfs_ema`), and staleness so unsolved and high-learning-potential
    stages receive focused practice while keeping rehearsal on mastered stages.
    """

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
        self.td_ema = np.full(self.total, 0.50, dtype=np.float64)
        self.last_seen = np.zeros(self.total, dtype=np.int64)
        self.plays = np.zeros(self.total, dtype=np.int64)

    def update_td(self, stage_ids: np.ndarray, abs_td: np.ndarray, upd: int) -> None:
        flat_s = stage_ids.reshape(-1)
        flat_td = abs_td.reshape(-1)
        valid = (flat_s >= 0) & (flat_s < self.total)
        if not np.any(valid):
            return
        s_v = flat_s[valid]
        td_v = flat_td[valid]
        uniq, inv = np.unique(s_v, return_inverse=True)
        counts = np.bincount(inv)
        sums = np.bincount(inv, weights=td_v)
        means = sums / np.maximum(counts, 1)
        for s_idx, m_td in zip(uniq.tolist(), means.tolist()):
            self.td_ema[s_idx] = 0.85 * self.td_ema[s_idx] + 0.15 * float(m_td)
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
        td_e = self.td_ema[sl]
        last_s = self.last_seen[sl]
        plays = self.plays[sl]

        win_deficit = 1.0 - 0.78 * win_e
        td_mean = max(float(np.mean(td_e)), 1e-4)
        td_norm = np.clip(td_e / td_mean, 0.35, 2.5)
        learnable = 0.70 + 0.60 * np.clip(bfs_e, 0.05, 0.95)
        raw_score = base_w * win_deficit * (0.55 + 0.45 * td_norm) * learnable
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


class WinSILBufferV3:
    """Banks verified full-stage (`not from_frontier and won`) clears across real and proc stages."""

    def __init__(
        self,
        num_real_stages: int,
        max_per_stage: int = 4,
        seq_len: int = 64,
        max_total_eps: int = 1600,
    ) -> None:
        self.num_real_stages = num_real_stages
        self.max_per_stage = max_per_stage
        self.seq_len = seq_len
        self.max_total_eps = max_total_eps
        self.by_stage: dict[int, list[tuple[np.ndarray, np.ndarray]]] = {}

    def add_episode(self, stage_idx: int, obs_seq: list[np.ndarray], act_seq: list[int]) -> None:
        if len(obs_seq) < 16 or len(obs_seq) != len(act_seq):
            return
        obs_arr = np.asarray(obs_seq, dtype=np.float32)
        if obs_arr.ndim != 2 or obs_arr.shape[1] != GEN_V3_OBS_DIM:
            return
        act_arr = np.asarray(act_seq, dtype=np.int64)
        buf = self.by_stage.setdefault(int(stage_idx), [])
        buf.append((obs_arr, act_arr))
        if len(buf) > self.max_per_stage:
            buf.pop(0)
        self._enforce_cap()

    def _enforce_cap(self) -> None:
        total = self.total_eps
        if total <= self.max_total_eps:
            return
        # Trim oldest duplicates from stages with >1 episode first so stage coverage never drops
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
    ) -> tuple[np.ndarray, np.ndarray] | None:
        if not self.by_stage:
            return None
        real_keys = [k for k in self.by_stage if k < self.num_real_stages]
        proc_keys = [k for k in self.by_stage if k >= self.num_real_stages]

        obs_b = np.zeros((batch_size, self.seq_len, GEN_V3_OBS_DIM), dtype=np.float32)
        act_b = np.zeros((batch_size, self.seq_len), dtype=np.int64)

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
                obs_b[i] = o_arr[s0 : s0 + self.seq_len]
                act_b[i] = a_arr[s0 : s0 + self.seq_len]
            else:
                obs_b[i, :n] = o_arr
                act_b[i, :n] = a_arr
                obs_b[i, n:] = o_arr[-1]
                act_b[i, n:] = a_arr[-1]

        if mirror_prob > 0.0:
            flip_mask = rng.random(batch_size) < mirror_prob
            if np.any(flip_mask):
                m_obs, m_act = mirror_v3_batch(obs_b[flip_mask], act_b[flip_mask], skip_murder_wall=True)
                obs_b[flip_mask] = m_obs
                assert m_act is not None
                act_b[flip_mask] = m_act

        return obs_b, act_b


def compute_annealed_kl(
    upd: int,
    critic_warmup: int,
    kl_start: float,
    kl_end: float,
    kl_anneal_updates: int,
) -> float:
    if upd <= critic_warmup:
        return 0.0
    post_upd = upd - critic_warmup
    if kl_anneal_updates <= 1:
        return float(kl_end)
    frac = min(1.0, max(0.0, (post_upd - 1) / float(kl_anneal_updates - 1)))
    return float(kl_start + (kl_end - kl_start) * frac)


def compute_train_select_score(ev: dict[str, Any]) -> float:
    """Strict train-only checkpoint selection metric (ZERO unseen selection bias)."""
    td = ev["train_direct"]
    return round(100.0 * float(td["win"]) + 25.0 * float(td["bfs"]), 4)


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Generalist v3 Multi-Stage + Procedural-WRAM PPO Trainer")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--init-ckpt", default="", help="Distilled/DAgger v3 checkpoint for init (+ default KL anchor)")
    ap.add_argument("--kl-anchor-ckpt", default="", help="Optional separate frozen KL anchor checkpoint")
    ap.add_argument("--bench-dir", default="archives/generalist_bench")
    ap.add_argument("--proc-pool-dir", default="archives/proc_wram_pool")
    ap.add_argument("--proc-prob", type=float, default=0.65)
    ap.add_argument("--total-steps", type=int, default=8_000_000)
    ap.add_argument("--num-envs", type=int, default=8)
    ap.add_argument("--rollout-steps", "--rollout-len", dest="rollout_steps", type=int, default=256)
    ap.add_argument("--seq-len", type=int, default=64)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--minibatches", type=int, default=4)
    ap.add_argument("--torch-threads", type=int, default=2)
    ap.add_argument("--lr", type=float, default=3.0e-4)
    ap.add_argument("--lr-min", type=float, default=5.0e-5)
    ap.add_argument("--gamma", type=float, default=0.992)
    ap.add_argument("--gae-lambda", type=float, default=0.95)
    ap.add_argument("--ent-start", type=float, default=0.008)
    ap.add_argument("--ent-end", type=float, default=0.002)
    ap.add_argument("--vf-coef", type=float, default=0.25)
    ap.add_argument("--aux-coef", type=float, default=0.15)
    ap.add_argument("--rew-scale", type=float, default=0.1)
    ap.add_argument("--clip-eps", type=float, default=0.20)
    ap.add_argument("--target-kl", type=float, default=0.03)
    ap.add_argument("--critic-warmup", type=int, default=12)
    ap.add_argument("--kl-start", type=float, default=0.25)
    ap.add_argument("--kl-end", type=float, default=0.02)
    ap.add_argument("--kl-anneal-updates", type=int, default=400)
    ap.add_argument("--phasic-sil-every", type=int, default=5)
    ap.add_argument("--phasic-sil-kl", type=float, default=1.5)
    ap.add_argument("--sil-mirror-prob", type=float, default=0.5)
    ap.add_argument("--no-sil-mirror", action="store_true")
    ap.add_argument("--seed-sil", nargs="*", default=[])
    ap.add_argument("--frontier-prob", type=float, default=0.20)
    ap.add_argument("--sticky-prob", type=float, default=0.025)
    ap.add_argument("--random-helmet-prob", type=float, default=0.50)
    ap.add_argument("--max-ep-steps", type=int, default=900)
    ap.add_argument("--stall-steps", type=int, default=160)
    ap.add_argument("--plr-beta", type=float, default=1.0)
    ap.add_argument("--eval-every", type=int, default=40)
    ap.add_argument("--eval-workers", type=int, default=8)
    ap.add_argument("--no-eval", action="store_true")
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "mps"])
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

    if args.device == "auto":
        upd_dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    else:
        upd_dev = torch.device(args.device)
    roll_dev = torch.device("cpu")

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
            raise FileNotFoundError(f"Procedural WRAM pool manifest not found at {pp / 'manifest.json'}")
        proc_manifest = json.loads((pp / "manifest.json").read_text())
        n_proc = len(proc_manifest["levels"])
        proc_pool_dir = str(pp)
    proc_prob = float(args.proc_prob) if proc_pool_dir is not None else 0.0

    model_kwargs: dict[str, Any] = {}
    init_sd: dict[str, torch.Tensor] | None = None
    best_train_score = -1.0
    if args.init_ckpt:
        ck = torch.load(args.init_ckpt, map_location="cpu", weights_only=False)
        init_sd = ck["model"] if isinstance(ck, dict) and "model" in ck else ck
        model_kwargs = _infer_model_kwargs(init_sd)
        if isinstance(ck, dict) and "best_train_score" in ck:
            best_train_score = float(ck["best_train_score"])

    policy = GeneralistV3ConvGRU(**model_kwargs).to(upd_dev)
    roll_policy = GeneralistV3ConvGRU(**model_kwargs).to(roll_dev)
    if init_sd is not None:
        policy.load_state_dict(init_sd)
        print(f"Loaded initial weights from {args.init_ckpt} (best_train_score={best_train_score:.2f})")

    roll_policy.load_state_dict({k: v.detach().cpu() for k, v in policy.state_dict().items()})
    roll_policy.eval()

    # Critic warmup protects pretrained actor/trunk weights; skip automatically when training from scratch
    effective_warmup = args.critic_warmup if args.init_ckpt else 0

    anchor_path = args.kl_anchor_ckpt or args.init_ckpt
    anchor_policy: GeneralistV3ConvGRU | None = None
    if anchor_path and max(args.kl_start, args.kl_end) > 0.0 and Path(anchor_path).exists():
        ack = torch.load(anchor_path, map_location="cpu", weights_only=False)
        asd = ack["model"] if isinstance(ack, dict) and "model" in ack else ack
        anchor_policy = GeneralistV3ConvGRU(**_infer_model_kwargs(asd)).to(upd_dev)
        anchor_policy.load_state_dict(asd)
        anchor_policy.eval()
        for p_a in anchor_policy.parameters():
            p_a.requires_grad_(False)
        print(
            f"Annealed KL anchor enabled: {anchor_path} "
            f"(kl {args.kl_start:.3f} -> {args.kl_end:.3f} over {args.kl_anneal_updates} post-warmup updates)"
        )

    opt = torch.optim.AdamW(policy.parameters(), lr=args.lr, eps=1e-5, weight_decay=1e-4)

    batch_size = args.num_envs * args.rollout_steps
    total_updates = max(1, args.total_steps // batch_size)
    n_chunks_per_env = args.rollout_steps // args.seq_len

    plr = PLRSampler(real_tiers=real_tiers, num_proc=n_proc, beta=args.plr_beta)
    real_probs, proc_probs = plr.compute_probs(upd=1)

    vec = VecGeneralistV3Env(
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
    )
    vec.set_probs(real_probs, proc_probs, proc_prob=proc_prob)
    obs_np, init_infos = vec.reset()
    cur_stage_idx = np.array([int(inf["stage_idx"]) for inf in init_infos], dtype=np.int32)
    hx_roll = roll_policy.initial_state(args.num_envs, roll_dev)

    ep_obs_buf: list[list[np.ndarray]] = [[] for _ in range(args.num_envs)]
    ep_act_buf: list[list[int]] = [[] for _ in range(args.num_envs)]
    sil_buf = WinSILBufferV3(num_real_stages=n_real, max_per_stage=4, seq_len=args.seq_len)
    sil_rng = np.random.default_rng(args.seed + 777)
    sil_mirror_prob = 0.0 if args.no_sil_mirror else args.sil_mirror_prob

    for dp in args.seed_sil:
        if dp and Path(dp).exists():
            with np.load(dp) as zf:
                k = 0
                while f"obs_{k}" in zf.files:
                    o_a = zf[f"obs_{k}"].astype(np.float32)
                    a_a = zf[f"act_{k}"].astype(np.int64)
                    m_a = zf[f"meta_{k}"].astype(np.int32)
                    if o_a.ndim == 2 and o_a.shape[1] == GEN_V3_OBS_DIM:
                        sil_buf.add_episode(int(m_a[0]), list(o_a), list(a_a))
                    k += 1
    if sil_buf.total_eps > 0:
        print(f"Pre-seeded SIL buffer with {sil_buf.total_eps} v3 wins across {sil_buf.num_stages} stages")

    # Rollout buffers
    b_obs = np.zeros((args.rollout_steps, args.num_envs, GEN_V3_OBS_DIM), dtype=np.float32)
    b_act = np.zeros((args.rollout_steps, args.num_envs), dtype=np.int64)
    b_logp = np.zeros((args.rollout_steps, args.num_envs), dtype=np.float32)
    b_val = np.zeros((args.rollout_steps, args.num_envs), dtype=np.float32)
    b_rew = np.zeros((args.rollout_steps, args.num_envs), dtype=np.float32)
    b_done = np.zeros((args.rollout_steps, args.num_envs), dtype=np.float32)
    b_boot = np.zeros((args.rollout_steps, args.num_envs), dtype=np.float32)
    b_bfs = np.zeros((args.rollout_steps, args.num_envs), dtype=np.float32)
    b_stage = np.zeros((args.rollout_steps, args.num_envs), dtype=np.int32)
    b_hx_init = np.zeros((n_chunks_per_env, args.num_envs, policy.gru_dim), dtype=np.float32)

    recent_tr_wins: list[float] = []
    recent_tr_bfs: list[float] = []
    recent_proc_wins: list[float] = []
    recent_proc_bfs: list[float] = []

    t_start = time.perf_counter()
    print(
        f"Starting GeneralistV3ConvGRU PPO: {total_updates} updates ({total_updates * batch_size:,} steps), "
        f"envs={args.num_envs}, rollout={args.rollout_steps}, seq={args.seq_len}, upd_dev={upd_dev}, "
        f"real={n_real}, proc={n_proc} (proc_prob={proc_prob:.2f}), warmup={effective_warmup}, "
        f"aux_coef={args.aux_coef:.2f}, sil_every={args.phasic_sil_every} (mirror={sil_mirror_prob:.2f})"
    )

    try:
        for upd in range(1, total_updates + 1):
            frac = (upd - 1) / max(1, total_updates - 1)
            lr_now = args.lr_min + 0.5 * (args.lr - args.lr_min) * (1.0 + math.cos(math.pi * frac))
            ent_coef = args.ent_start + (args.ent_end - args.ent_start) * frac
            in_warmup = upd <= effective_warmup
            kl_anc_coef = (
                compute_annealed_kl(upd, effective_warmup, args.kl_start, args.kl_end, args.kl_anneal_updates)
                if anchor_policy is not None
                else 0.0
            )
            for pg in opt.param_groups:
                pg["lr"] = lr_now

            roll_policy.load_state_dict({k: v.detach().cpu() for k, v in policy.state_dict().items()})
            roll_policy.eval()

            t_r0 = time.perf_counter()
            with torch.no_grad():
                for t in range(args.rollout_steps):
                    if t % args.seq_len == 0:
                        b_hx_init[t // args.seq_len] = hx_roll[0].numpy()
                    b_obs[t] = obs_np
                    b_stage[t] = cur_stage_idx

                    x_t = torch.from_numpy(obs_np).unsqueeze(1)
                    logits, val, hx_next = roll_policy(x_t, hx_roll)
                    dist = torch.distributions.Categorical(logits=logits[:, 0])
                    act = dist.sample()
                    logp = dist.log_prob(act)

                    act_np = act.numpy()
                    b_act[t] = act_np
                    b_logp[t] = logp.numpy()
                    b_val[t] = val[:, 0].numpy()

                    for i in range(args.num_envs):
                        ep_obs_buf[i].append(obs_np[i].copy())
                        ep_act_buf[i].append(int(act_np[i]))

                    next_obs, rew, term, trunc, bfs_progs, final_obs, ep_infos, reset_infos = vec.step(act_np)
                    b_rew[t] = rew * args.rew_scale
                    b_bfs[t] = bfs_progs
                    done_mask = term | trunc
                    b_done[t] = done_mask.astype(np.float32)

                    # True value bootstrap on truncated (timeout) episodes only
                    b_boot[t] = 0.0
                    trunc_idx = [
                        i for i in range(args.num_envs) if trunc[i] and not term[i] and final_obs[i] is not None
                    ]
                    if trunc_idx:
                        f_x = torch.from_numpy(np.stack([final_obs[i] for i in trunc_idx], axis=0)).unsqueeze(1)
                        f_hx = hx_next[:, trunc_idx, :]
                        _, f_v, _ = roll_policy(f_x, f_hx)
                        f_v_np = f_v[:, 0].numpy()
                        for k_i, env_i in enumerate(trunc_idx):
                            b_boot[t, env_i] = float(f_v_np[k_i])

                    for i in range(args.num_envs):
                        if done_mask[i]:
                            hx_next[0, i].zero_()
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
                                # Bank ONLY full-stage verified true-flag clears across real & proc stages
                                if won and not from_frontier:
                                    sil_buf.add_episode(s_idx, ep_obs_buf[i], ep_act_buf[i])
                            ep_obs_buf[i].clear()
                            ep_act_buf[i].clear()
                            r_inf = reset_infos[i]
                            if r_inf is not None:
                                cur_stage_idx[i] = int(r_inf["stage_idx"])

                    obs_np = next_obs
                    hx_roll = hx_next

                _, next_val, _ = roll_policy(torch.from_numpy(obs_np).unsqueeze(1), hx_roll)
                next_val_np = next_val[:, 0].numpy()

            roll_ms = (time.perf_counter() - t_r0) * 1000.0

            # GAE + per-stage TD-error tracking for PLR
            adv = np.zeros_like(b_rew)
            td_err = np.zeros_like(b_rew)
            last_gae = np.zeros(args.num_envs, dtype=np.float32)
            for t in reversed(range(args.rollout_steps)):
                non_term = 1.0 - b_done[t]
                nv = next_val_np if t == args.rollout_steps - 1 else b_val[t + 1]
                nv_eff = np.where(b_done[t] > 0.5, b_boot[t], nv)
                delta = b_rew[t] + args.gamma * nv_eff - b_val[t]
                td_err[t] = np.abs(delta)
                last_gae = delta + args.gamma * args.gae_lambda * non_term * last_gae
                adv[t] = last_gae
            ret = adv + b_val

            plr.update_td(b_stage, td_err, upd)

            def to_chunks(arr: np.ndarray) -> np.ndarray:
                rest = arr.shape[2:]
                x = arr.reshape(n_chunks_per_env, args.seq_len, args.num_envs, *rest)
                axes = (0, 2, 1) + tuple(range(3, x.ndim))
                return np.transpose(x, axes).reshape(n_chunks_per_env * args.num_envs, args.seq_len, *rest)

            c_obs = torch.from_numpy(to_chunks(b_obs)).to(upd_dev)
            c_act = torch.from_numpy(to_chunks(b_act)).to(upd_dev)
            c_old_logp = torch.from_numpy(to_chunks(b_logp)).to(upd_dev)
            c_old_val = torch.from_numpy(to_chunks(b_val)).to(upd_dev)
            c_adv = torch.from_numpy(to_chunks(adv)).to(upd_dev)
            c_ret = torch.from_numpy(to_chunks(ret)).to(upd_dev)
            c_done = torch.from_numpy(to_chunks(b_done)).to(upd_dev)
            c_bfs = torch.from_numpy(to_chunks(b_bfs)).to(upd_dev)
            c_hx = torch.from_numpy(b_hx_init.reshape(n_chunks_per_env * args.num_envs, policy.gru_dim)).to(upd_dev)

            c_adv = (c_adv - c_adv.mean()) / (c_adv.std(unbiased=False) + 1e-8)
            n_seq = c_obs.shape[0]
            mb_size = max(1, n_seq // args.minibatches)

            t_u0 = time.perf_counter()
            policy.train()
            if in_warmup:
                for n_p, p_p in policy.named_parameters():
                    p_p.requires_grad_(n_p.startswith("critic."))
            else:
                for p_p in policy.parameters():
                    p_p.requires_grad_(True)

            last_ent = last_kl = last_vf = last_aux = last_clip = last_kl_anc = last_sil = 0.0
            stop_early = False
            for _ in range(args.epochs):
                perm = torch.randperm(n_seq, device=upd_dev)
                for s0 in range(0, n_seq, mb_size):
                    idx = perm[s0 : s0 + mb_size]
                    logits, vals, _, aux_pred = policy(
                        c_obs[idx],
                        c_hx[idx].unsqueeze(0),
                        done_mask=c_done[idx],
                        return_aux=True,
                    )
                    dist = torch.distributions.Categorical(logits=logits)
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

                    # Clipped Huber critic loss
                    v_clip = c_old_val[idx] + torch.clamp(vals - c_old_val[idx], -0.5, 0.5)
                    vf1 = F.smooth_l1_loss(vals, c_ret[idx], reduction="none", beta=1.0)
                    vf2 = F.smooth_l1_loss(v_clip, c_ret[idx], reduction="none", beta=1.0)
                    vf_loss = torch.max(vf1, vf2).mean()

                    aux_loss = F.mse_loss(aux_pred, c_bfs[idx])

                    kl_anc_val = 0.0
                    if in_warmup:
                        loss = vf_loss
                    else:
                        loss = pg_loss + args.vf_coef * vf_loss + args.aux_coef * aux_loss - ent_coef * ent
                        if anchor_policy is not None and kl_anc_coef > 0.0:
                            with torch.no_grad():
                                a_logits, _, _ = anchor_policy(
                                    c_obs[idx],
                                    c_hx[idx].unsqueeze(0),
                                    done_mask=c_done[idx],
                                )
                                a_logp = F.log_softmax(a_logits, dim=-1)
                                a_probs = a_logp.exp()
                            cur_logp = F.log_softmax(logits, dim=-1)
                            kl_to_anc = (a_probs * (a_logp - cur_logp)).sum(dim=-1).mean()
                            loss = loss + kl_anc_coef * kl_to_anc
                            kl_anc_val = float(kl_to_anc.item())

                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    nn.utils.clip_grad_norm_(policy.parameters(), 0.5)
                    opt.step()

                    last_ent = float(ent.item())
                    last_kl = float(approx_kl)
                    last_vf = float(vf_loss.item())
                    last_aux = float(aux_loss.item())
                    last_clip = float(clip_frac)
                    last_kl_anc = kl_anc_val

                    if (not in_warmup) and approx_kl > args.target_kl * 1.6:
                        stop_early = True
                        break
                if stop_early:
                    break

            # Phasic KL-guarded full-stage SIL pass every --phasic-sil-every updates
            if (
                (not in_warmup)
                and args.phasic_sil_every > 0
                and upd % args.phasic_sil_every == 0
                and sil_buf.total_eps > 0
            ):
                sb = sil_buf.sample_batch(
                    min(16, max(4, sil_buf.total_eps * 2)),
                    sil_rng,
                    mirror_prob=sil_mirror_prob,
                )
                if sb is not None:
                    so_t = torch.from_numpy(sb[0]).to(upd_dev)
                    sa_t = torch.from_numpy(sb[1]).to(upd_dev)
                    anchor_idx = torch.randperm(n_seq, device=upd_dev)[: min(12, n_seq)]
                    with torch.no_grad():
                        ref_logits, _, _ = policy(
                            c_obs[anchor_idx],
                            c_hx[anchor_idx].unsqueeze(0),
                            done_mask=c_done[anchor_idx],
                        )
                        ref_logp = F.log_softmax(ref_logits, dim=-1)
                        ref_probs = ref_logp.exp()
                    for _ in range(2):
                        s_logits, _, _ = policy(so_t, policy.initial_state(so_t.shape[0], upd_dev))
                        sil_ce = F.cross_entropy(
                            s_logits.reshape(-1, NUM_GEN_V3_ACTIONS),
                            sa_t.reshape(-1),
                            label_smoothing=0.06,
                        )
                        cur_a_logits, _, _ = policy(
                            c_obs[anchor_idx],
                            c_hx[anchor_idx].unsqueeze(0),
                            done_mask=c_done[anchor_idx],
                        )
                        cur_a_logp = F.log_softmax(cur_a_logits, dim=-1)
                        kl_onpol = (ref_probs * (ref_logp - cur_a_logp)).sum(dim=-1).mean()
                        sil_total_loss = 0.25 * sil_ce + args.phasic_sil_kl * kl_onpol
                        opt.zero_grad(set_to_none=True)
                        sil_total_loss.backward()
                        nn.utils.clip_grad_norm_(policy.parameters(), 0.5)
                        opt.step()
                        last_sil = float(sil_ce.item())

            if upd_dev.type == "mps":
                torch.mps.synchronize()
            upd_ms = (time.perf_counter() - t_u0) * 1000.0

            # Refresh PLR sampling distributions every 5 updates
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
                    "lr": round(lr_now, 7),
                    "kl_anc_coef": round(kl_anc_coef, 4),
                    "kl_anc": round(last_kl_anc, 4),
                    "tr_win": round(tr_win, 4),
                    "tr_bfs": round(tr_bfs, 4),
                    "proc_win": round(proc_win, 4),
                    "proc_bfs": round(proc_bfs, 4),
                    "vf": round(last_vf, 4),
                    "aux": round(last_aux, 4),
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
                mode_tag = "WARM" if in_warmup else f"klA={kl_anc_coef:.3f}"
                print(
                    f"[u={upd:4d}/{total_updates} | {steps_done/1e6:5.2f}M | {sps:6.0f} sps | {mode_tag}] "
                    f"tr_win={tr_win*100:5.1f}% proc_win={proc_win*100:5.1f}% "
                    f"vf={last_vf:.3f} aux={last_aux:.3f} ent={last_ent:.2f} kl={last_kl:.4f} "
                    f"sil_stages={sil_buf.num_stages}({sil_buf.num_real_solved}r/{sil_buf.num_proc_solved}p) "
                    f"roll={roll_ms:.0f}ms upd={upd_ms:.0f}ms"
                )

            do_eval = (not args.no_eval) and (upd % args.eval_every == 0 or upd == total_updates)
            if do_eval:
                cpu_sd = {k: v.detach().cpu() for k, v in policy.state_dict().items()}
                ev = evaluate_generalist_v3(
                    cpu_sd,
                    bench_dir=args.bench_dir,
                    workers=min(args.eval_workers, max(1, args.num_envs)),
                    include_flow=not args.no_flow,
                    include_3life=(upd == total_updates),
                    quick=(upd < total_updates),
                )
                train_score = compute_train_select_score(ev)
                ev_log = {
                    "eval_upd": upd,
                    "steps": steps_done,
                    "train_select_score": train_score,
                    "composite": ev["composite"],
                    "train_direct": ev["train_direct"],
                    "train_clean": ev["train_clean"],
                    "unseen_direct": ev["unseen_direct"],
                    "unseen_clean": ev["unseen_clean"],
                    "unseen_helmet": ev["unseen_helmet"],
                    "by_tier_train": ev["by_tier_train"],
                    "by_tier_unseen": ev["by_tier_unseen"],
                }
                with log_path.open("a") as f:
                    f.write(json.dumps(ev_log) + "\n")
                print(
                    f"  === EVAL u={upd} ({steps_done/1e6:.2f}M) | tr_sel={train_score:6.2f} | "
                    f"TR_DIR={ev['train_direct']['win']*100:4.1f}% ({ev['train_direct']['bfs']*100:4.1f}% bfs) | "
                    f"UN_DIR={ev['unseen_direct']['win']*100:4.1f}% ({ev['unseen_direct']['bfs']*100:4.1f}% bfs) | "
                    f"UN_HLM={ev['unseen_helmet']['win']*100:4.1f}% ==="
                )
                payload = {
                    "model": cpu_sd,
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
                    print(f"  *** NEW BEST CHECKPOINT saved by train_direct (score={best_train_score:.2f}) ***")
            elif upd == total_updates:
                cpu_sd = {k: v.detach().cpu() for k, v in policy.state_dict().items()}
                payload = {
                    "model": cpu_sd,
                    "steps": steps_done,
                    "upd": upd,
                    "best_train_score": best_train_score,
                    "args": vars(args),
                }
                torch.save(payload, out_dir / "latest.pt")
    finally:
        vec.close()


if __name__ == "__main__":
    main()

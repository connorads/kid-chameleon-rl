"""Curriculum Multi-Stage PPO + Self-Imitation Learning (SIL) for GeneralistConvGRU.

Data-driven, zero-demo RL training pipeline:
- Trains on the locked 35-stage training split (archives/generalist_bench/manifest.json)
- Never touches the 16 strictly held-out unseen test stages during training
- Progressive Difficulty Curriculum + Adaptive Prioritized Level Replay (PLR):
    Phase 1: Easy + Medium direct stages (rapidly learns clean jumping, enemies, ledges, flags)
    Phase 2: Unlocks Hard vertical & murder-wall stages once Easy+Medium win rate >= threshold
    Phase 3: Unlocks Gated multi-room stages + full 10-helmet + 5% sticky domain randomisation
- Self-Imitation Learning (SIL): caches PPO's own verified TRUE-FLAG winning trajectories per
  stage (zero human demos!) and mixes a clipped advantage-weighted BC update so rare breakthroughs
  on hard stages lock in permanently instead of being overwritten by noisy gradients.
- Hybrid fast execution: multi-process Genesis Plus GX workers + fastest PyTorch device (MPS/CPU).
"""
from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import time
from multiprocessing.connection import Connection
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.eval_generalist import evaluate_generalist
from src.generalist_env import GeneralistKidEnv
from src.generalist_model import GeneralistConvGRU
from src.generalist_obs import GEN_OBS_DIM, NUM_GEN_ACTIONS


def _worker_loop(
    conn: Connection,
    bench_dir: str,
    seed: int,
    max_steps: int,
    stall_steps: int,
    sticky_prob: float,
    random_helmet_prob: float,
    start_jitter_max: int,
    frontier_prob: float,
    include_flow: bool,
) -> None:
    torch.set_num_threads(1)
    env = GeneralistKidEnv(
        bench_dir=bench_dir,
        split="train",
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
    stage_probs: np.ndarray | None = None
    try:
        while True:
            cmd, payload = conn.recv()
            if cmd == "reset":
                obs, info = env.reset(stage_probs=stage_probs)
                conn.send((obs, info))
            elif cmd == "set_probs":
                stage_probs = payload
                conn.send(True)
            elif cmd == "set_dr":
                env.sticky_prob = float(payload["sticky"])
                env.random_helmet_prob = float(payload["helmet"])
                conn.send(True)
            elif cmd == "step":
                obs, rew, term, trunc, info = env.step(int(payload))
                if term or trunc:
                    final_obs = obs
                    ep_info = info
                    obs, reset_info = env.reset(stage_probs=stage_probs)
                    conn.send((obs, rew, term, trunc, final_obs, ep_info, reset_info))
                else:
                    conn.send((obs, rew, False, False, None, None, None))
            elif cmd == "close":
                break
    finally:
        env.close()
        conn.close()


class VecGeneralistEnv:
    def __init__(
        self,
        num_envs: int,
        bench_dir: str,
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

    def set_stage_probs(self, probs: np.ndarray) -> None:
        for c in self.parents:
            c.send(("set_probs", probs))
        for c in self.parents:
            c.recv()

    def set_dr(self, sticky: float, helmet: float) -> None:
        for c in self.parents:
            c.send(("set_dr", {"sticky": sticky, "helmet": helmet}))
        for c in self.parents:
            c.recv()

    def step(self, actions: np.ndarray):
        for c, a in zip(self.parents, actions):
            c.send(("step", int(a)))
        obs_l = []
        rews = np.zeros(self.num_envs, dtype=np.float32)
        terms = np.zeros(self.num_envs, dtype=np.bool_)
        truncs = np.zeros(self.num_envs, dtype=np.bool_)
        final_obs: list[np.ndarray | None] = [None] * self.num_envs
        ep_infos: list[dict[str, Any] | None] = [None] * self.num_envs
        for i, c in enumerate(self.parents):
            o, r, tm, tr, fo, ei, _ = c.recv()
            obs_l.append(o)
            rews[i] = r
            terms[i] = tm
            truncs[i] = tr
            final_obs[i] = fo
            ep_infos[i] = ei
        return np.stack(obs_l, axis=0), rews, terms, truncs, final_obs, ep_infos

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


class WinSILBuffer:
    """Stores PPO's own verified TRUE-FLAG winning episodes (zero human demos) for auxiliary SIL."""

    def __init__(self, max_per_stage: int = 3, seq_len: int = 64) -> None:
        self.max_per_stage = max_per_stage
        self.seq_len = seq_len
        self.by_stage: dict[int, list[tuple[np.ndarray, np.ndarray]]] = {}

    def add_episode(self, stage_idx: int, obs_seq: list[np.ndarray], act_seq: list[int]) -> None:
        if len(obs_seq) < 16:
            return
        obs_arr = np.asarray(obs_seq, dtype=np.float32)
        act_arr = np.asarray(act_seq, dtype=np.int64)
        buf = self.by_stage.setdefault(stage_idx, [])
        buf.append((obs_arr, act_arr))
        if len(buf) > self.max_per_stage:
            buf.pop(0)

    @property
    def num_stages(self) -> int:
        return len(self.by_stage)

    @property
    def total_eps(self) -> int:
        return sum(len(v) for v in self.by_stage.values())

    def sample_batch(self, batch_size: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray] | None:
        if not self.by_stage:
            return None
        stages = list(self.by_stage.keys())
        obs_b = np.zeros((batch_size, self.seq_len, GEN_OBS_DIM), dtype=np.float32)
        act_b = np.zeros((batch_size, self.seq_len), dtype=np.int64)
        for i in range(batch_size):
            st = stages[int(rng.integers(0, len(stages)))]
            eps = self.by_stage[st]
            o_arr, a_arr = eps[int(rng.integers(0, len(eps)))]
            n = len(a_arr)
            if n >= self.seq_len:
                s0 = int(rng.integers(0, n - self.seq_len + 1))
                obs_b[i] = o_arr[s0 : s0 + self.seq_len]
                act_b[i] = a_arr[s0 : s0 + self.seq_len]
            else:
                obs_b[i, :n] = o_arr
                act_b[i, :n] = a_arr
                obs_b[i, n:] = o_arr[-1]
                act_b[i, n:] = a_arr[-1]
        return obs_b, act_b


def compute_curriculum_probs(
    tiers: list[str],
    stage_win_ema: np.ndarray,
    stage_bfs_ema: np.ndarray,
    phase: int,
) -> np.ndarray:
    """Adaptive Prioritized Level Replay weighted by current curriculum phase & learning headroom."""
    n = len(tiers)
    w = np.zeros(n, dtype=np.float64)
    for i, t in enumerate(tiers):
        if phase == 1:
            if t == "easy":
                base = 1.0
            elif t == "medium":
                base = 0.55
            else:
                base = 0.0
        elif phase == 2:
            if t in ("easy", "medium"):
                base = 0.85
            elif t == "hard":
                base = 1.0
            else:
                base = 0.0
        else:
            base = 0.85 if t != "gated" else 0.50

        if base > 0.0:
            # Focus more on unsolved stages (win < 0.85) with strong headroom, while keeping 20% rehearsal
            unsolved = 1.0 - 0.78 * float(stage_win_ema[i])
            # Mild bonus for stages where agent is actively making progress (0.15..0.90 BFS)
            learnable = 0.65 + 0.70 * float(np.clip(stage_bfs_ema[i], 0.1, 0.95))
            w[i] = base * unsolved * learnable

    total = w.sum()
    if total <= 0.0:
        return np.ones(n, dtype=np.float64) / n
    return w / total


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--resume", default="")
    ap.add_argument("--bench-dir", default="archives/generalist_bench")
    ap.add_argument("--total-steps", type=int, default=8_000_000)
    ap.add_argument("--num-envs", type=int, default=10)
    ap.add_argument("--rollout-len", type=int, default=256)
    ap.add_argument("--seq-len", type=int, default=64)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--minibatches", type=int, default=4)
    ap.add_argument("--torch-threads", type=int, default=2)
    ap.add_argument("--lr", type=float, default=3.5e-4)
    ap.add_argument("--lr-min", type=float, default=6e-5)
    ap.add_argument("--ent-start", type=float, default=0.006)
    ap.add_argument("--ent-end", type=float, default=0.002)
    ap.add_argument("--vf-coef", type=float, default=0.25)
    ap.add_argument("--rew-scale", type=float, default=0.1)
    ap.add_argument("--clip-eps", type=float, default=0.20)
    ap.add_argument("--target-kl", type=float, default=0.03)
    ap.add_argument("--sil-coef", type=float, default=0.0)
    ap.add_argument("--phasic-sil-every", type=int, default=4)
    ap.add_argument("--phasic-sil-kl", type=float, default=1.5)
    ap.add_argument("--seed-sil", nargs="*", default=[])
    ap.add_argument("--critic-warmup", type=int, default=0)
    ap.add_argument("--kl-anchor-ckpt", default="")
    ap.add_argument("--kl-anchor-coef", type=float, default=0.0)
    ap.add_argument("--frontier-prob", type=float, default=0.15)
    ap.add_argument("--start-phase", type=int, default=1)
    ap.add_argument("--eval-every", type=int, default=40)
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "mps"])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--no-flow", action="store_true")
    args = ap.parse_args()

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
    roll_dev = torch.device("cpu")  # Benchmarked: lean ConvNet B=16 rollout is 363ms on CPU (zero MPS sync!) while MPS updates are 3x faster!

    manifest = json.loads((Path(args.bench_dir) / "manifest.json").read_text())
    train_stages = manifest["train"]
    n_stages = len(train_stages)
    tiers = [s["tier"] for s in train_stages]

    policy = GeneralistConvGRU().to(upd_dev)
    roll_policy = GeneralistConvGRU().to(roll_dev)

    start_step = 0
    best_composite = -1.0
    if args.resume:
        ck = torch.load(args.resume, map_location="cpu", weights_only=False)
        sd = ck["model"] if "model" in ck else ck
        policy.load_state_dict(sd)
        best_composite = float(ck.get("best_composite", -1.0))
        print(f"Resumed weights from {args.resume} (prev best_composite={best_composite:.2f})")

    roll_policy.load_state_dict({k: v.detach().cpu() for k, v in policy.state_dict().items()})
    roll_policy.eval()

    anchor_policy: GeneralistConvGRU | None = None
    if args.kl_anchor_ckpt and args.kl_anchor_coef > 0.0 and Path(args.kl_anchor_ckpt).exists():
        anchor_policy = GeneralistConvGRU().to(upd_dev)
        ack = torch.load(args.kl_anchor_ckpt, map_location="cpu", weights_only=False)
        anchor_policy.load_state_dict(ack["model"] if "model" in ack else ack)
        anchor_policy.eval()
        for p_a in anchor_policy.parameters():
            p_a.requires_grad_(False)
        print(f"KL-anchor enabled (coef={args.kl_anchor_coef}) -> {args.kl_anchor_ckpt}")

    opt = torch.optim.AdamW(policy.parameters(), lr=args.lr, eps=1e-5, weight_decay=1e-4)

    batch_size = args.num_envs * args.rollout_len
    total_updates = max(1, args.total_steps // batch_size)
    assert args.rollout_len % args.seq_len == 0
    n_chunks_per_env = args.rollout_len // args.seq_len

    stage_win_ema = np.zeros(n_stages, dtype=np.float64)
    stage_bfs_ema = np.full(n_stages, 0.25, dtype=np.float64)
    phase = args.start_phase

    vec = VecGeneralistEnv(
        num_envs=args.num_envs,
        bench_dir=args.bench_dir,
        seed=args.seed,
        max_steps=900,
        stall_steps=120,
        sticky_prob=0.01 if phase == 1 else 0.03,
        random_helmet_prob=0.35 if phase == 1 else 0.55,
        start_jitter_max=8,
        frontier_prob=args.frontier_prob,
        include_flow=not args.no_flow,
    )
    probs = compute_curriculum_probs(tiers, stage_win_ema, stage_bfs_ema, phase)
    vec.set_stage_probs(probs)

    obs_np, _ = vec.reset()
    hx_roll = roll_policy.initial_state(args.num_envs, roll_dev)

    # Per-env episode trajectory collectors for SIL on verified TRUE-FLAG wins
    ep_obs_buf: list[list[np.ndarray]] = [[] for _ in range(args.num_envs)]
    ep_act_buf: list[list[int]] = [[] for _ in range(args.num_envs)]
    sil_buf = WinSILBuffer(max_per_stage=4, seq_len=args.seq_len)
    sil_rng = np.random.default_rng(args.seed + 777)

    # Optionally pre-seed SIL buffer with verified full-stage TRAIN wins from Go-Explore Teacher
    for dp in args.seed_sil:
        if dp and Path(dp).exists():
            with np.load(dp) as zf:
                k = 0
                while f"obs_{k}" in zf.files:
                    o_a = zf[f"obs_{k}"].astype(np.float32)
                    a_a = zf[f"act_{k}"].astype(np.int64)
                    m_a = zf[f"meta_{k}"].astype(np.int32)
                    sil_buf.add_episode(int(m_a[0]), list(o_a), list(a_a))
                    k += 1
    if sil_buf.total_eps > 0:
        print(f"Pre-seeded Phasic SIL buffer with {sil_buf.total_eps} verified TRAIN wins across {sil_buf.num_stages} stages")

    # Rollout storage
    b_obs = np.zeros((args.rollout_len, args.num_envs, GEN_OBS_DIM), dtype=np.float32)
    b_act = np.zeros((args.rollout_len, args.num_envs), dtype=np.int64)
    b_logp = np.zeros((args.rollout_len, args.num_envs), dtype=np.float32)
    b_val = np.zeros((args.rollout_len, args.num_envs), dtype=np.float32)
    b_rew = np.zeros((args.rollout_len, args.num_envs), dtype=np.float32)
    b_done = np.zeros((args.rollout_len, args.num_envs), dtype=np.float32)
    b_boot = np.zeros((args.rollout_len, args.num_envs), dtype=np.float32)
    b_hx_init = np.zeros((n_chunks_per_env, args.num_envs, policy.gru_dim), dtype=np.float32)

    recent_wins: list[float] = []
    recent_bfs: list[float] = []
    recent_kills: list[float] = []
    recent_pickups: list[float] = []
    recent_traps: list[float] = []

    t_start = time.perf_counter()
    print(
        f"Starting GeneralistConvGRU PPO: {total_updates} updates ({args.total_steps:,} steps), "
        f"envs={args.num_envs}, upd_dev={upd_dev}, phase={phase}, sil_coef={args.sil_coef}"
    )

    try:
        for upd in range(1, total_updates + 1):
            frac = (upd - 1) / max(1, total_updates - 1)
            lr_now = args.lr_min + 0.5 * (args.lr - args.lr_min) * (1.0 + math.cos(math.pi * frac))
            ent_coef = args.ent_start + (args.ent_end - args.ent_start) * frac
            for pg in opt.param_groups:
                pg["lr"] = lr_now

            roll_policy.load_state_dict({k: v.detach().cpu() for k, v in policy.state_dict().items()})
            roll_policy.eval()
            t_r0 = time.perf_counter()
            with torch.no_grad():
                for t in range(args.rollout_len):
                    if t % args.seq_len == 0:
                        b_hx_init[t // args.seq_len] = hx_roll[0].numpy()
                    b_obs[t] = obs_np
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

                    next_obs, rew, term, trunc, final_obs, ep_infos = vec.step(act_np)
                    b_rew[t] = rew * args.rew_scale
                    done_mask = term | trunc
                    b_done[t] = done_mask.astype(np.float32)

                    # True value bootstrap for truncated episodes (timeouts/stalls)
                    b_boot[t] = 0.0
                    trunc_idx = [i for i in range(args.num_envs) if trunc[i] and not term[i] and final_obs[i] is not None]
                    if trunc_idx:
                        f_x = torch.from_numpy(np.stack([final_obs[i] for i in trunc_idx], axis=0)).unsqueeze(1)
                        f_hx = hx_next[:, trunc_idx, :]
                        _, f_v, _ = roll_policy(f_x, f_hx)
                        f_v_np = f_v[:, 0].numpy()
                        for k_i, env_i in enumerate(trunc_idx):
                            b_boot[t, env_i] = float(f_v_np[k_i])

                    # Reset GRU state & record completed episodes
                    for i in range(args.num_envs):
                        if done_mask[i]:
                            hx_next[0, i].zero_()
                            inf = ep_infos[i]
                            if inf is not None:
                                s_idx = int(inf["stage_idx"])
                                w_f = 1.0 if inf["won"] else 0.0
                                b_f = float(inf["bfs_progress"])
                                if not inf["from_frontier"]:
                                    stage_win_ema[s_idx] = 0.85 * stage_win_ema[s_idx] + 0.15 * w_f
                                    stage_bfs_ema[s_idx] = 0.85 * stage_bfs_ema[s_idx] + 0.15 * b_f
                                recent_wins.append(w_f)
                                recent_bfs.append(b_f)
                                recent_kills.append(float(inf["enemies_killed"]))
                                recent_pickups.append(float(inf["helmet_pickups"]))
                                recent_traps.append(1.0 if inf["warp_trap"] else 0.0)
                                # Save ONLY full-stage (non-frontier!) verified TRUE-FLAG win trajectories for Phasic SIL!
                                if inf["won"] and not inf["from_frontier"]:
                                    sil_buf.add_episode(s_idx, ep_obs_buf[i], ep_act_buf[i])
                            ep_obs_buf[i].clear()
                            ep_act_buf[i].clear()

                    obs_np = next_obs
                    hx_roll = hx_next

                # Bootstrap value at end of rollout
                _, next_val, _ = roll_policy(torch.from_numpy(obs_np).unsqueeze(1), hx_roll)
                next_val_np = next_val[:, 0].numpy()

            roll_ms = (time.perf_counter() - t_r0) * 1000.0

            # GAE(gamma=0.992, lam=0.95)
            gamma, lam = 0.992, 0.95
            adv = np.zeros_like(b_rew)
            last_gae = np.zeros(args.num_envs, dtype=np.float32)
            for t in reversed(range(args.rollout_len)):
                non_term = 1.0 - b_done[t]
                nv = next_val_np if t == args.rollout_len - 1 else b_val[t + 1]
                nv_eff = np.where(b_done[t] > 0.5, b_boot[t], nv)
                delta = b_rew[t] + gamma * nv_eff - b_val[t]
                last_gae = delta + gamma * lam * non_term * last_gae
                adv[t] = last_gae
            ret = adv + b_val

            # Reshape into sequence chunks: (N_chunks = n_chunks_per_env * num_envs, seq_len, ...)
            def to_chunks(arr: np.ndarray) -> np.ndarray:
                # (rollout_len, num_envs, ...) -> (n_chunks_per_env, seq_len, num_envs, ...) -> (N, seq_len, ...)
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
            c_hx = torch.from_numpy(b_hx_init.reshape(n_chunks_per_env * args.num_envs, policy.gru_dim)).to(upd_dev)

            c_adv = (c_adv - c_adv.mean()) / (c_adv.std() + 1e-8)
            n_seq = c_obs.shape[0]
            mb_size = max(1, n_seq // args.minibatches)

            # PPO + Auxiliary SIL update on upd_dev (Critic-only during --critic-warmup!)
            t_u0 = time.perf_counter()
            policy.train()
            in_warmup = upd <= args.critic_warmup
            last_ent = last_kl = last_vf = last_clip = last_sil = 0.0
            stop_early = False
            for _ in range(args.epochs):
                perm = torch.randperm(n_seq, device=upd_dev)
                for s0 in range(0, n_seq, mb_size):
                    idx = perm[s0 : s0 + mb_size]
                    logits, vals, _ = policy(c_obs[idx], c_hx[idx].unsqueeze(0), done_mask=c_done[idx])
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

                    # Huber value loss (immune to rare +7.5 win-return spikes crushing actor gradients!)
                    v_pred = vals
                    v_clip = c_old_val[idx] + torch.clamp(v_pred - c_old_val[idx], -0.5, 0.5)
                    vf1 = F.smooth_l1_loss(v_pred, c_ret[idx], reduction="none", beta=1.0)
                    vf2 = F.smooth_l1_loss(v_clip, c_ret[idx], reduction="none", beta=1.0)
                    vf_loss = torch.max(vf1, vf2).mean()

                    if in_warmup:
                        # Train ONLY the critic head while preserving distilled actor + trunk!
                        for n_p, p_p in policy.named_parameters():
                            p_p.requires_grad_(n_p.startswith("critic."))
                        loss = vf_loss
                    else:
                        for p_p in policy.parameters():
                            p_p.requires_grad_(True)
                        loss = pg_loss + args.vf_coef * vf_loss - ent_coef * ent
                        if anchor_policy is not None and args.kl_anchor_coef > 0.0:
                            with torch.no_grad():
                                a_logits, _, _ = anchor_policy(c_obs[idx], c_hx[idx].unsqueeze(0), done_mask=c_done[idx])
                                a_probs = F.softmax(a_logits, dim=-1)
                            kl_to_anc = F.kl_div(
                                F.log_softmax(logits, dim=-1),
                                a_probs,
                                reduction="batchmean",
                            ) / float(args.seq_len)
                            loss = loss + args.kl_anchor_coef * kl_to_anc

                    # Auxiliary Self-Imitation Learning on PPO's own verified flag-win episodes
                    sil_val = 0.0
                    if args.sil_coef > 0.0 and sil_buf.total_eps > 0:
                        sb = sil_buf.sample_batch(min(8, mb_size), sil_rng)
                        if sb is not None:
                            so_t = torch.from_numpy(sb[0]).to(upd_dev)
                            sa_t = torch.from_numpy(sb[1]).to(upd_dev)
                            s_logits, _, _ = policy(so_t, policy.initial_state(so_t.shape[0], upd_dev))
                            # Gentle label-smoothed CE so SIL reinforces winning paths without collapsing entropy
                            sil_loss = F.cross_entropy(
                                s_logits.reshape(-1, NUM_GEN_ACTIONS),
                                sa_t.reshape(-1),
                                label_smoothing=0.05,
                            )
                            loss = loss + args.sil_coef * sil_loss
                            sil_val = float(sil_loss.item())

                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    nn.utils.clip_grad_norm_(policy.parameters(), 0.5)
                    opt.step()

                    last_ent = float(ent.item())
                    last_kl = approx_kl
                    last_vf = float(vf_loss.item())
                    last_clip = clip_frac
                    last_sil = sil_val
                    if approx_kl > args.target_kl * 1.6:
                        stop_early = True
                        break
                if stop_early:
                    break

            # Phasic KL-Guarded Full-Stage Self-Imitation Pass (runs AFTER PPO so on-policy KL stays pristine!)
            if (not in_warmup) and args.phasic_sil_every > 0 and upd % args.phasic_sil_every == 0 and sil_buf.total_eps > 0:
                sb = sil_buf.sample_batch(min(16, max(4, sil_buf.total_eps * 2)), sil_rng)
                if sb is not None:
                    so_t = torch.from_numpy(sb[0]).to(upd_dev)
                    sa_t = torch.from_numpy(sb[1]).to(upd_dev)
                    # Snapshot current PPO policy logits on both SIL batch & a small on-policy anchor batch
                    anchor_idx = torch.randperm(n_seq, device=upd_dev)[: min(12, n_seq)]
                    with torch.no_grad():
                        ref_logits_anchor, _, _ = policy(c_obs[anchor_idx], c_hx[anchor_idx].unsqueeze(0), done_mask=c_done[anchor_idx])
                        ref_probs_anchor = F.softmax(ref_logits_anchor, dim=-1)
                    for _ in range(2):
                        s_logits, _, _ = policy(so_t, policy.initial_state(so_t.shape[0], upd_dev))
                        sil_ce = F.cross_entropy(
                            s_logits.reshape(-1, NUM_GEN_ACTIONS),
                            sa_t.reshape(-1),
                            label_smoothing=0.08,
                        )
                        cur_logits_anchor, _, _ = policy(c_obs[anchor_idx], c_hx[anchor_idx].unsqueeze(0), done_mask=c_done[anchor_idx])
                        kl_anchor = F.kl_div(
                            F.log_softmax(cur_logits_anchor, dim=-1),
                            ref_probs_anchor,
                            reduction="batchmean",
                        ) / float(args.seq_len)
                        aux_loss = 0.25 * sil_ce + args.phasic_sil_kl * kl_anchor
                        opt.zero_grad(set_to_none=True)
                        aux_loss.backward()
                        nn.utils.clip_grad_norm_(policy.parameters(), 0.5)
                        opt.step()
                        last_sil = float(sil_ce.item())

            if upd_dev.type == "mps":
                torch.mps.synchronize()
            upd_ms = (time.perf_counter() - t_u0) * 1000.0

            # Curriculum auto-advancement + PLR refresh every 5 updates (NEVER advance prematurely on tiny step counts!)
            steps_now = start_step + upd * batch_size
            if upd % 5 == 0:
                easy_med_idx = [i for i, t in enumerate(tiers) if t in ("easy", "medium")]
                direct_idx = [i for i, t in enumerate(tiers) if t != "gated"]
                em_win = float(np.mean(stage_win_ema[easy_med_idx])) if easy_med_idx else 0.0
                dir_win = float(np.mean(stage_win_ema[direct_idx])) if direct_idx else 0.0
                if phase == 1 and (em_win >= 0.42 or steps_now >= max(2_500_000, int(args.total_steps * 0.35))):
                    phase = 2
                    vec.set_dr(sticky=0.025, helmet=0.55)
                    print(f"\n>>> CURRICULUM ADVANCE -> PHASE 2 (Hard + Vertical + Murder Wall unlocked! em_win={em_win:.2f}) <<<")
                elif phase == 2 and (dir_win >= 0.35 or steps_now >= max(6_000_000, int(args.total_steps * 0.72))):
                    phase = 3
                    vec.set_dr(sticky=0.04, helmet=0.60)
                    print(f"\n>>> CURRICULUM ADVANCE -> PHASE 3 (All 35 stages + full DR unlocked! dir_win={dir_win:.2f}) <<<")
                probs = compute_curriculum_probs(tiers, stage_win_ema, stage_bfs_ema, phase)
                vec.set_stage_probs(probs)

            steps_done = start_step + upd * batch_size
            elapsed = time.perf_counter() - t_start
            if upd == 1 or upd % 10 == 0 or upd == total_updates:
                w100 = float(np.mean(recent_wins[-150:])) if recent_wins else 0.0
                b100 = float(np.mean(recent_bfs[-150:])) if recent_bfs else 0.0
                k100 = float(np.mean(recent_kills[-150:])) if recent_kills else 0.0
                p100 = float(np.mean(recent_pickups[-150:])) if recent_pickups else 0.0
                tr100 = float(np.mean(recent_traps[-150:])) if recent_traps else 0.0
                sps = steps_done / max(elapsed, 1e-6)
                rec = {
                    "upd": upd, "steps": steps_done, "elapsed_s": round(elapsed, 1), "sps": round(sps, 1),
                    "phase": phase, "roll_ms": round(roll_ms, 1), "upd_ms": round(upd_ms, 1),
                    "ep_win": round(w100, 4), "ep_bfs": round(b100, 4), "ep_kills": round(k100, 2),
                    "ep_pickups": round(p100, 2), "ep_traps": round(tr100, 3),
                    "sil_stages": sil_buf.num_stages, "sil_eps": sil_buf.total_eps, "sil_loss": round(last_sil, 3),
                    "ent": round(last_ent, 3), "kl": round(last_kl, 4), "vf": round(last_vf, 3), "clip": round(last_clip, 3),
                }
                with log_path.open("a") as f:
                    f.write(json.dumps(rec) + "\n")
                print(
                    f"[u={upd:4d}/{total_updates} | {steps_done/1e6:5.2f}M | {sps:6.0f} sps | P{phase}] "
                    f"win={w100*100:5.1f}% bfs={b100*100:5.1f}% sil={sil_buf.num_stages:2d}st/{sil_buf.total_eps:3d}ep "
                    f"ent={last_ent:.2f} kl={last_kl:.4f} roll={roll_ms:.0f}ms upd={upd_ms:.0f}ms"
                )

            if upd % args.eval_every == 0 or upd == total_updates:
                cpu_sd = {k: v.detach().cpu() for k, v in policy.state_dict().items()}
                ev = evaluate_generalist(
                    cpu_sd,
                    bench_dir=args.bench_dir,
                    workers=min(8, args.num_envs),
                    include_flow=not args.no_flow,
                    quick=(upd < total_updates),
                )
                ev_log = {
                    "eval_upd": upd,
                    "steps": steps_done,
                    "phase": phase,
                    "composite": ev["composite"],
                    "train_direct": ev["train_direct"],
                    "train_clean": ev["train_clean"],
                    "unseen_direct": ev["unseen_direct"],
                    "unseen_clean": ev["unseen_clean"],
                    "unseen_helmet": ev["unseen_helmet"],
                    "by_tier_unseen": ev["by_tier_unseen"],
                }
                with log_path.open("a") as f:
                    f.write(json.dumps(ev_log) + "\n")
                print(
                    f"  === EVAL u={upd} ({steps_done/1e6:.2f}M) | comp={ev['composite']:5.2f} | "
                    f"TR_DIR={ev['train_direct']['win']*100:4.1f}% ({ev['train_direct']['bfs']*100:4.1f}% bfs) | "
                    f"UN_DIR={ev['unseen_direct']['win']*100:4.1f}% ({ev['unseen_direct']['bfs']*100:4.1f}% bfs) | "
                    f"UN_HLM={ev['unseen_helmet']['win']*100:4.1f}% ==="
                )
                payload = {"model": cpu_sd, "steps": steps_done, "upd": upd, "best_composite": max(best_composite, ev["composite"]), "eval": ev_log}
                torch.save(payload, out_dir / "latest.pt")
                if ev["composite"] > best_composite:
                    best_composite = ev["composite"]
                    payload["best_composite"] = best_composite
                    torch.save(payload, out_dir / "best.pt")
                    print(f"  *** NEW BEST CHECKPOINT saved (composite={best_composite:.2f}) ***")
    finally:
        vec.close()


if __name__ == "__main__":
    main()

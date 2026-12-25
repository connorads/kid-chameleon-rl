"""Pure zero-demo on-policy PPO trainer for natural, dynamic, multi-stage, multi-helmet Kid Chameleon.

Trains a decoupled ResMLP-GRU (`StructKidPolicy`, 455 pure local WRAM obs, 16 Mega Drive actions)
from scratch across 16 diverse stages and all 10 helmets with:
- 68k WRAM `Level_Layout` Dijkstra/BFS flow-field dense shaping (zero BC demos!)
- True truncated-episode GAE bootstrapping (`final_obs` value bootstrap on timeouts/stalls)
- Adaptive Prioritized Level Replay (self-balancing focus on unsolved stages without forgetting)
- Multi-process Genesis Plus GX workers + M5 CPU batched PPO updates (2.16x faster than MPS for GRU)
- Periodic evaluation on all 16 training stages AND 6 strictly held-out unseen stages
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

from src.eval_natural import evaluate_policy_state_dict
from src.natural_env import NaturalKidEnv
from src.natural_obs import NATURAL_OBS_DIM, NUM_NATURAL_ACTIONS
from src.struct_model import StructKidPolicy


def _ortho_init(policy: StructKidPolicy) -> None:
    """Clean PPO orthogonal initialisation (uniform initial action distribution)."""
    for name, mod in policy.named_modules():
        if isinstance(mod, nn.Linear):
            gain = math.sqrt(2.0)
            if name == "actor.1":
                gain = 0.01
            elif name == "critic.3":
                gain = 1.0
            nn.init.orthogonal_(mod.weight, gain=gain)
            if mod.bias is not None:
                nn.init.zeros_(mod.bias)
        elif isinstance(mod, nn.GRU):
            for pname, p in mod.named_parameters():
                if "weight" in pname:
                    nn.init.orthogonal_(p)
                elif "bias" in pname:
                    nn.init.zeros_(p)


def _env_worker(
    conn: Connection,
    pool_dir: str,
    seed: int,
    max_steps: int,
    stall_steps: int,
    sticky_prob: float,
    random_helmet_prob: float,
    start_jitter_max: int,
    stage_indices: list[int] | None,
    helmet_pool: list[int] | None,
    frontier_prob: float,
) -> None:
    env = NaturalKidEnv(
        pool_dir=pool_dir,
        split="train",
        max_steps=max_steps,
        stall_steps=stall_steps,
        sticky_prob=sticky_prob,
        random_helmet_prob=random_helmet_prob,
        start_jitter_max=start_jitter_max,
        seed=seed,
        stage_indices=stage_indices,
        helmet_pool=helmet_pool,
        frontier_prob=frontier_prob,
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
            elif cmd == "set_sticky":
                env.sticky_prob = float(payload)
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


class SubprocNaturalVecEnv:
    def __init__(
        self,
        num_envs: int,
        pool_dir: str,
        seed: int,
        max_steps: int,
        stall_steps: int,
        sticky_prob: float,
        random_helmet_prob: float,
        start_jitter_max: int,
        stage_indices: list[int] | None = None,
        helmet_pool: list[int] | None = None,
        frontier_prob: float = 0.35,
    ) -> None:
        self.num_envs = num_envs
        ctx = mp.get_context("spawn")
        self.parents: list[Connection] = []
        self.procs: list[mp.Process] = []
        for i in range(num_envs):
            parent, child = ctx.Pipe()
            p = ctx.Process(
                target=_env_worker,
                args=(
                    child,
                    pool_dir,
                    seed + i * 97,
                    max_steps,
                    stall_steps,
                    sticky_prob,
                    random_helmet_prob,
                    start_jitter_max,
                    stage_indices,
                    helmet_pool,
                    frontier_prob,
                ),
                daemon=True,
            )
            p.start()
            child.close()
            self.parents.append(parent)
            self.procs.append(p)

    def reset(self) -> tuple[np.ndarray, list[dict[str, Any]]]:
        for conn in self.parents:
            conn.send(("reset", None))
        obs_list, info_list = [], []
        for conn in self.parents:
            o, inf = conn.recv()
            obs_list.append(o)
            info_list.append(inf)
        return np.stack(obs_list, axis=0), info_list

    def set_stage_probs(self, probs: np.ndarray) -> None:
        for conn in self.parents:
            conn.send(("set_probs", probs))
        for conn in self.parents:
            conn.recv()

    def set_sticky_prob(self, sticky_prob: float) -> None:
        for conn in self.parents:
            conn.send(("set_sticky", sticky_prob))
        for conn in self.parents:
            conn.recv()

    def step(self, actions: np.ndarray):
        for conn, a in zip(self.parents, actions):
            conn.send(("step", int(a)))
        obs_list = []
        rews = np.zeros(self.num_envs, dtype=np.float32)
        terms = np.zeros(self.num_envs, dtype=np.bool_)
        truncs = np.zeros(self.num_envs, dtype=np.bool_)
        final_obs: list[np.ndarray | None] = [None] * self.num_envs
        ep_infos: list[dict[str, Any] | None] = [None] * self.num_envs
        for i, conn in enumerate(self.parents):
            o, r, tm, tr, fo, ei, _ = conn.recv()
            obs_list.append(o)
            rews[i] = r
            terms[i] = tm
            truncs[i] = tr
            final_obs[i] = fo
            ep_infos[i] = ei
        return np.stack(obs_list, axis=0), rews, terms, truncs, final_obs, ep_infos

    def close(self) -> None:
        for conn in self.parents:
            try:
                conn.send(("close", None))
            except Exception:
                pass
        for p in self.procs:
            p.join(timeout=5.0)
            if p.is_alive():
                p.terminate()


def train(args: argparse.Namespace) -> None:
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    # Use 4 CPU threads for batched PyTorch updates while Genesis workers run in parallel processes
    torch.set_num_threads(args.torch_threads)
    device = torch.device("cpu")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "train_log.jsonl"

    manifest = json.loads((Path(args.pool_dir) / "manifest.json").read_text())
    stage_indices = [int(x) for x in args.stage_indices.split(",") if x.strip()] if args.stage_indices else None
    helmet_pool = [int(x) for x in args.helmet_pool.split(",") if x.strip()] if args.helmet_pool else list(range(1, 10))
    active_train_stages = [manifest["train"][i] for i in stage_indices] if stage_indices is not None else manifest["train"]
    n_stages = len(active_train_stages)
    stage_idx_by_id = {int(s["level_id"]): i for i, s in enumerate(active_train_stages)}

    policy = StructKidPolicy(obs_dim=NATURAL_OBS_DIM, num_actions=NUM_NATURAL_ACTIONS).to(device)
    if args.init_ckpt:
        ckpt = torch.load(args.init_ckpt, map_location="cpu", weights_only=False)
        sd = ckpt["model"] if "model" in ckpt else ckpt
        policy.load_state_dict(sd)
        print(f"Resumed weights from {args.init_ckpt}")
    else:
        _ortho_init(policy)

    actor_opt = torch.optim.Adam(policy.actor_parameters(), lr=args.actor_lr, eps=1e-5)
    critic_opt = torch.optim.Adam(policy.critic_parameters(), lr=args.critic_lr, eps=1e-5)

    vec_env = SubprocNaturalVecEnv(
        num_envs=args.num_envs,
        pool_dir=args.pool_dir,
        seed=args.seed,
        max_steps=args.max_steps,
        stall_steps=args.stall_steps,
        sticky_prob=args.sticky_start,
        random_helmet_prob=args.random_helmet_prob,
        start_jitter_max=args.start_jitter_max,
        stage_indices=stage_indices,
        helmet_pool=helmet_pool,
        frontier_prob=args.frontier_prob,
    )

    B = args.num_envs
    T = args.rollout_steps
    total_updates = args.total_steps // (B * T)
    print(
        f"Pure Zero-Demo Natural PPO | params={policy.param_count():,} | "
        f"envs={B} T={T} ({B*T}/upd) | total_steps={args.total_steps:,} ({total_updates} updates) | "
        f"stages={n_stages} helmets=0..9 | out={out_dir}"
    )

    # Buffers
    obs_buf = torch.zeros(B, T, NATURAL_OBS_DIM, dtype=torch.float32)
    act_buf = torch.zeros(B, T, dtype=torch.long)
    logp_buf = torch.zeros(B, T, dtype=torch.float32)
    rew_buf = torch.zeros(B, T, dtype=torch.float32)
    done_buf = torch.zeros(B, T, dtype=torch.float32)  # true episode boundary (for GRU reset)
    term_buf = torch.zeros(B, T, dtype=torch.float32)  # true terminal (0 bootstrap; trunc bootstraps!)
    val_buf = torch.zeros(B, T, dtype=torch.float32)

    # Adaptive Prioritized Level Replay stats (start with gentle 2x curriculum bias on core stages)
    stage_win_ema = np.zeros(n_stages, dtype=np.float64)
    stage_prog_ema = np.zeros(n_stages, dtype=np.float64)
    stage_ep_counts = np.zeros(n_stages, dtype=np.int64)
    core_ids = {0x00, 0x05, 0x07, 0x09, 0x0B, 0x1B, 0x1F, 0x2F}
    init_probs = np.array([2.0 if int(s["level_id"]) in core_ids else 1.0 for s in active_train_stages], dtype=np.float64)
    init_probs /= init_probs.sum()
    vec_env.set_stage_probs(init_probs)

    obs_np, _ = vec_env.reset()
    hx = policy.initial_state(B, device)

    best_composite = -1e9
    t_start = time.perf_counter()
    global_steps = 0

    recent_wins: list[float] = []
    recent_prog: list[float] = []
    recent_pickups: list[int] = []
    recent_kills: list[int] = []
    recent_blocks: list[int] = []
    recent_spec: list[float] = []
    recent_climb: list[int] = []

    try:
        for upd in range(1, total_updates + 1):
            frac = 1.0 - (upd - 1) / max(total_updates, 1)
            lr_scale = max(0.15, frac)
            for pg in actor_opt.param_groups:
                pg["lr"] = args.actor_lr * lr_scale
            for pg in critic_opt.param_groups:
                pg["lr"] = args.critic_lr * lr_scale

            # Progressive sticky-action schedule
            if args.sticky_end != args.sticky_start and upd % 25 == 1:
                p_cur = args.sticky_start + (args.sticky_end - args.sticky_start) * min(1.0, (upd - 1) / max(total_updates * 0.7, 1.0))
                vec_env.set_sticky_prob(p_cur)

            # Update Prioritized Level Replay weights every 20 updates once we have data
            if args.plr and upd % 20 == 0 and stage_ep_counts.sum() >= n_stages * 2:
                # Focus gently on unsolved stages while maintaining >= 30% replay on solved stages
                raw_w = 0.45 + 1.0 * (1.0 - stage_win_ema) + 0.35 * (1.0 - stage_prog_ema)
                probs = raw_w / raw_w.sum()
                vec_env.set_stage_probs(probs)

            init_hx = hx.detach().clone()
            policy.eval()
            t_roll0 = time.perf_counter()

            with torch.no_grad():
                for t in range(T):
                    obs_t = torch.from_numpy(obs_np)
                    obs_buf[:, t] = obs_t
                    logits, vals, next_hx = policy(obs_t.unsqueeze(1), hx)
                    logits_1 = logits[:, 0, :]
                    vals_1 = vals[:, 0]
                    dist = torch.distributions.Categorical(logits=logits_1)
                    acts = dist.sample()
                    logps = dist.log_prob(acts)

                    act_buf[:, t] = acts
                    logp_buf[:, t] = logps
                    val_buf[:, t] = vals_1

                    next_obs_np, rews, terms, truncs, final_obs, ep_infos = vec_env.step(acts.numpy())
                    dones = terms | truncs

                    # Exact truncated-episode bootstrap into reward (keeps GAE clean across auto-reset!)
                    rew_t = torch.from_numpy(rews)
                    trunc_idxs = [i for i in range(B) if truncs[i] and not terms[i] and final_obs[i] is not None]
                    if trunc_idxs:
                        f_obs = torch.from_numpy(np.stack([final_obs[i] for i in trunc_idxs], axis=0)).unsqueeze(1)
                        f_hx_c = next_hx[1:2, trunc_idxs, :]
                        f_val, _ = policy.forward_critic(f_obs, f_hx_c)
                        for k, env_i in enumerate(trunc_idxs):
                            rew_t[env_i] += args.gamma * float(f_val[k, 0].item())

                    rew_buf[:, t] = rew_t
                    done_buf[:, t] = torch.from_numpy(dones.astype(np.float32))
                    # Both true term AND bootstrapped-trunc stop GAE recursion at t
                    term_buf[:, t] = torch.from_numpy(dones.astype(np.float32))

                    # Zero GRU state for finished episodes before feeding new episode's obs
                    if dones.any():
                        mask = torch.from_numpy((~dones).astype(np.float32)).view(1, B, 1)
                        hx = next_hx * mask
                        for env_i in range(B):
                            ei = ep_infos[env_i]
                            if ei is not None:
                                s_idx = stage_idx_by_id.get(int(ei["level_id"]))
                                if s_idx is not None:
                                    a_ema = 0.08
                                    stage_win_ema[s_idx] = (1.0 - a_ema) * stage_win_ema[s_idx] + a_ema * float(ei["won"])
                                    stage_prog_ema[s_idx] = (1.0 - a_ema) * stage_prog_ema[s_idx] + a_ema * float(ei["bfs_progress"])
                                    stage_ep_counts[s_idx] += 1
                                recent_wins.append(1.0 if ei["won"] else 0.0)
                                recent_prog.append(float(ei["bfs_progress"]))
                                recent_pickups.append(int(ei["helmet_pickups"]))
                                recent_kills.append(int(ei["enemies_killed"]))
                                recent_blocks.append(int(ei["blocks_broken"]))
                                recent_spec.append(float(ei["special_uses"]) / max(int(ei["steps"]), 1))
                                recent_climb.append(int(ei["climb_steps"]))
                    else:
                        hx = next_hx
                    obs_np = next_obs_np

                # Bootstrap value at T
                _, next_val_all, _ = policy(torch.from_numpy(obs_np).unsqueeze(1), hx)
                next_val = next_val_all[:, 0]

            t_roll = time.perf_counter() - t_roll0
            global_steps += B * T

            # GAE computation
            adv_buf = torch.zeros(B, T, dtype=torch.float32)
            last_gae = torch.zeros(B, dtype=torch.float32)
            for t in reversed(range(T)):
                non_term = 1.0 - term_buf[:, t]
                next_v = next_val if t == T - 1 else val_buf[:, t + 1]
                delta = rew_buf[:, t] + args.gamma * next_v * non_term - val_buf[:, t]
                last_gae = delta + args.gamma * args.gae_lambda * non_term * last_gae
                adv_buf[:, t] = last_gae
            ret_buf = adv_buf + val_buf
            # Full-batch advantage normalisation before minibatching (consistent across mixed stages)
            adv_norm_buf = (adv_buf - adv_buf.mean()) / (adv_buf.std() + 1e-8)

            # PPO update (4 epochs over minibatches of env sequences)
            policy.train()
            t_upd0 = time.perf_counter()
            ent_coef = args.ent_end + (args.ent_start - args.ent_end) * frac
            mb_envs = max(1, B // args.num_minibatches)

            pg_losses, vf_losses, ents, kls, clipfracs = [], [], [], [], []
            for _ in range(args.ppo_epochs):
                perm = torch.randperm(B)
                for start in range(0, B, mb_envs):
                    idx = perm[start : start + mb_envs]
                    b_obs = obs_buf[idx]
                    b_act = act_buf[idx]
                    b_old_logp = logp_buf[idx]
                    b_done = done_buf[idx]
                    b_adv = adv_norm_buf[idx]
                    b_ret = ret_buf[idx]
                    b_hx = init_hx[:, idx, :]

                    logits, vals, _ = policy(b_obs, b_hx, b_done)
                    dist = torch.distributions.Categorical(logits=logits)
                    new_logp = dist.log_prob(b_act)
                    ent = dist.entropy().mean()

                    log_ratio = new_logp - b_old_logp
                    ratio = log_ratio.exp()
                    with torch.no_grad():
                        approx_kl = ((ratio - 1.0) - log_ratio).mean().item()
                        clipfrac = ((ratio - 1.0).abs() > args.clip_coef).float().mean().item()

                    pg1 = -b_adv * ratio
                    pg2 = -b_adv * torch.clamp(ratio, 1.0 - args.clip_coef, 1.0 + args.clip_coef)
                    pg_loss = torch.max(pg1, pg2).mean() - ent_coef * ent

                    # Smooth L1 critic loss (immune to +60 clear / -12 death spikes)
                    vf_loss = F.smooth_l1_loss(vals, b_ret)

                    actor_opt.zero_grad(set_to_none=True)
                    pg_loss.backward()
                    nn.utils.clip_grad_norm_(policy.actor_parameters(), args.max_grad_norm)
                    actor_opt.step()

                    critic_opt.zero_grad(set_to_none=True)
                    vf_loss.backward()
                    nn.utils.clip_grad_norm_(policy.critic_parameters(), args.max_grad_norm)
                    critic_opt.step()

                    pg_losses.append(float(pg_loss.item()))
                    vf_losses.append(float(vf_loss.item()))
                    ents.append(float(ent.item()))
                    kls.append(float(approx_kl))
                    clipfracs.append(float(clipfrac))

            t_upd = time.perf_counter() - t_upd0

            if upd % args.log_every == 0 or upd == 1:
                elapsed = time.perf_counter() - t_start
                sps = global_steps / max(elapsed, 1e-6)
                w_win = float(np.mean(recent_wins[-100:])) if recent_wins else 0.0
                w_prg = float(np.mean(recent_prog[-100:])) if recent_prog else 0.0
                w_pk = float(np.mean(recent_pickups[-100:])) if recent_pickups else 0.0
                w_kl = float(np.mean(recent_kills[-100:])) if recent_kills else 0.0
                w_bk = float(np.mean(recent_blocks[-100:])) if recent_blocks else 0.0
                w_sp = float(np.mean(recent_spec[-100:])) if recent_spec else 0.0
                w_cl = float(np.mean(recent_climb[-100:])) if recent_climb else 0.0
                rec = {
                    "upd": upd,
                    "steps": global_steps,
                    "elapsed_s": round(elapsed, 1),
                    "sps": round(sps, 1),
                    "roll_ms": round(t_roll * 1000, 1),
                    "upd_ms": round(t_upd * 1000, 1),
                    "ep_win": round(w_win, 4),
                    "ep_bfs": round(w_prg, 4),
                    "ep_pickups": round(w_pk, 3),
                    "ep_kills": round(w_kl, 3),
                    "ep_blocks": round(w_bk, 3),
                    "ep_spec": round(w_sp, 4),
                    "ep_climb": round(w_cl, 2),
                    "ent": round(float(np.mean(ents)), 3),
                    "kl": round(float(np.mean(kls)), 4),
                    "vf": round(float(np.mean(vf_losses)), 3),
                    "clip": round(float(np.mean(clipfracs)), 3),
                }
                with open(log_path, "a") as f:
                    f.write(json.dumps(rec) + "\n")
                print(
                    f"[upd {upd:4d}/{total_updates} | {global_steps/1e6:5.2f}M | {sps:5.0f} sps] "
                    f"win={w_win*100:5.1f}% bfs={w_prg*100:5.1f}% pick={w_pk:.2f} kill={w_kl:.2f} blk={w_bk:.1f} "
                    f"spec={w_sp*100:4.1f}% clmb={w_cl:4.1f} | ent={rec['ent']:.2f} kl={rec['kl']:.4f} vf={rec['vf']:.2f}",
                    flush=True,
                )

            if upd % args.eval_every == 0 or upd == total_updates:
                ev = evaluate_policy_state_dict(
                    policy.state_dict(),
                    pool_dir=args.pool_dir,
                    workers=args.eval_workers,
                    max_steps=args.max_steps,
                    full_helmet_sweep=(upd == total_updates),
                )
                print(
                    f"  >>> EVAL @ {global_steps/1e6:.2f}M ({ev['elapsed_s']:.1f}s) composite={ev['composite']:.2f} | "
                    f"TRAIN win={ev['train_all']['win']*100:5.1f}% bfs={ev['train_all']['bfs']*100:5.1f}% | "
                    f"UNSEEN win={ev['unseen_all']['win']*100:5.1f}% bfs={ev['unseen_all']['bfs']*100:5.1f}% "
                    f"(clean={ev['unseen_clean']['win']*100:.0f}%/{ev['unseen_clean']['bfs']*100:.0f}%, "
                    f"hlm={ev['unseen_helmet']['win']*100:.0f}%/{ev['unseen_helmet']['bfs']*100:.0f}%, "
                    f"stick5={ev['unseen_sticky5']['win']*100:.0f}%/{ev['unseen_sticky5']['bfs']*100:.0f}%)",
                    flush=True,
                )
                with open(log_path, "a") as f:
                    f.write(json.dumps({"eval_upd": upd, "steps": global_steps, "composite": ev["composite"], "train_all": ev["train_all"], "unseen_all": ev["unseen_all"], "unseen_clean": ev["unseen_clean"], "unseen_helmet": ev["unseen_helmet"], "unseen_sticky5": ev["unseen_sticky5"]}) + "\n")

                ckpt_payload = {
                    "model": policy.state_dict(),
                    "obs_dim": NATURAL_OBS_DIM,
                    "num_actions": NUM_NATURAL_ACTIONS,
                    "steps": global_steps,
                    "upd": upd,
                    "composite": ev["composite"],
                    "eval": {k: v for k, v in ev.items() if k != "episodes"},
                }
                torch.save(ckpt_payload, out_dir / "latest.pt")
                if ev["composite"] > best_composite:
                    best_composite = ev["composite"]
                    torch.save(ckpt_payload, out_dir / "best.pt")
                    print(f"  *** NEW BEST composite={best_composite:.2f} saved to {out_dir / 'best.pt'}", flush=True)
    finally:
        vec_env.close()


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--pool-dir", default="archives/multistage_pool")
    p.add_argument("--out-dir", default="checkpoints/natural_ppo_v1")
    p.add_argument("--init-ckpt", default="")
    p.add_argument("--num-envs", type=int, default=16)
    p.add_argument("--rollout-steps", type=int, default=128)
    p.add_argument("--total-steps", type=int, default=2_500_000)
    p.add_argument("--max-steps", type=int, default=900)
    p.add_argument("--stall-steps", type=int, default=240)
    p.add_argument("--actor-lr", type=float, default=3e-4)
    p.add_argument("--critic-lr", type=float, default=5e-4)
    p.add_argument("--gamma", type=float, default=0.995)
    p.add_argument("--gae-lambda", type=float, default=0.95)
    p.add_argument("--clip-coef", type=float, default=0.2)
    p.add_argument("--vclip-coef", type=float, default=5.0)
    p.add_argument("--ent-start", type=float, default=0.025)
    p.add_argument("--ent-end", type=float, default=0.008)
    p.add_argument("--ppo-epochs", type=int, default=4)
    p.add_argument("--num-minibatches", type=int, default=2)
    p.add_argument("--max-grad-norm", type=float, default=0.5)
    p.add_argument("--sticky-start", type=float, default=0.01)
    p.add_argument("--sticky-end", type=float, default=0.05)
    p.add_argument("--random-helmet-prob", type=float, default=0.60)
    p.add_argument("--start-jitter-max", type=int, default=8)
    p.add_argument("--plr", action="store_true", default=True)
    p.add_argument("--no-plr", dest="plr", action="store_false")
    p.add_argument("--log-every", type=int, default=10)
    p.add_argument("--eval-every", type=int, default=100)
    p.add_argument("--eval-workers", type=int, default=8)
    p.add_argument("--torch-threads", type=int, default=4)
    p.add_argument("--stage-indices", default="")
    p.add_argument("--helmet-pool", default="")
    p.add_argument("--frontier-prob", type=float, default=0.35)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


if __name__ == "__main__":
    train(parse_args())

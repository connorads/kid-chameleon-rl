"""Zero-Demo Self-Imitation Learning (SIL) + PPO polish for the Natural Multi-Stage, Multi-Helmet agent.

100% zero external demos:
1. Harvests authentic start-to-finish (`0% -> 100%`) self-play wins (and >=80% progress runs on
   hard stages) purely by rolling out our own zero-demo PPO checkpoints across the 16 training
   stages and all 10 helmets (strictly unseen held-out stages are NEVER touched!).
2. Fine-tunes with combined On-Policy PPO + chunked-GRU Self-Imitation Learning (`sil_coef`) +
   gentle moving anchor KL, locking in multi-stage / multi-helmet wins while preserving reactive
   zero-shot generalisation on the 6 strictly unseen stages.
"""
from __future__ import annotations

import argparse
import copy
import json
import multiprocessing as mp
import time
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
from src.train_natural_ppo import SubprocNaturalVecEnv

_HARVEST_MODELS: list[dict[str, torch.Tensor]] = []
_HARVEST_POOL_DIR: str = "archives/multistage_pool"


def _init_harvest_worker(state_dicts: list[dict[str, torch.Tensor]], pool_dir: str) -> None:
    global _HARVEST_MODELS, _HARVEST_POOL_DIR
    torch.set_num_threads(1)
    _HARVEST_MODELS = state_dicts
    _HARVEST_POOL_DIR = pool_dir


def _harvest_job(job: tuple[int, int, int, int, float, int]) -> dict[str, Any] | None:
    model_idx, stage_idx, helmet_id, seed, temp, max_steps = job
    policy = StructKidPolicy(obs_dim=NATURAL_OBS_DIM, num_actions=NUM_NATURAL_ACTIONS)
    policy.load_state_dict(_HARVEST_MODELS[model_idx])
    policy.eval()

    env = NaturalKidEnv(
        pool_dir=_HARVEST_POOL_DIR,
        split="train",
        max_steps=max_steps,
        stall_steps=260,
        sticky_prob=0.02,
        random_helmet_prob=0.0,
        start_jitter_max=0,
        frontier_prob=0.0,
        seed=seed,
    )
    obs, _ = env.reset(stage_idx=stage_idx, helmet_id=helmet_id, jitter_frames=seed % 7)
    hx = policy.initial_state(1, torch.device("cpu"))
    rng = np.random.default_rng(seed + 1337)

    obs_list: list[np.ndarray] = []
    act_list: list[int] = []
    with torch.no_grad():
        while True:
            obs_list.append(obs.copy())
            x = torch.from_numpy(obs).view(1, 1, -1)
            logits, _, hx = policy(x, hx)
            if temp <= 0.05:
                act = int(logits[0, 0].argmax().item())
            else:
                scaled = logits[0, 0] / temp
                probs = torch.softmax(scaled, dim=-1).numpy()
                act = int(rng.choice(NUM_NATURAL_ACTIONS, p=probs))
            act_list.append(act)
            obs, _, term, trunc, info = env.step(act)
            if term or trunc:
                break

    env.close()
    won = bool(info["won"])
    prog = float(info["bfs_progress"])
    if not won and prog < 0.78:
        return None
    return {
        "stage_idx": stage_idx,
        "level_id": int(info["level_id"]),
        "stage_name": str(info["stage_name"]),
        "helmet": helmet_id,
        "won": won,
        "bfs_progress": prog,
        "kills": int(info["enemies_killed"]),
        "pickups": int(info["helmet_pickups"]),
        "obs": np.stack(obs_list, axis=0).astype(np.float16),
        "acts": np.array(act_list, dtype=np.int16),
    }


def harvest_self_play(
    ckpt_paths: list[str],
    pool_dir: str,
    workers: int,
    episodes_per_stage: int,
    max_steps: int,
) -> list[dict[str, Any]]:
    manifest = json.loads((Path(pool_dir) / "manifest.json").read_text())
    n_train = len(manifest["train"])
    sds = []
    for p in ckpt_paths:
        if Path(p).exists():
            ck = torch.load(p, map_location="cpu", weights_only=False)
            sds.append({k: v.detach().cpu() for k, v in (ck["model"] if "model" in ck else ck).items()})
    assert sds, "No checkpoints found for zero-demo self-play harvest!"

    jobs: list[tuple[int, int, int, int, float, int]] = []
    seed = 5000
    for s_idx in range(n_train):
        for ep in range(episodes_per_stage):
            m_idx = ep % len(sds)
            # Cover authentic Kid (0) and all 9 helmets (1..9) evenly across episodes
            hlm = 0 if (ep % 4 == 0) else ((ep + s_idx) % 9) + 1
            temp = 0.0 if ep == 0 else (0.65 if ep % 2 == 0 else 0.90)
            jobs.append((m_idx, s_idx, hlm, seed, temp, max_steps))
            seed += 1

    t0 = time.perf_counter()
    ctx = mp.get_context("spawn")
    with ctx.Pool(processes=workers, initializer=_init_harvest_worker, initargs=(sds, pool_dir)) as pool:
        results = pool.map(_harvest_job, jobs)
    dt = time.perf_counter() - t0

    kept = [r for r in results if r is not None]
    wins = [r for r in kept if r["won"]]
    near = [r for r in kept if not r["won"]]
    # Balance per stage: prefer wins; cap each stage to 12 best episodes so easy stages don't dominate
    by_stage: dict[int, list[dict[str, Any]]] = {}
    for r in kept:
        by_stage.setdefault(r["stage_idx"], []).append(r)

    balanced: list[dict[str, Any]] = []
    print(f"\nZero-Demo Self-Play Harvest ({len(jobs)} rollouts in {dt:.1f}s): {len(wins)} wins + {len(near)} >=78% runs")
    for s_idx in range(n_train):
        rows = by_stage.get(s_idx, [])
        rows.sort(key=lambda r: (1 if r["won"] else 0, r["bfs_progress"], -len(r["acts"])), reverse=True)
        chosen = rows[:10]
        balanced.extend(chosen)
        n_w = sum(1 for r in chosen if r["won"])
        hlms = sorted({r["helmet"] for r in chosen})
        best_p = max((r["bfs_progress"] for r in chosen), default=0.0)
        name = manifest["train"][s_idx]["name"]
        print(f"  [{s_idx:2d}] {name:26s}: kept={len(chosen):2d} (wins={n_w:2d}, best={best_p*100:5.1f}%, helmets={hlms})")
    return balanced


def sample_sil_batch(
    demos: list[dict[str, Any]],
    batch_size: int,
    seq_len: int,
    rng: np.random.Generator,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sample balanced (B, T) sequences from self-play wins with exact validity mask."""
    weights = np.array([2.5 if d["won"] else 1.0 for d in demos], dtype=np.float64)
    weights /= weights.sum()
    obs_b = np.zeros((batch_size, seq_len, NATURAL_OBS_DIM), dtype=np.float32)
    act_b = np.zeros((batch_size, seq_len), dtype=np.int64)
    mask_b = np.zeros((batch_size, seq_len), dtype=np.float32)
    idxs = rng.choice(len(demos), size=batch_size, p=weights)
    for i, di in enumerate(idxs):
        d = demos[int(di)]
        L = len(d["acts"])
        if L <= seq_len:
            obs_b[i, :L] = d["obs"].astype(np.float32)
            act_b[i, :L] = d["acts"].astype(np.int64)
            mask_b[i, :L] = 1.0
        else:
            start = int(rng.integers(0, L - seq_len + 1))
            obs_b[i] = d["obs"][start : start + seq_len].astype(np.float32)
            act_b[i] = d["acts"][start : start + seq_len].astype(np.int64)
            mask_b[i] = 1.0
    return torch.from_numpy(obs_b), torch.from_numpy(act_b), torch.from_numpy(mask_b)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--init-ckpt", default="checkpoints/natural_ppo_p2/best.pt")
    p.add_argument("--extra-ckpts", default="checkpoints/natural_ppo_p2/latest.pt,checkpoints/natural_ppo_p1/best.pt")
    p.add_argument("--pool-dir", default="archives/multistage_pool")
    p.add_argument("--out-dir", default="checkpoints/natural_ppo_sil")
    p.add_argument("--harvest-eps-per-stage", type=int, default=20)
    p.add_argument("--harvest-workers", type=int, default=8)
    p.add_argument("--num-envs", type=int, default=16)
    p.add_argument("--rollout-steps", type=int, default=128)
    p.add_argument("--total-updates", type=int, default=350)
    p.add_argument("--sil-coef", type=float, default=0.45)
    p.add_argument("--actor-lr", type=float, default=1.5e-4)
    p.add_argument("--critic-lr", type=float, default=3.0e-4)
    p.add_argument("--eval-every", type=int, default=50)
    p.add_argument("--seed", type=int, default=202)
    args = p.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.set_num_threads(4)
    device = torch.device("cpu")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Harvest 100% zero-demo self-play wins on training split only
    ckpt_list = [args.init_ckpt] + [c for c in args.extra_ckpts.split(",") if c.strip()]
    demos = harvest_self_play(
        ckpt_list,
        pool_dir=args.pool_dir,
        workers=args.harvest_workers,
        episodes_per_stage=args.harvest_eps_per_stage,
        max_steps=950,
    )
    if len(demos) < 4:
        raise RuntimeError(f"Only {len(demos)} self-play trajectories harvested; cannot run SIL.")

    # 2. Load init checkpoint and baseline evaluation
    policy = StructKidPolicy(obs_dim=NATURAL_OBS_DIM, num_actions=NUM_NATURAL_ACTIONS).to(device)
    ck = torch.load(args.init_ckpt, map_location="cpu", weights_only=False)
    policy.load_state_dict(ck["model"] if "model" in ck else ck)

    anchor = copy.deepcopy(policy).eval()
    for prm in anchor.parameters():
        prm.requires_grad_(False)

    actor_opt = torch.optim.Adam(policy.actor_parameters(), lr=args.actor_lr, eps=1e-5)
    critic_opt = torch.optim.Adam(policy.critic_parameters(), lr=args.critic_lr, eps=1e-5)

    ev0 = evaluate_policy_state_dict(policy.state_dict(), pool_dir=args.pool_dir, workers=8, max_steps=1000)
    best_composite = ev0["composite"]
    print(
        f"\nBaseline ({args.init_ckpt}): composite={best_composite:.2f} | "
        f"TRAIN win={ev0['train_all']['win']*100:.1f}% bfs={ev0['train_all']['bfs']*100:.1f}% | "
        f"UNSEEN win={ev0['unseen_all']['win']*100:.1f}% bfs={ev0['unseen_all']['bfs']*100:.1f}%",
        flush=True,
    )
    torch.save({"model": policy.state_dict(), "obs_dim": NATURAL_OBS_DIM, "num_actions": NUM_NATURAL_ACTIONS, "composite": best_composite}, out_dir / "best.pt")

    vec_env = SubprocNaturalVecEnv(
        num_envs=args.num_envs,
        pool_dir=args.pool_dir,
        seed=args.seed,
        max_steps=950,
        stall_steps=260,
        sticky_prob=0.03,
        random_helmet_prob=0.65,
        start_jitter_max=8,
        frontier_prob=0.30,
    )

    B = args.num_envs
    T = args.rollout_steps
    obs_buf = torch.zeros(B, T, NATURAL_OBS_DIM, dtype=torch.float32)
    act_buf = torch.zeros(B, T, dtype=torch.long)
    logp_buf = torch.zeros(B, T, dtype=torch.float32)
    rew_buf = torch.zeros(B, T, dtype=torch.float32)
    done_buf = torch.zeros(B, T, dtype=torch.float32)
    term_buf = torch.zeros(B, T, dtype=torch.float32)
    val_buf = torch.zeros(B, T, dtype=torch.float32)

    obs_np, _ = vec_env.reset()
    hx = policy.initial_state(B, device)
    rng = np.random.default_rng(args.seed + 99)
    recent_wins: list[float] = []
    recent_prog: list[float] = []
    t_start = time.perf_counter()

    try:
        for upd in range(1, args.total_updates + 1):
            frac = 1.0 - (upd - 1) / max(args.total_updates, 1)
            for pg in actor_opt.param_groups:
                pg["lr"] = args.actor_lr * max(0.2, frac)
            for pg in critic_opt.param_groups:
                pg["lr"] = args.critic_lr * max(0.2, frac)

            init_hx = hx.detach().clone()
            policy.eval()
            with torch.no_grad():
                for t in range(T):
                    obs_t = torch.from_numpy(obs_np)
                    obs_buf[:, t] = obs_t
                    logits, vals, next_hx = policy(obs_t.unsqueeze(1), hx)
                    dist = torch.distributions.Categorical(logits=logits[:, 0, :])
                    acts = dist.sample()
                    act_buf[:, t] = acts
                    logp_buf[:, t] = dist.log_prob(acts)
                    val_buf[:, t] = vals[:, 0]

                    next_obs_np, rews, terms, truncs, final_obs, ep_infos = vec_env.step(acts.numpy())
                    dones = terms | truncs
                    rew_t = torch.from_numpy(rews)
                    trunc_idxs = [i for i in range(B) if truncs[i] and not terms[i] and final_obs[i] is not None]
                    if trunc_idxs:
                        f_obs = torch.from_numpy(np.stack([final_obs[i] for i in trunc_idxs], axis=0)).unsqueeze(1)
                        f_val, _ = policy.forward_critic(f_obs, next_hx[1:2, trunc_idxs, :])
                        for k, env_i in enumerate(trunc_idxs):
                            rew_t[env_i] += 0.995 * float(f_val[k, 0].item())

                    rew_buf[:, t] = rew_t
                    done_buf[:, t] = torch.from_numpy(dones.astype(np.float32))
                    term_buf[:, t] = torch.from_numpy(dones.astype(np.float32))
                    if dones.any():
                        hx = next_hx * torch.from_numpy((~dones).astype(np.float32)).view(1, B, 1)
                        for ei in ep_infos:
                            if ei is not None:
                                recent_wins.append(1.0 if ei["won"] else 0.0)
                                recent_prog.append(float(ei["bfs_progress"]))
                    else:
                        hx = next_hx
                    obs_np = next_obs_np
                _, next_val_all, _ = policy(torch.from_numpy(obs_np).unsqueeze(1), hx)
                next_val = next_val_all[:, 0]

            adv_buf = torch.zeros(B, T, dtype=torch.float32)
            last_gae = torch.zeros(B, dtype=torch.float32)
            for t in reversed(range(T)):
                non_term = 1.0 - term_buf[:, t]
                nv = next_val if t == T - 1 else val_buf[:, t + 1]
                delta = rew_buf[:, t] + 0.995 * nv * non_term - val_buf[:, t]
                last_gae = delta + 0.995 * 0.95 * non_term * last_gae
                adv_buf[:, t] = last_gae
            ret_buf = adv_buf + val_buf
            adv_norm = (adv_buf - adv_buf.mean()) / (adv_buf.std() + 1e-8)

            policy.train()
            sil_losses, ents, kls = [], [], []
            for _ in range(3):
                perm = torch.randperm(B)
                for start in range(0, B, 4):
                    idx = perm[start : start + 4]
                    logits, vals, _ = policy(obs_buf[idx], init_hx[:, idx, :], done_buf[idx])
                    dist = torch.distributions.Categorical(logits=logits)
                    new_logp = dist.log_prob(act_buf[idx])
                    ent = dist.entropy().mean()
                    ratio = (new_logp - logp_buf[idx]).exp()
                    pg1 = -adv_norm[idx] * ratio
                    pg2 = -adv_norm[idx] * torch.clamp(ratio, 0.8, 1.2)
                    pg_loss = torch.max(pg1, pg2).mean() - 0.0008 * ent

                    # Zero-demo Self-Imitation Learning loss on self-discovered wins
                    s_obs, s_act, s_mask = sample_sil_batch(demos, batch_size=6, seq_len=96, rng=rng)
                    s_logits, _ = policy.forward_actor(s_obs)
                    ce = F.cross_entropy(s_logits.reshape(-1, NUM_NATURAL_ACTIONS), s_act.reshape(-1), reduction="none")
                    sil_loss = (ce * s_mask.reshape(-1)).sum() / s_mask.sum().clamp_min(1.0)

                    # Gentle anchor KL to preserve generalisation
                    with torch.no_grad():
                        anc_logits, _ = anchor.forward_actor(obs_buf[idx], init_hx[0:1, idx, :], done_buf[idx])
                    kl_anc = F.kl_div(
                        F.log_softmax(logits, dim=-1),
                        F.softmax(anc_logits, dim=-1),
                        reduction="batchmean",
                    )

                    actor_loss = pg_loss + args.sil_coef * sil_loss + 0.015 * kl_anc
                    vf_loss = F.smooth_l1_loss(vals, ret_buf[idx])

                    actor_opt.zero_grad(set_to_none=True)
                    actor_loss.backward()
                    nn.utils.clip_grad_norm_(policy.actor_parameters(), 0.5)
                    actor_opt.step()

                    critic_opt.zero_grad(set_to_none=True)
                    vf_loss.backward()
                    nn.utils.clip_grad_norm_(policy.critic_parameters(), 0.5)
                    critic_opt.step()

                    sil_losses.append(float(sil_loss.item()))
                    ents.append(float(ent.item()))
                    kls.append(float(kl_anc.item()))

            if upd % 25 == 0 or upd == 1:
                dt = time.perf_counter() - t_start
                w = float(np.mean(recent_wins[-100:])) if recent_wins else 0.0
                pr = float(np.mean(recent_prog[-100:])) if recent_prog else 0.0
                print(
                    f"[SIL upd {upd:3d}/{args.total_updates} | {dt:5.0f}s] "
                    f"rollWin={w*100:5.1f}% rollBfs={pr*100:5.1f}% | sil={np.mean(sil_losses):.3f} ent={np.mean(ents):.2f} kl={np.mean(kls):.3f}",
                    flush=True,
                )

            if upd % args.eval_every == 0 or upd == args.total_updates:
                ev = evaluate_policy_state_dict(
                    policy.state_dict(),
                    pool_dir=args.pool_dir,
                    workers=8,
                    max_steps=1000,
                    full_helmet_sweep=(upd == args.total_updates),
                )
                print(
                    f"  >>> SIL EVAL @ upd {upd} ({ev['elapsed_s']:.1f}s) composite={ev['composite']:.2f} | "
                    f"TRAIN win={ev['train_all']['win']*100:5.1f}% bfs={ev['train_all']['bfs']*100:5.1f}% | "
                    f"UNSEEN win={ev['unseen_all']['win']*100:5.1f}% bfs={ev['unseen_all']['bfs']*100:5.1f}% "
                    f"(clean={ev['unseen_clean']['win']*100:.0f}%/{ev['unseen_clean']['bfs']*100:.0f}%, "
                    f"hlm={ev['unseen_helmet']['win']*100:.0f}%/{ev['unseen_helmet']['bfs']*100:.0f}%, "
                    f"stick5={ev['unseen_sticky5']['win']*100:.0f}%/{ev['unseen_sticky5']['bfs']*100:.0f}%)",
                    flush=True,
                )
                payload = {
                    "model": policy.state_dict(),
                    "obs_dim": NATURAL_OBS_DIM,
                    "num_actions": NUM_NATURAL_ACTIONS,
                    "upd": upd,
                    "composite": ev["composite"],
                    "eval": {k: v for k, v in ev.items() if k != "episodes"},
                }
                torch.save(payload, out_dir / "latest.pt")
                if ev["composite"] > best_composite:
                    best_composite = ev["composite"]
                    torch.save(payload, out_dir / "best.pt")
                    print(f"  *** NEW BEST SIL composite={best_composite:.2f} saved to {out_dir / 'best.pt'}", flush=True)
    finally:
        vec_env.close()


if __name__ == "__main__":
    main()

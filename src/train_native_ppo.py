"""Native 30 Hz (fs=2, 12-action) Decoupled Moving-KL PPO Hardener for Kid Chameleon.

Starts from our verified full-game closed-loop winner (checkpoints/native_dagger_v3/best.pt):
1. Warms up the strictly decoupled 410k Critic trunk (0.0 actor drift!) so V(s) predicts
   real expected returns and powers the live Critic Panic/Confidence HUD.
2. Runs on-policy Moving-KL PPO inside the exact bit-exact native MDP (`step_native`, fs=2)
   across curriculum states from BLW1, BLW2 (including the unseen stock BlueLakeWoods2 start!),
   and Plethora with random startup delays and sticky-action noise to harden closed-loop recovery.
"""
from __future__ import annotations

import argparse
import copy
import json
import multiprocessing as mp
import os
import time
import zlib
from pathlib import Path

import numpy as np
import stable_retro as retro
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.actions import ACTION_TABLE
from src.kc_ram import (
    LEVEL_BLW1,
    LEVEL_BLW2,
    LEVEL_PLETHORA,
    read_heady_pos,
    read_state,
)
from src.native_dagger import rollout_student
from src.native_mdp import NATIVE_FRAME_SKIP, step_native
from src.struct_model import StructKidPolicy
from src.struct_obs import NUM_PPO_ACTIONS, STRUCT_OBS_DIM, extract_struct_obs


def build_native_curriculum(seed_dir: Path) -> list[tuple[str, bytes, int]]:
    """Build (name, state_z, stage_id) curriculum covering BLW1, BLW2 (canonical + unseen stock), and Plethora."""
    seeds = json.loads((seed_dir / "native_seeds.json").read_text())
    blw1_z = (seed_dir / "blw1_start.state.z").read_bytes()
    blw2_z = (seed_dir / "blw2_start.state.z").read_bytes()
    pleth_z = (seed_dir / "plethora_start.state.z").read_bytes()

    captured: list[tuple[str, bytes, int]] = [("blw1_start", blw1_z, LEVEL_BLW1)]

    # Capture unseen stock BlueLakeWoods2 built-in savestate for OOD start diversity!
    env = retro.make("KidChameleon-Genesis-v0", state="BlueLakeWoods2", render_mode=None)
    env.reset()
    st = read_state(env.get_ram())
    while not (st.in_game and st.kid_alive):
        env.step(ACTION_TABLE[0])
        st = read_state(env.get_ram())
    stock_blw2_z = zlib.compress(env.em.get_state(), level=1)
    captured.append(("blw2_stock_ood", stock_blw2_z, LEVEL_BLW2))

    # Replay native BLW2 seed to capture mid-cave, telepad-upper, hill, and warp-block states
    env.em.set_state(zlib.decompress(blw2_z))
    captured.append(("blw2_start", blw2_z, LEVEL_BLW2))
    seen_tags: set[str] = set()
    prev_lvl = LEVEL_BLW2
    for a in seeds["blw2"][0]:
        st, trans, _, _ = step_native(env, a, prev_lvl, frame_skip=NATIVE_FRAME_SKIP)
        if trans:
            break
        if st.in_game and st.kid_alive:
            if "blw2_cave_mid" not in seen_tags and st.kid_y >= 480 and st.kid_x >= 1350:
                captured.append(("blw2_cave_mid", zlib.compress(env.em.get_state(), level=1), LEVEL_BLW2))
                seen_tags.add("blw2_cave_mid")
            if "blw2_upper" not in seen_tags and st.kid_y < 300 and 500 <= st.kid_x <= 900:
                captured.append(("blw2_upper", zlib.compress(env.em.get_state(), level=1), LEVEL_BLW2))
                seen_tags.add("blw2_upper")
            if "blw2_hill" not in seen_tags and st.kid_y < 200 and st.kid_x >= 1950:
                captured.append(("blw2_hill", zlib.compress(env.em.get_state(), level=1), LEVEL_BLW2))
                seen_tags.add("blw2_hill")
            if "blw2_blocks" not in seen_tags and st.kid_y <= 105 and st.kid_x >= 2250:
                captured.append(("blw2_blocks", zlib.compress(env.em.get_state(), level=1), LEVEL_BLW2))
                seen_tags.add("blw2_blocks")

    # Replay native Plethora seed to capture lured, hp25, hp12, hp4 states
    env.em.set_state(zlib.decompress(pleth_z))
    captured.append(("pleth_start", pleth_z, LEVEL_PLETHORA))
    prev_lvl = LEVEL_PLETHORA
    for a in seeds["plethora"][0]:
        st, trans, _, _ = step_native(env, a, prev_lvl, frame_skip=NATIVE_FRAME_SKIP)
        if st.is_ending:
            break
        if st.in_game and st.kid_alive:
            _, hy, _ = read_heady_pos(env.get_ram())
            if "pleth_lured" not in seen_tags and hy >= 190:
                captured.append(("pleth_lured", zlib.compress(env.em.get_state(), level=1), LEVEL_PLETHORA))
                seen_tags.add("pleth_lured")
            if "pleth_hp25" not in seen_tags and st.boss_hp <= 25:
                captured.append(("pleth_hp25", zlib.compress(env.em.get_state(), level=1), LEVEL_PLETHORA))
                seen_tags.add("pleth_hp25")
            if "pleth_hp12" not in seen_tags and st.boss_hp <= 12:
                captured.append(("pleth_hp12", zlib.compress(env.em.get_state(), level=1), LEVEL_PLETHORA))
                seen_tags.add("pleth_hp12")
            if "pleth_hp4" not in seen_tags and st.boss_hp <= 4:
                captured.append(("pleth_hp4", zlib.compress(env.em.get_state(), level=1), LEVEL_PLETHORA))
                seen_tags.add("pleth_hp4")

    env.close()
    print(f"[native-ppo] Built {len(captured)} curriculum states: {[c[0] for c in captured]}", flush=True)
    return captured


def _native_ppo_worker(
    conn,
    states_z: list[tuple[str, bytes, int]],
    sticky_prob: float,
    max_ep_steps: int,
    seed: int,
) -> None:
    env = retro.make("KidChameleon-Genesis-v0", state="BlueLakeWoods1", render_mode=None)
    env.reset()
    raw_states = [(n, zlib.decompress(sz), lvl) for n, sz, lvl in states_z]
    rng = np.random.default_rng(seed)

    cur_name = ""
    prev_lvl = 0
    start_lives = 3
    prev_hp = 1
    prev_boss_hp = 37
    prev_a = 0
    ep_steps = 0
    stagnant = 0
    hwm_x = 0
    blw2_upper = False
    hwm_upper_x = 400
    best_warp_err = 32
    hwm_hy = -40
    best_flag_dist = 9999

    def reset_env() -> np.ndarray:
        nonlocal cur_name, prev_lvl, start_lives, prev_hp, prev_boss_hp, prev_a
        nonlocal ep_steps, stagnant, hwm_x, blw2_upper, hwm_upper_x, best_warp_err, hwm_hy, best_flag_dist
        idx = int(rng.integers(0, len(raw_states)))
        cur_name, st_bytes, _ = raw_states[idx]
        env.em.set_state(st_bytes)
        # Safe startup jitter ONLY on grounded start states (never drop mid-air boss states into spikes!)
        if cur_name in ("blw1_start", "blw2_start", "blw2_stock_ood", "pleth_start"):
            for _ in range(int(rng.integers(0, 7))):
                env.step(ACTION_TABLE[0])
        ram = env.get_ram()
        st = read_state(ram)
        prev_lvl = st.level_id
        start_lives = st.lives
        prev_hp = st.hp
        prev_boss_hp = st.boss_hp
        prev_a = 0
        ep_steps = 0
        stagnant = 0
        hwm_x = st.kid_x
        blw2_upper = st.level_id == LEVEL_BLW2 and st.kid_x >= 400 and st.kid_y < 360
        hwm_upper_x = st.kid_x if blw2_upper else 400
        best_warp_err = 32
        _, hy0, _ = read_heady_pos(ram) if st.level_id == LEVEL_PLETHORA else (256, -40, 450)
        hwm_hy = hy0
        best_flag_dist = 9999
        return extract_struct_obs(ram, st, mode="any_percent")

    obs = reset_env()
    conn.send(obs)

    while True:
        cmd, payload = conn.recv()
        if cmd == "close":
            env.close()
            conn.close()
            return
        if cmd == "step":
            a_idx = int(payload)
            if sticky_prob > 0.0 and rng.random() < sticky_prob:
                a_exec = prev_a
            else:
                a_exec = a_idx
            prev_a = a_exec

            st, trans, _, _ = step_native(env, a_exec, prev_lvl, frame_skip=NATIVE_FRAME_SKIP)
            ram = env.get_ram()
            reward = -0.002
            done = False
            won = False
            ep_steps += 1
            stagnant += 1

            if st.is_ending:
                reward += 80.0
                done = True
                won = True
            elif trans:
                if prev_lvl == LEVEL_BLW1 and st.level_id == LEVEL_BLW2:
                    reward += 35.0
                    done = True
                    won = True
                elif prev_lvl == LEVEL_BLW2 and st.level_id == LEVEL_PLETHORA:
                    reward += 60.0
                    done = True
                    won = True
                elif prev_lvl == LEVEL_BLW2 and st.level_id == 0x02:
                    reward -= 8.0
                    done = True
                else:
                    prev_lvl = st.level_id
            elif st.lives < start_lives:
                reward -= 12.0
                done = True
            else:
                if st.hp < prev_hp:
                    reward -= 1.5
                prev_hp = st.hp

                if st.in_game and st.kid_alive:
                    if st.level_id == LEVEL_BLW1:
                        if st.kid_x > hwm_x:
                            reward += 0.015 * (st.kid_x - hwm_x)
                            hwm_x = st.kid_x
                            stagnant = 0
                    elif st.level_id == LEVEL_BLW2:
                        if not blw2_upper:
                            if st.kid_x >= 400 and st.kid_y < 360 and ep_steps > 50:
                                blw2_upper = True
                                hwm_upper_x = st.kid_x
                                reward += 12.0
                                stagnant = 0
                            elif st.kid_x > hwm_x:
                                reward += 0.012 * (st.kid_x - hwm_x)
                                hwm_x = st.kid_x
                                stagnant = 0
                            if 0 < st.telepad_timer < 90:
                                stagnant = 0
                        else:
                            if st.kid_x > hwm_upper_x:
                                reward += 0.02 * (st.kid_x - hwm_upper_x)
                                hwm_upper_x = st.kid_x
                                stagnant = 0
                            if 2496 <= st.kid_x <= 2522 and st.kid_y <= 102:
                                err = abs(st.kid_x - 2515)
                                if err < best_warp_err:
                                    reward += 0.4 * (best_warp_err - err)
                                    best_warp_err = err
                                    stagnant = 0
                    elif st.level_id == LEVEL_PLETHORA:
                        _, hy, dt = read_heady_pos(ram)
                        if st.boss_hp > 0 and hy > hwm_hy and hy <= 260:
                            reward += 0.03 * (hy - hwm_hy)
                            hwm_hy = hy
                            stagnant = 0
                        if st.boss_hp < prev_boss_hp:
                            reward += 4.0 * (prev_boss_hp - st.boss_hp)
                            prev_boss_hp = st.boss_hp
                            stagnant = 0
                        elif st.boss_hp == 0:
                            if dt > 0:
                                stagnant = 0
                            fx = st.flag_x if st.flag_x > 0 else 48
                            fy = st.flag_y if st.flag_y > 0 else 384
                            d_f = abs(st.kid_x - fx) + abs(st.kid_y - fy)
                            if d_f < best_flag_dist:
                                if best_flag_dist < 9000:
                                    reward += 0.04 * (best_flag_dist - d_f)
                                best_flag_dist = d_f
                                stagnant = 0

            stag_cap = 800 if prev_lvl == LEVEL_PLETHORA else 450
            if not done and (ep_steps >= max_ep_steps or stagnant >= stag_cap):
                done = True
                reward -= 2.0

            info = {"won": won, "state": cur_name, "level_id": st.level_id}
            if done:
                next_obs = reset_env()
            else:
                next_obs = extract_struct_obs(ram, st, mode="any_percent")
            conn.send((next_obs, float(reward), done, info))


def train_native_ppo(
    init_ckpt: Path,
    seed_dir: Path,
    out_dir: Path,
    num_envs: int = 8,
    rollout_steps: int = 128,
    critic_warmup: int = 40,
    total_updates: int = 240,
    lr_actor: float = 8e-5,
    lr_critic: float = 4e-4,
    ent_coef: float = 0.002,
    kl_coef: float = 0.15,
    sticky_prob: float = 0.02,
    eval_every: int = 40,
) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cpu")
    states_z = build_native_curriculum(seed_dir)
    blw1_z = (seed_dir / "blw1_start.state.z").read_bytes()
    blw2_z = (seed_dir / "blw2_start.state.z").read_bytes()
    pleth_z = (seed_dir / "plethora_start.state.z").read_bytes()

    model = StructKidPolicy(obs_dim=STRUCT_OBS_DIM, num_actions=NUM_PPO_ACTIONS).to(device)
    sd = torch.load(init_ckpt, map_location=device, weights_only=True)
    model.load_state_dict(sd["model"])
    print(f"[native-ppo] Loaded {init_ckpt} ({model.param_count():,} params)", flush=True)

    # Immutable BC/DAgger anchor + moving EMA anchor
    anchor = copy.deepcopy(model).eval()
    for p in anchor.parameters():
        p.requires_grad_(False)

    opt_actor = torch.optim.AdamW(model.actor_parameters(), lr=lr_actor, eps=1e-5, weight_decay=1e-4)
    opt_critic = torch.optim.AdamW(model.critic_parameters(), lr=lr_critic, eps=1e-5, weight_decay=1e-4)

    ctx = mp.get_context("spawn")
    parent_conns, procs = [], []
    for i in range(num_envs):
        pc, cc = ctx.Pipe()
        p = ctx.Process(
            target=_native_ppo_worker,
            args=(cc, states_z, sticky_prob, 2400, 3000 + i),
            daemon=True,
        )
        p.start()
        parent_conns.append(pc)
        procs.append(p)

    obs = np.stack([pc.recv() for pc in parent_conns], axis=0)
    hx = model.initial_state(num_envs, device)

    t0 = time.perf_counter()
    total_env_steps = 0
    best_score = -1e9
    metrics_jsonl = out_dir / "metrics.jsonl"
    state_wins: dict[str, list[int]] = {n: [] for n, _, _ in states_z}
    ep_rets: list[float] = []
    running_ret = np.zeros(num_envs, dtype=np.float64)

    try:
        for upd in range(1, total_updates + 1):
            T, N = rollout_steps, num_envs
            b_obs = np.zeros((T, N, STRUCT_OBS_DIM), dtype=np.float32)
            b_act = np.zeros((T, N), dtype=np.int64)
            b_logp = np.zeros((T, N), dtype=np.float32)
            b_val = np.zeros((T, N), dtype=np.float32)
            b_rew = np.zeros((T, N), dtype=np.float32)
            b_done = np.zeros((T, N), dtype=np.float32)
            init_hx = hx.detach().clone()

            model.eval()
            with torch.no_grad():
                for t in range(T):
                    b_obs[t] = obs
                    obs_t = torch.from_numpy(obs).unsqueeze(1).to(device)
                    logits, val, hx = model(obs_t, hx)
                    # Mild temperature smoothing during PPO exploration after warmup
                    temp = 1.0 if upd <= critic_warmup else 1.15
                    dist = torch.distributions.Categorical(logits=logits[:, 0] / temp)
                    act = dist.sample()
                    b_act[t] = act.cpu().numpy()
                    b_logp[t] = torch.distributions.Categorical(logits=logits[:, 0]).log_prob(act).cpu().numpy()
                    b_val[t] = val[:, 0].cpu().numpy()

                    for i, pc in enumerate(parent_conns):
                        pc.send(("step", int(b_act[t, i])))
                    next_obs_list = []
                    for i, pc in enumerate(parent_conns):
                        nobs, r, d, info = pc.recv()
                        next_obs_list.append(nobs)
                        b_rew[t, i] = r
                        b_done[t, i] = float(d)
                        running_ret[i] += r
                        if d:
                            hx[:, i, :] = 0.0
                            ep_rets.append(float(running_ret[i]))
                            sn = info["state"]
                            if sn in state_wins:
                                state_wins[sn].append(int(info["won"]))
                            running_ret[i] = 0.0
                    obs = np.stack(next_obs_list, axis=0)
                    total_env_steps += N

                _, next_val, _ = model(torch.from_numpy(obs).unsqueeze(1).to(device), hx)
                next_val_np = next_val[:, 0].cpu().numpy()

            gamma, lam = 0.995, 0.95
            adv = np.zeros((T, N), dtype=np.float32)
            last_gae = np.zeros(N, dtype=np.float32)
            for t in reversed(range(T)):
                nt = 1.0 - b_done[t]
                nv = next_val_np if t == T - 1 else b_val[t + 1]
                delta = b_rew[t] + gamma * nv * nt - b_val[t]
                last_gae = delta + gamma * lam * nt * last_gae
                adv[t] = last_gae
            ret = adv + b_val

            t_obs = torch.from_numpy(b_obs.transpose(1, 0, 2)).to(device)
            t_act = torch.from_numpy(b_act.transpose(1, 0)).to(device)
            t_old_logp = torch.from_numpy(b_logp.transpose(1, 0)).to(device)
            t_adv = torch.from_numpy(adv.transpose(1, 0)).to(device)
            t_ret = torch.from_numpy(ret.transpose(1, 0)).to(device)
            t_done = torch.from_numpy(b_done.transpose(1, 0)).to(device)
            t_adv = (t_adv - t_adv.mean()) / (t_adv.std() + 1e-8)

            model.train()
            pg_ls, v_ls, ents, kls = [], [], [], []
            for _ in range(4):
                vals_seq, _ = model.forward_critic(t_obs, init_hx[1:2].clone(), dones=t_done)
                v_loss = F.smooth_l1_loss(vals_seq, t_ret)
                opt_critic.zero_grad(set_to_none=True)
                v_loss.backward()
                nn.utils.clip_grad_norm_(model.critic_parameters(), 0.5)
                opt_critic.step()
                v_ls.append(float(v_loss.item()))

                if upd > critic_warmup:
                    logits_seq, _ = model.forward_actor(t_obs, init_hx[0:1].clone(), dones=t_done)
                    dist = torch.distributions.Categorical(logits=logits_seq)
                    new_logp = dist.log_prob(t_act)
                    ent = dist.entropy().mean()
                    ratio = (new_logp - t_old_logp).exp()
                    pg1 = -t_adv * ratio
                    pg2 = -t_adv * torch.clamp(ratio, 0.85, 1.15)
                    pg_loss = torch.max(pg1, pg2).mean()
                    with torch.no_grad():
                        anc_seq, _ = anchor.forward_actor(t_obs, init_hx[0:1].clone(), dones=t_done)
                    kl_loss = (
                        F.kl_div(F.log_softmax(logits_seq, dim=-1), F.softmax(anc_seq, dim=-1), reduction="none")
                        .sum(dim=-1)
                        .mean()
                    )
                    a_loss = pg_loss - ent_coef * ent + kl_coef * kl_loss
                    opt_actor.zero_grad(set_to_none=True)
                    a_loss.backward()
                    nn.utils.clip_grad_norm_(model.actor_parameters(), 0.5)
                    opt_actor.step()
                    pg_ls.append(float(pg_loss.item()))
                    ents.append(float(ent.item()))
                    kls.append(float(kl_loss.item()))
                else:
                    pg_ls.append(0.0)
                    ents.append(0.0)
                    kls.append(0.0)

            # Slow moving-KL anchor EMA after critic warmup
            if upd > critic_warmup and upd % 20 == 0:
                with torch.no_grad():
                    for pa, pm in zip(anchor.actor_parameters(), model.actor_parameters()):
                        pa.data.mul_(0.9).add_(pm.data, alpha=0.1)

            if upd % 10 == 0 or upd == 1 or upd == critic_warmup:
                dt = time.perf_counter() - t0
                ret_m = float(np.mean(ep_rets[-40:])) if ep_rets else 0.0
                print(
                    f"[native-ppo upd={upd:3d}/{total_updates} steps={total_env_steps:7d} sps={total_env_steps/dt:5.0f}] "
                    f"ret={ret_m:6.1f} v={np.mean(v_ls):.2f} pg={np.mean(pg_ls):+.3f} "
                    f"ent={np.mean(ents):.2f} kl={np.mean(kls):.4f} t={dt:.1f}s",
                    flush=True,
                )

            if upd == critic_warmup or upd % eval_every == 0 or upd == total_updates:
                ev_full = rollout_student(model, blw1_z, None, True, frame_skip=NATIVE_FRAME_SKIP, jitter_prob=0.0)
                ev_jit = [
                    rollout_student(model, blw1_z, None, True, frame_skip=NATIVE_FRAME_SKIP, jitter_prob=0.02, start_jitter_max=6, seed=700 + k)
                    for k in range(4)
                ]
                ev_blw2 = [
                    rollout_student(model, blw2_z, LEVEL_PLETHORA, False, frame_skip=NATIVE_FRAME_SKIP, jitter_prob=0.02, start_jitter_max=6, seed=800 + k)
                    for k in range(4)
                ]
                ev_pleth = [
                    rollout_student(model, pleth_z, None, True, frame_skip=NATIVE_FRAME_SKIP, jitter_prob=0.02, start_jitter_max=6, seed=900 + k)
                    for k in range(4)
                ]
                rec = {
                    "update": upd,
                    "steps": total_env_steps,
                    "v_loss": round(float(np.mean(v_ls)), 4),
                    "kl": round(float(np.mean(kls)), 5),
                    "full_clean_win": bool(ev_full["won"]),
                    "full_jit2_win": float(np.mean([x["won"] for x in ev_jit])),
                    "blw2_jit2_win": float(np.mean([x["won"] for x in ev_blw2])),
                    "pleth_jit2_win": float(np.mean([x["won"] for x in ev_pleth])),
                }
                with metrics_jsonl.open("a") as f:
                    f.write(json.dumps(rec) + "\n")
                print(
                    f"  >> EVAL upd={upd}: fullClean={'WIN' if rec['full_clean_win'] else 'FAIL'} | "
                    f"fullJit2={rec['full_jit2_win']*100:.0f}% | blw2Jit2={rec['blw2_jit2_win']*100:.0f}% | "
                    f"plethJit2={rec['pleth_jit2_win']*100:.0f}% | v_loss={rec['v_loss']:.3f}",
                    flush=True,
                )

                # Always save critic-warmed baseline separately + best overall checkpoint
                sc = (
                    (10000.0 if rec["full_clean_win"] else 0.0)
                    + rec["full_jit2_win"] * 5000.0
                    + rec["blw2_jit2_win"] * 2500.0
                    + rec["pleth_jit2_win"] * 2500.0
                    - rec["v_loss"] * 10.0
                )
                if upd == critic_warmup:
                    torch.save({"model": model.state_dict(), "update": upd, "eval": rec, "frame_skip": NATIVE_FRAME_SKIP}, out_dir / "critic_warmed.pt")
                if sc > best_score:
                    best_score = sc
                    tmp = out_dir / "best.pt.tmp"
                    torch.save({"model": model.state_dict(), "update": upd, "eval": rec, "frame_skip": NATIVE_FRAME_SKIP}, tmp)
                    os.replace(tmp, out_dir / "best.pt")
    finally:
        for pc in parent_conns:
            try:
                pc.send(("close", None))
            except Exception:
                pass
        for p in procs:
            p.join(timeout=2)

    return {"best_score": best_score, "updates": total_updates, "steps": total_env_steps}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--init-ckpt", default="checkpoints/native_dagger_v3/best.pt")
    p.add_argument("--seed-dir", default="checkpoints/native_dagger_v3")
    p.add_argument("--out-dir", default="checkpoints/native_ppo_v1")
    p.add_argument("--critic-warmup", type=int, default=40)
    p.add_argument("--updates", type=int, default=200)
    p.add_argument("--sticky-prob", type=float, default=0.02)
    args = p.parse_args()
    train_native_ppo(
        init_ckpt=Path(args.init_ckpt),
        seed_dir=Path(args.seed_dir),
        out_dir=Path(args.out_dir),
        critic_warmup=args.critic_warmup,
        total_updates=args.updates,
        sticky_prob=args.sticky_prob,
    )


if __name__ == "__main__":
    main()

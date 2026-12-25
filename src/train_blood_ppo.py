"""Blood-Powered Moving-KL PPO Hardener for Kid Chameleon (Phase A - 439 dims).

Combines Candidate B's Blood 0.0.19 `libkc.dylib` worker-local rollouts (zero per-step
IPC barriers, zero-copy SharedMemory FP32 weights, 26-seed parallel Blood eval ratchet)
with all 6 verified RL/reward/GRU/curriculum fixes from Candidate C:
  1. Exact categorical sampling log-probs (zero temperature mismatch).
  2. Reverse KL `KL(pi_theta || pi_anc_soft)` against a temperature-softened (T=1.5)
     IMMUTABLE anchor (prevents Dirac lock-in and eliminates EMA anchor corruption).
  3. Warmed GRU hidden states `hx_init` captured alongside every mid-stage curriculum state.
  4. Fixed BLW2 rewards: `visited_cave` gate on `blw2_upper`, monotonic telepad countdown
     HWM reward, upper `[P]`-block milestones, and true terminal vs truncation bootstrapping.
  5. Bottleneck curriculum states (`blw2_cave_early`, `blw2_telepad`, `blw2_warp_block`)
     with adaptive inverse-win-rate sampling (`p_i ~ (1.05 - win_rate_i)^2`).
  6. 26-seed parallel Blood eval ratchet requiring `full_clean` and `stock_blw2_clean`.
"""
from __future__ import annotations

import argparse
import copy
import json
import multiprocessing as mp
from multiprocessing import shared_memory
import os
import time
import zlib
from pathlib import Path
from typing import Any

import numpy as np
import stable_retro as retro
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.actions import ACTION_TABLE
from src.blood_eval import evaluate_policy_blood
from src.blood_kernel import BloodKernel, HX_DIM, NUM_ACTIONS, OBS_DIM, TOTAL_PARAMS, pack_model_weights_f32
from src.kc_ram import LEVEL_BLW1, LEVEL_BLW2, LEVEL_PLETHORA, read_heady_pos, read_state
from src.native_mdp import NATIVE_FRAME_SKIP, step_native
from src.struct_model import StructKidPolicy


def _softmax_np(logits: np.ndarray) -> np.ndarray:
    z = logits - float(np.max(logits))
    e = np.exp(z)
    return e / float(np.sum(e))


def build_warmed_curriculum(
    model: StructKidPolicy,
    seed_dir: Path,
) -> list[dict[str, Any]]:
    """Capture 15 curriculum savestates WITH their exact warmed 256-float GRU hidden state `hx`."""
    bk = BloodKernel()
    weights = pack_model_weights_f32(model)

    seeds = json.loads((seed_dir / "diverse_seeds.json").read_text())
    blw1_z = (seed_dir / "blw1_start.state.z").read_bytes()
    blw2_z = (seed_dir / "blw2_start.state.z").read_bytes()
    stock_blw2_z = (seed_dir / "stock_blw2.state.z").read_bytes()
    pleth_z = (seed_dir / "plethora_start.state.z").read_bytes()

    zero_hx = np.zeros(HX_DIM, dtype=np.float32)
    captured: list[dict[str, Any]] = [
        {"name": "blw1_start", "state_z": blw1_z, "hx": zero_hx.copy(), "allow_sj": True, "visited_cave": False, "blw2_upper": False},
        {"name": "blw2_start", "state_z": blw2_z, "hx": zero_hx.copy(), "allow_sj": True, "visited_cave": False, "blw2_upper": False},
        {"name": "blw2_stock_ood", "state_z": stock_blw2_z, "hx": zero_hx.copy(), "allow_sj": True, "visited_cave": False, "blw2_upper": False},
    ]

    env = retro.make("KidChameleon-Genesis-v0", state="BlueLakeWoods1", render_mode=None)
    env.reset()

    # Replay canonical BLW1 seed to capture late-stage dragon/flag recovery state
    env.em.set_state(zlib.decompress(blw1_z))
    hx = np.zeros(HX_DIM, dtype=np.float32)
    seen: set[str] = set()
    prev_lvl = LEVEL_BLW1
    for a in seeds["blw1"][0]:
        ram = env.get_ram()
        st = read_state(ram)
        if st.in_game and st.kid_alive:
            if "blw1_late" not in seen and st.kid_x >= 2450:
                captured.append({"name": "blw1_late", "state_z": zlib.compress(env.em.get_state(), 1), "hx": hx.copy(), "allow_sj": True, "visited_cave": False, "blw2_upper": False})
                seen.add("blw1_late")
        bk.step_ram(ram, weights, hx, mode=0)
        st_after, trans, _, _ = step_native(env, a, prev_lvl, frame_skip=NATIVE_FRAME_SKIP)
        if trans:
            break

    # Replay canonical BLW2 seed while stepping the anchor policy to warm exact GRU hx!
    env.em.set_state(zlib.decompress(blw2_z))
    hx.fill(0.0)
    prev_lvl = LEVEL_BLW2
    visited_cave = False
    for a in seeds["blw2"][0]:
        ram = env.get_ram()
        st = read_state(ram)
        if st.in_game and st.kid_alive:
            if st.kid_y >= 460 or (0 < st.telepad_timer < 90):
                visited_cave = True
            if "blw2_cave_entry" not in seen and st.kid_y >= 450 and 420 <= st.kid_x <= 600:
                captured.append({"name": "blw2_cave_entry", "state_z": zlib.compress(env.em.get_state(), 1), "hx": hx.copy(), "allow_sj": True, "visited_cave": True, "blw2_upper": False})
                seen.add("blw2_cave_entry")
            if "blw2_cave_early" not in seen and st.kid_y >= 480 and 680 <= st.kid_x <= 1050:
                captured.append({"name": "blw2_cave_early", "state_z": zlib.compress(env.em.get_state(), 1), "hx": hx.copy(), "allow_sj": False, "visited_cave": True, "blw2_upper": False})
                seen.add("blw2_cave_early")
            if "blw2_cave_mid" not in seen and st.kid_y >= 480 and st.kid_x >= 1450:
                captured.append({"name": "blw2_cave_mid", "state_z": zlib.compress(env.em.get_state(), 1), "hx": hx.copy(), "allow_sj": False, "visited_cave": True, "blw2_upper": False})
                seen.add("blw2_cave_mid")
            if "blw2_telepad" not in seen and st.kid_y >= 480 and st.kid_x >= 2320:
                captured.append({"name": "blw2_telepad", "state_z": zlib.compress(env.em.get_state(), 1), "hx": hx.copy(), "allow_sj": False, "visited_cave": True, "blw2_upper": False})
                seen.add("blw2_telepad")
            if "blw2_upper" not in seen and visited_cave and st.kid_y < 300 and 500 <= st.kid_x <= 900:
                captured.append({"name": "blw2_upper", "state_z": zlib.compress(env.em.get_state(), 1), "hx": hx.copy(), "allow_sj": False, "visited_cave": True, "blw2_upper": True})
                seen.add("blw2_upper")
            if "blw2_hill" not in seen and visited_cave and st.kid_y < 200 and st.kid_x >= 1900:
                captured.append({"name": "blw2_hill", "state_z": zlib.compress(env.em.get_state(), 1), "hx": hx.copy(), "allow_sj": False, "visited_cave": True, "blw2_upper": True})
                seen.add("blw2_hill")
            if "blw2_blocks" not in seen and visited_cave and st.kid_y <= 115 and st.kid_x >= 2200:
                captured.append({"name": "blw2_blocks", "state_z": zlib.compress(env.em.get_state(), 1), "hx": hx.copy(), "allow_sj": False, "visited_cave": True, "blw2_upper": True})
                seen.add("blw2_blocks")
            if "blw2_warp_block" not in seen and visited_cave and st.kid_y <= 105 and st.kid_x >= 2430:
                captured.append({"name": "blw2_warp_block", "state_z": zlib.compress(env.em.get_state(), 1), "hx": hx.copy(), "allow_sj": False, "visited_cave": True, "blw2_upper": True})
                seen.add("blw2_warp_block")
        bk.step_ram(ram, weights, hx, mode=0)
        st_after, trans, _, _ = step_native(env, a, prev_lvl, frame_skip=NATIVE_FRAME_SKIP)
        if trans:
            break

    # Replay canonical Plethora seed while warming exact GRU hx!
    captured.append({"name": "pleth_start", "state_z": pleth_z, "hx": zero_hx.copy(), "allow_sj": True, "visited_cave": False, "blw2_upper": False})
    env.em.set_state(zlib.decompress(pleth_z))
    hx.fill(0.0)
    prev_lvl = LEVEL_PLETHORA
    for a in seeds["plethora"][0]:
        ram = env.get_ram()
        st = read_state(ram)
        if st.in_game and st.kid_alive:
            _, hy, _ = read_heady_pos(ram)
            if "pleth_lured" not in seen and hy >= 190:
                captured.append({"name": "pleth_lured", "state_z": zlib.compress(env.em.get_state(), 1), "hx": hx.copy(), "allow_sj": False, "visited_cave": False, "blw2_upper": False})
                seen.add("pleth_lured")
            if "pleth_hp25" not in seen and st.boss_hp <= 25:
                captured.append({"name": "pleth_hp25", "state_z": zlib.compress(env.em.get_state(), 1), "hx": hx.copy(), "allow_sj": False, "visited_cave": False, "blw2_upper": False})
                seen.add("pleth_hp25")
            if "pleth_hp12" not in seen and st.boss_hp <= 12:
                captured.append({"name": "pleth_hp12", "state_z": zlib.compress(env.em.get_state(), 1), "hx": hx.copy(), "allow_sj": False, "visited_cave": False, "blw2_upper": False})
                seen.add("pleth_hp12")
            if "pleth_hp4" not in seen and st.boss_hp <= 4:
                captured.append({"name": "pleth_hp4", "state_z": zlib.compress(env.em.get_state(), 1), "hx": hx.copy(), "allow_sj": False, "visited_cave": False, "blw2_upper": False})
                seen.add("pleth_hp4")
        bk.step_ram(ram, weights, hx, mode=0)
        st_after, trans, _, _ = step_native(env, a, prev_lvl, frame_skip=NATIVE_FRAME_SKIP)
        if st_after.is_ending:
            break

    env.close()
    print(f"[blood-ppo] Built {len(captured)} warmed-hx curriculum states: {[c['name'] for c in captured]}", flush=True)
    return captured


def _blood_ppo_worker(
    conn,
    shm_name: str,
    curriculum: list[dict[str, Any]],
    max_ep_steps: int,
    seed: int,
) -> None:
    shm = shared_memory.SharedMemory(name=shm_name)
    weights = np.ndarray((TOTAL_PARAMS,), dtype=np.float32, buffer=shm.buf)
    bk = BloodKernel()
    env = retro.make("KidChameleon-Genesis-v0", state="BlueLakeWoods1", render_mode=None)
    env.reset()

    raw_curr = [
        (c["name"], zlib.decompress(c["state_z"]), c["hx"].astype(np.float32), bool(c["allow_sj"]), bool(c["visited_cave"]), bool(c["blw2_upper"]))
        for c in curriculum
    ]
    n_states = len(raw_curr)
    rng = np.random.default_rng(seed)

    hx = np.zeros(HX_DIM, dtype=np.float32)
    cur_idx = 0
    cur_name = ""
    prev_lvl = 0
    start_lives = 3
    prev_hp = 1
    prev_boss_hp = 37
    prev_a = 0
    ep_steps = 0
    stagnant = 0
    hwm_x = 0
    visited_cave = False
    blw2_upper = False
    hwm_upper_x = 400
    best_tp_prog = 0
    milestones_hit: set[str] = set()
    best_warp_err = 32
    hwm_hy = -40
    best_flag_dist = 9999

    def reset_env(probs: np.ndarray) -> None:
        nonlocal cur_idx, cur_name, prev_lvl, start_lives, prev_hp, prev_boss_hp, prev_a
        nonlocal ep_steps, stagnant, hwm_x, visited_cave, blw2_upper, hwm_upper_x
        nonlocal best_tp_prog, milestones_hit, best_warp_err, hwm_hy, best_flag_dist
        cur_idx = int(rng.choice(n_states, p=probs))
        cur_name, st_bytes, hx_init, allow_sj, v_cave, is_up = raw_curr[cur_idx]
        env.em.set_state(st_bytes)
        hx[:] = hx_init
        if allow_sj:
            for _ in range(int(rng.integers(0, 9))):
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
        visited_cave = v_cave or (st.kid_y >= 460)
        blw2_upper = is_up
        hwm_upper_x = st.kid_x if blw2_upper else 400
        best_tp_prog = 0
        milestones_hit = set()
        best_warp_err = 32
        _, hy0, _ = read_heady_pos(ram) if st.level_id == LEVEL_PLETHORA else (256, -40, 450)
        hwm_hy = hy0
        best_flag_dist = 9999

    reset_env(np.full(n_states, 1.0 / n_states, dtype=np.float64))

    while True:
        cmd, payload = conn.recv()
        if cmd == "close":
            env.close()
            shm.close()
            conn.close()
            return
        if cmd == "rollout":
            T = int(payload["T"])
            sticky_prob = float(payload["sticky_prob"])
            sample_probs = np.asarray(payload["state_probs"], dtype=np.float64)
            sample_probs = sample_probs / float(np.sum(sample_probs))

            b_obs = np.empty((T, OBS_DIM), dtype=np.float32)
            b_act = np.empty((T,), dtype=np.int64)
            b_logp = np.empty((T,), dtype=np.float32)
            b_val = np.empty((T,), dtype=np.float32)
            b_rew = np.empty((T,), dtype=np.float32)
            b_term = np.empty((T,), dtype=np.float32)   # 1.0 only on true terminal (win/death/wrong-flag)
            b_reset = np.empty((T,), dtype=np.float32)  # 1.0 on any episode boundary (for GRU reset)
            b_next_hx = np.zeros((T, HX_DIM), dtype=np.float32)  # warmed hx loaded after episode reset!

            hx_start = hx.copy()
            ep_outcomes: list[tuple[int, bool]] = []

            for t in range(T):
                ram = env.get_ram()
                _, logits_ref, val_s = bk.step_ram(ram, weights, hx, mode=0, out_obs=b_obs[t])
                # Exact categorical sampling from raw logits (zero off-policy temp mismatch!)
                probs_a = _softmax_np(logits_ref)
                a_idx = int(rng.choice(NUM_ACTIONS, p=probs_a))
                logp = float(np.log(max(float(probs_a[a_idx]), 1e-8)))

                b_act[t] = a_idx
                b_logp[t] = logp
                b_val[t] = val_s

                if sticky_prob > 0.0 and rng.random() < sticky_prob:
                    a_exec = prev_a
                else:
                    a_exec = a_idx
                prev_a = a_exec

                st, trans, _, _ = step_native(env, a_exec, prev_lvl, frame_skip=NATIVE_FRAME_SKIP)
                ram_after = env.get_ram()
                reward = -0.0015
                terminated = False
                truncated = False
                won = False
                ep_steps += 1
                stagnant += 1

                if st.is_ending:
                    reward += 80.0
                    terminated = True
                    won = True
                elif trans:
                    if prev_lvl == LEVEL_BLW1 and st.level_id == LEVEL_BLW2:
                        reward += 35.0
                        terminated = True
                        won = True
                    elif prev_lvl == LEVEL_BLW2 and st.level_id == LEVEL_PLETHORA:
                        reward += 65.0
                        terminated = True
                        won = True
                    elif prev_lvl == LEVEL_BLW2 and st.level_id == 0x02:
                        reward -= 12.0
                        terminated = True
                    else:
                        prev_lvl = st.level_id
                elif st.lives < start_lives:
                    reward -= 12.0
                    terminated = True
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
                            if st.kid_y >= 460 or (0 < st.telepad_timer < 90):
                                visited_cave = True
                            if not blw2_upper:
                                # Gated strictly on visited_cave so start ledge never farms +12!
                                if visited_cave and st.kid_x >= 400 and st.kid_y < 360:
                                    blw2_upper = True
                                    hwm_upper_x = st.kid_x
                                    reward += 14.0
                                    stagnant = 0
                                elif st.kid_x > hwm_x:
                                    reward += 0.012 * (st.kid_x - hwm_x)
                                    hwm_x = st.kid_x
                                    stagnant = 0
                                if 0 < st.telepad_timer < 90:
                                    tp_prog = 90 - st.telepad_timer
                                    if tp_prog > best_tp_prog:
                                        reward += 0.08 * (tp_prog - best_tp_prog)
                                        best_tp_prog = tp_prog
                                    stagnant = 0
                            else:
                                if st.kid_x > hwm_upper_x:
                                    reward += 0.02 * (st.kid_x - hwm_upper_x)
                                    hwm_upper_x = st.kid_x
                                    stagnant = 0
                                if "p_blocks" not in milestones_hit and st.kid_x >= 2100 and st.kid_y <= 125:
                                    reward += 6.0
                                    milestones_hit.add("p_blocks")
                                if "warp_ledge" not in milestones_hit and st.kid_x >= 2380 and st.kid_y <= 110:
                                    reward += 10.0
                                    milestones_hit.add("warp_ledge")
                                if 2496 <= st.kid_x <= 2522 and st.kid_y <= 102:
                                    err = abs(st.kid_x - 2515)
                                    if err < best_warp_err:
                                        reward += 0.5 * (best_warp_err - err)
                                        best_warp_err = err
                                        stagnant = 0
                        elif st.level_id == LEVEL_PLETHORA:
                            _, hy, dt = read_heady_pos(ram_after)
                            if st.boss_hp > 0 and hy > hwm_hy and hy <= 260:
                                reward += 0.03 * (hy - hwm_hy)
                                hwm_hy = hy
                                stagnant = 0
                            if st.boss_hp < prev_boss_hp:
                                reward += 4.5 * (prev_boss_hp - st.boss_hp)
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
                if not terminated and (ep_steps >= max_ep_steps or stagnant >= stag_cap):
                    truncated = True
                    reward -= 1.0

                b_rew[t] = reward
                b_term[t] = 1.0 if terminated else 0.0
                b_reset[t] = 1.0 if (terminated or truncated) else 0.0

                if terminated or truncated:
                    ep_outcomes.append((cur_idx, won))
                    reset_env(sample_probs)
                    b_next_hx[t] = hx

            # Bootstrap value V(s_T) without mutating hx
            hx_boot = hx.copy()
            _, _, last_val = bk.step_ram(env.get_ram(), weights, hx_boot, mode=0)
            conn.send({
                "hx_start": hx_start,
                "obs": b_obs,
                "act": b_act,
                "logp": b_logp,
                "val": b_val,
                "rew": b_rew,
                "term": b_term,
                "reset": b_reset,
                "next_hx": b_next_hx,
                "last_val": float(last_val),
                "ep_outcomes": ep_outcomes,
            })


def _forward_chunk_with_warmed_resets(
    model: StructKidPolicy,
    obs: torch.Tensor,      # (B, T, 439)
    hx_start: torch.Tensor, # (2, B, 128)
    resets: torch.Tensor,   # (B, T)
    next_hx: torch.Tensor,  # (B, T, 256) warmed hx loaded AFTER reset at step t
) -> tuple[torch.Tensor, torch.Tensor]:
    """Differentiable forward pass honoring exact warmed GRU hidden states on mid-chunk resets."""
    B, T, _ = obs.shape
    # Actor MLP trunk (vectorised across B*T)
    a_h = F.silu(model.in_fc(model.in_norm(obs)))
    a_h = model.res2(model.res1(a_h))
    # Critic MLP trunk (vectorised across B*T)
    c_h = F.silu(model.c_in_fc(model.c_in_norm(obs)))
    c_h = model.c_res1(c_h)

    reset_steps = torch.nonzero(resets[:, :-1].any(dim=0), as_tuple=False).flatten().tolist()
    a_chunks: list[torch.Tensor] = []
    c_chunks: list[torch.Tensor] = []
    ha = hx_start[0:1]  # (1, B, 128)
    hc = hx_start[1:2]
    start = 0
    for r_t in reset_steps:
        end = r_t + 1
        ga, ha = model.gru(a_h[:, start:end, :], ha)
        gc, hc = model.c_gru(c_h[:, start:end, :], hc)
        a_chunks.append(ga)
        c_chunks.append(gc)
        mask = resets[:, r_t].view(1, B, 1)
        nx_a = next_hx[:, r_t, :128].unsqueeze(0)
        nx_c = next_hx[:, r_t, 128:].unsqueeze(0)
        ha = ha * (1.0 - mask) + nx_a * mask
        hc = hc * (1.0 - mask) + nx_c * mask
        start = end
    if start < T:
        ga, _ = model.gru(a_h[:, start:T, :], ha)
        gc, _ = model.c_gru(c_h[:, start:T, :], hc)
        a_chunks.append(ga)
        c_chunks.append(gc)

    ga_all = torch.cat(a_chunks, dim=1)
    gc_all = torch.cat(c_chunks, dim=1)
    logits = model.actor(ga_all)
    values = model.critic(gc_all).squeeze(-1)
    return logits, values


def train_blood_ppo(
    init_ckpt: Path,
    seed_dir: Path,
    out_dir: Path,
    num_envs: int = 8,
    rollout_steps: int = 256,
    total_updates: int = 300,
    critic_warmup: int = 10,
    lr_actor: float = 4e-5,
    lr_critic: float = 3e-4,
    ent_coef: float = 0.003,
    kl_coef_start: float = 0.12,
    kl_coef_end: float = 0.04,
    anchor_temp: float = 1.5,
    sticky_start: float = 0.008,
    sticky_end: float = 0.025,
    eval_every: int = 30,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cpu")

    model = StructKidPolicy(obs_dim=OBS_DIM, num_actions=NUM_ACTIONS).to(device)
    sd = torch.load(init_ckpt, map_location=device, weights_only=True)
    model.load_state_dict(sd["model"])
    print(f"[blood-ppo] Loaded {init_ckpt} ({model.param_count():,} params)", flush=True)

    # Strictly IMMUTABLE anchor (zero EMA overwrite!)
    anchor = copy.deepcopy(model).eval()
    for p in anchor.parameters():
        p.requires_grad_(False)

    curriculum = build_warmed_curriculum(anchor, seed_dir)
    n_states = len(curriculum)
    state_win_ema = np.full(n_states, 0.5, dtype=np.float64)

    # Baseline 26-seed Blood eval before update 1
    base_ev = evaluate_policy_blood(model, seed_dir, num_workers=num_envs)
    print(f"[blood-ppo] BASELINE 26-seed eval ({base_ev['eval_sec']}s): {json.dumps(base_ev)}", flush=True)
    best_score = base_ev["composite"]
    torch.save({"model": model.state_dict(), "update": 0, "eval": base_ev, "frame_skip": NATIVE_FRAME_SKIP}, out_dir / "best.pt")

    actor_params = [p for n, p in model.named_parameters() if not n.startswith(("c_", "critic."))]
    critic_params = [p for n, p in model.named_parameters() if n.startswith(("c_", "critic."))]
    opt_actor = torch.optim.AdamW(actor_params, lr=lr_actor, eps=1e-5)
    opt_critic = torch.optim.AdamW(critic_params, lr=lr_critic, eps=1e-5)

    shm = shared_memory.SharedMemory(create=True, size=TOTAL_PARAMS * 4)
    w_shm = np.ndarray((TOTAL_PARAMS,), dtype=np.float32, buffer=shm.buf)
    pack_model_weights_f32(model, out=w_shm)

    ctx = mp.get_context("spawn")
    parent_conns = []
    procs = []
    for i in range(num_envs):
        p_c, c_c = ctx.Pipe()
        pr = ctx.Process(target=_blood_ppo_worker, args=(c_c, shm.name, curriculum, 1600, 12000 + i * 97), daemon=True)
        pr.start()
        parent_conns.append(p_c)
        procs.append(pr)

    metrics_jsonl = out_dir / "metrics.jsonl"
    t0 = time.perf_counter()
    total_steps = 0

    try:
        for upd in range(1, total_updates + 1):
            frac = min(1.0, max(0.0, (upd - critic_warmup) / max(1, total_updates - critic_warmup)))
            cur_sticky = sticky_start + frac * (sticky_end - sticky_start)
            cur_kl = kl_coef_start + frac * (kl_coef_end - kl_coef_start)

            # Adaptive inverse-win-rate sampling across curriculum states
            raw_w = np.square(1.05 - np.clip(state_win_ema, 0.0, 1.0))
            state_probs = raw_w / float(np.sum(raw_w))

            pack_model_weights_f32(model, out=w_shm)
            payload = {"T": rollout_steps, "sticky_prob": cur_sticky, "state_probs": state_probs}
            for pc in parent_conns:
                pc.send(("rollout", payload))
            slabs = [pc.recv() for pc in parent_conns]

            total_steps += num_envs * rollout_steps

            # Update per-state win-rate EMA
            for sl in slabs:
                for s_idx, won in sl["ep_outcomes"]:
                    state_win_ema[s_idx] = 0.90 * state_win_ema[s_idx] + 0.10 * (1.0 if won else 0.0)

            obs_t = torch.from_numpy(np.stack([s["obs"] for s in slabs], axis=0))         # (B, T, 439)
            act_t = torch.from_numpy(np.stack([s["act"] for s in slabs], axis=0))         # (B, T)
            logp_t = torch.from_numpy(np.stack([s["logp"] for s in slabs], axis=0))       # (B, T)
            val_t = torch.from_numpy(np.stack([s["val"] for s in slabs], axis=0))         # (B, T)
            rew_t = torch.from_numpy(np.stack([s["rew"] for s in slabs], axis=0))         # (B, T)
            term_t = torch.from_numpy(np.stack([s["term"] for s in slabs], axis=0))       # (B, T)
            reset_t = torch.from_numpy(np.stack([s["reset"] for s in slabs], axis=0))     # (B, T)
            next_hx_t = torch.from_numpy(np.stack([s["next_hx"] for s in slabs], axis=0)) # (B, T, 256)
            last_v_t = torch.tensor([s["last_val"] for s in slabs], dtype=torch.float32)  # (B,)

            hx_start_np = np.stack([s["hx_start"] for s in slabs], axis=0)  # (B, 256)
            hx_start_t = torch.stack([
                torch.from_numpy(hx_start_np[:, :128]),
                torch.from_numpy(hx_start_np[:, 128:]),
            ], dim=0)  # (2, B, 128)

            # GAE with true terminal vs truncation bootstrapping!
            gamma, lam = 0.995, 0.95
            adv_t = torch.zeros_like(rew_t)
            last_gae = torch.zeros(num_envs, dtype=torch.float32)
            for t in reversed(range(rollout_steps)):
                nv = last_v_t if t == rollout_steps - 1 else val_t[:, t + 1]
                not_term = 1.0 - term_t[:, t]
                not_reset = 1.0 - reset_t[:, t]
                delta = rew_t[:, t] + gamma * nv * not_term - val_t[:, t]
                last_gae = delta + gamma * lam * not_reset * last_gae
                adv_t[:, t] = last_gae
            ret_t = adv_t + val_t
            adv_norm = (adv_t - adv_t.mean()) / (adv_t.std() + 1e-8)

            with torch.no_grad():
                anc_logits, _ = _forward_chunk_with_warmed_resets(anchor, obs_t, hx_start_t, reset_t, next_hx_t)
                anc_log_probs_soft = F.log_softmax(anc_logits / anchor_temp, dim=-1)

            actor_active = upd > critic_warmup
            v_ls, pg_ls, ents, kls = [], [], [], []
            for _ in range(4):
                logits, values = _forward_chunk_with_warmed_resets(model, obs_t, hx_start_t, reset_t, next_hx_t)
                v_loss = 0.5 * F.smooth_l1_loss(values, ret_t)
                opt_critic.zero_grad(set_to_none=True)
                v_loss.backward()
                nn.utils.clip_grad_norm_(critic_params, 1.0)
                opt_critic.step()
                v_ls.append(float(v_loss.item()))

                if actor_active:
                    log_p_all = F.log_softmax(logits, dim=-1)
                    probs_all = log_p_all.exp()
                    new_logp = log_p_all.gather(-1, act_t.unsqueeze(-1)).squeeze(-1)
                    ratio = (new_logp - logp_t).exp()
                    s1 = ratio * adv_norm
                    s2 = torch.clamp(ratio, 0.85, 1.15) * adv_norm
                    pg_loss = -torch.min(s1, s2).mean()
                    ent = -(probs_all * log_p_all).sum(dim=-1).mean()
                    # Reverse KL: KL(pi_theta || pi_anc_soft) = sum_a pi_theta(a) * (log pi_theta(a) - log pi_anc_soft(a))
                    rev_kl = (probs_all * (log_p_all - anc_log_probs_soft)).sum(dim=-1).mean()
                    a_loss = pg_loss - ent_coef * ent + cur_kl * rev_kl

                    opt_actor.zero_grad(set_to_none=True)
                    a_loss.backward()
                    nn.utils.clip_grad_norm_(actor_params, 0.5)
                    opt_actor.step()

                    pg_ls.append(float(pg_loss.item()))
                    ents.append(float(ent.item()))
                    kls.append(float(rev_kl.item()))
                else:
                    pg_ls.append(0.0); ents.append(0.0); kls.append(0.0)

            if upd == 1 or upd % 10 == 0 or upd == total_updates:
                elapsed = time.perf_counter() - t0
                sps = total_steps / max(elapsed, 1e-6)
                worst_i = int(np.argmin(state_win_ema))
                print(
                    f"[blood-ppo upd={upd:3d}/{total_updates} steps={total_steps:7d} sps={sps:5.0f}] "
                    f"stk={cur_sticky*100:.1f}% v={np.mean(v_ls):.2f} pg={np.mean(pg_ls):+.3f} "
                    f"ent={np.mean(ents):.3f} rkl={np.mean(kls):.3f} worst={curriculum[worst_i]['name']}({state_win_ema[worst_i]*100:.0f}%) t={elapsed:.0f}s",
                    flush=True,
                )

            if upd % eval_every == 0 or upd == total_updates:
                ev = evaluate_policy_blood(model, seed_dir, num_workers=num_envs)
                rec = {"update": upd, "steps": total_steps, "sticky": round(cur_sticky, 4), "rkl": round(float(np.mean(kls)), 4), "ent": round(float(np.mean(ents)), 4), **ev}
                with metrics_jsonl.open("a") as f:
                    f.write(json.dumps(rec) + "\n")
                kept = False
                if ev["full_clean"] and ev["stock_blw2_clean"] and ev["composite"] > best_score:
                    best_score = ev["composite"]
                    tmp = out_dir / "best.pt.tmp"
                    torch.save({"model": model.state_dict(), "update": upd, "eval": ev, "frame_skip": NATIVE_FRAME_SKIP}, tmp)
                    os.replace(tmp, out_dir / "best.pt")
                    kept = True
                print(
                    f"  >> EVAL26 upd={upd} ({ev['eval_sec']}s): clean={'WIN' if ev['full_clean'] else 'FAIL'} "
                    f"stockBLW2={'WIN' if ev['stock_blw2_clean'] else 'FAIL'} | "
                    f"fullSJ={ev['full_start_jitter']*100:.0f}% fullS1={ev['full_sticky_1pct']*100:.0f}% "
                    f"blw2S1={ev['blw2_sticky_1pct']*100:.0f}% plethS1={ev['pleth_sticky_1pct']*100:.0f}% | "
                    f"score={ev['composite']:.1f} (best={best_score:.1f}) {'*NEW BEST*' if kept else ''}",
                    flush=True,
                )
    finally:
        for pc in parent_conns:
            try:
                pc.send(("close", None))
            except Exception:
                pass
        for pr in procs:
            pr.join(timeout=2)
        shm.close()
        shm.unlink()

    return {"best_score": best_score, "steps": total_steps}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--init-ckpt", default="checkpoints/hill_climb_v2_cal/best.pt")
    p.add_argument("--seed-dir", default="checkpoints/hill_climb_v2")
    p.add_argument("--out-dir", default="checkpoints/blood_ppo_v1")
    p.add_argument("--updates", type=int, default=300)
    p.add_argument("--critic-warmup", type=int, default=10)
    p.add_argument("--eval-every", type=int, default=30)
    args = p.parse_args()
    train_blood_ppo(
        init_ckpt=Path(args.init_ckpt),
        seed_dir=Path(args.seed_dir),
        out_dir=Path(args.out_dir),
        total_updates=args.updates,
        critic_warmup=args.critic_warmup,
        eval_every=args.eval_every,
    )


if __name__ == "__main__":
    main()

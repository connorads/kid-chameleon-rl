"""8-Worker Recurrent PPO-GRU + Moving-KL trainer directly over stock stable-retro.

Trains a ~420k structured-state ResMLP-GRU policy (68k WRAM local tile crop +
nearest enemies + kinematics) with Go-Explore savestate curriculum, HWM progress
shaping, and automatic Results/TitleCard transitions.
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
from PIL import Image

from src.actions import ACTION_START, ACTION_TABLE, BTN_IDX
from src.kc_ram import (
    GAME_MODE_ENDSEQUENCE,
    GAME_MODE_TITLECARD,
    LEVEL_BLW1,
    LEVEL_BLW2,
    LEVEL_PLETHORA,
    KidState,
    read_heady_pos,
    read_state,
    u8,
)
from src.struct_model import StructKidPolicy
from src.struct_obs import (
    NUM_PPO_ACTIONS,
    PPO_ACTION_INDICES,
    STRUCT_OBS_DIM,
    extract_struct_obs,
)


def _ff_transition(env, prev_level: int, max_frames: int = 1000) -> KidState:
    """Fast-forward Results tally and TitleCard (START pulse) transparently."""
    noop = ACTION_TABLE[0]
    start_vec = ACTION_TABLE[ACTION_START]
    st = read_state(env.get_ram())
    saw_tc = False
    for f in range(max_frames):
        if st.is_ending:
            break
        if st.game_mode == GAME_MODE_TITLECARD:
            saw_tc = True
        if saw_tc and st.in_game and st.kid_alive and not st.is_level_clear and st.level_id != prev_level:
            break
        if st.game_mode == GAME_MODE_TITLECARD and f % 16 == 4:
            env.step(start_vec)
        else:
            env.step(noop)
        st = read_state(env.get_ram())
    return st


def build_curriculum_states(
    task: str,
    winning_trace_path: Path | None = None,
) -> list[tuple[str, bytes]]:
    """Extract zlib-compressed Genesis savestates along our verified Go-Explore winning trace."""
    env = retro.make("KidChameleon-Genesis-v0", state="BlueLakeWoods1", render_mode=None)
    env.reset()
    noop = ACTION_TABLE[0]
    st = read_state(env.get_ram())
    while not (st.in_game and st.kid_alive):
        env.step(noop)
        st = read_state(env.get_ram())
    blw1_start = zlib.compress(env.em.get_state(), level=1)

    if task == "blw1":
        env.close()
        return [("blw1_start", blw1_start)]

    assert winning_trace_path is not None and winning_trace_path.exists(), (
        f"Need winning trace for task={task}"
    )
    d = json.loads(winning_trace_path.read_text())
    flat = [a for a, n in d["trace"] for _ in range(n)]

    # Replay trace once to capture clean savestates at key curriculum checkpoints
    env.reset()
    captured: dict[str, bytes] = {"blw1_start": blw1_start}
    prev_lvl = -1
    for f, a in enumerate(flat):
        env.step(ACTION_TABLE[a])
        ram = env.get_ram()
        st = read_state(ram)
        if not (st.in_game and st.kid_alive):
            continue
        if st.level_id == LEVEL_BLW2 and "blw2_start" not in captured:
            captured["blw2_start"] = zlib.compress(env.em.get_state(), level=1)
        if st.level_id == LEVEL_BLW2 and st.kid_x >= 1100 and "blw2_mid" not in captured:
            captured["blw2_mid"] = zlib.compress(env.em.get_state(), level=1)
        if st.level_id == LEVEL_BLW2 and st.kid_x >= 1960 and st.kid_y <= 170 and "blw2_hill" not in captured:
            captured["blw2_hill"] = zlib.compress(env.em.get_state(), level=1)
        if st.level_id == LEVEL_BLW2 and st.kid_x >= 2250 and st.kid_y <= 105 and "blw2_blocks" not in captured:
            captured["blw2_blocks"] = zlib.compress(env.em.get_state(), level=1)
        if st.level_id == LEVEL_BLW2 and st.kid_x >= 2496 and st.kid_y <= 102 and "blw2_warp_block" not in captured:
            captured["blw2_warp_block"] = zlib.compress(env.em.get_state(), level=1)
        if st.level_id == LEVEL_PLETHORA and "plethora_start" not in captured:
            captured["plethora_start"] = zlib.compress(env.em.get_state(), level=1)
        if st.level_id == LEVEL_PLETHORA and "plethora_lured" not in captured:
            _, hy_c, _ = read_heady_pos(ram)
            if hy_c >= 180:
                captured["plethora_lured"] = zlib.compress(env.em.get_state(), level=1)
        if st.level_id == LEVEL_PLETHORA and st.boss_hp <= 25 and "plethora_hp25" not in captured:
            captured["plethora_hp25"] = zlib.compress(env.em.get_state(), level=1)
        if st.level_id == LEVEL_PLETHORA and st.boss_hp <= 12 and "plethora_hp12" not in captured:
            captured["plethora_hp12"] = zlib.compress(env.em.get_state(), level=1)
        if st.level_id == LEVEL_PLETHORA and st.boss_hp <= 4 and "plethora_hp4" not in captured:
            captured["plethora_hp4"] = zlib.compress(env.em.get_state(), level=1)
        prev_lvl = st.level_id
    env.close()

    if task == "blw2_warp":
        keys = ["blw2_start", "blw2_mid", "blw2_hill", "blw2_blocks", "blw2_warp_block"]
    elif task == "plethora":
        keys = ["plethora_start", "plethora_lured", "plethora_hp25", "plethora_hp12", "plethora_hp4"]
    elif task == "full_anypct":
        keys = [
            "blw1_start",
            "blw2_start",
            "blw2_mid",
            "blw2_hill",
            "blw2_blocks",
            "blw2_warp_block",
            "plethora_start",
            "plethora_lured",
            "plethora_hp25",
            "plethora_hp12",
            "plethora_hp4",
        ]
    else:
        raise ValueError(f"Unknown task: {task}")

    states = [(k, captured[k]) for k in keys if k in captured]
    print(f"[curriculum] task={task} captured {len(states)} states: {[k for k, _ in states]}", flush=True)
    return states


def _env_worker(
    conn,
    task: str,
    states_z: list[tuple[str, bytes]],
    frame_skip: int,
    max_ep_steps: int,
    seed: int,
) -> None:
    env = retro.make("KidChameleon-Genesis-v0", state="BlueLakeWoods1", render_mode=None)
    env.reset()
    raw_states = [(name, zlib.decompress(sz)) for name, sz in states_z]
    rng = np.random.default_rng(seed)

    cur_state_name = ""
    ep_steps = 0
    start_lives = 3
    prev_hp = 2
    prev_boss_hp = 37
    prev_level = 0
    hwm_x = 0
    hwm_blw2_upper = 0
    hwm_heady_y = 40
    left_plethora_ledge = False
    best_flag_dist = 9999
    reached_blocks = False
    reached_warp_block = False
    reached_warp_crouch = False
    best_warp_err = 32
    stagnant_steps = 0

    def reset_env() -> np.ndarray:
        nonlocal cur_state_name, ep_steps, start_lives, prev_hp, prev_boss_hp
        nonlocal prev_level, hwm_x, hwm_blw2_upper, hwm_heady_y, left_plethora_ledge
        nonlocal best_flag_dist, reached_blocks, reached_warp_block, reached_warp_crouch, best_warp_err, stagnant_steps
        idx = int(rng.integers(0, len(raw_states)))
        cur_state_name, st_bytes = raw_states[idx]
        env.em.set_state(st_bytes)
        # Random startup jitter (0..12 frames) so policy cannot memorise open-loop frame counts!
        j_frames = int(rng.integers(0, 13))
        noop = ACTION_TABLE[0]
        for _ in range(j_frames):
            env.step(noop)
        ram = env.get_ram()
        st = read_state(ram)
        ep_steps = 0
        start_lives = st.lives
        prev_hp = st.hp
        prev_boss_hp = st.boss_hp
        prev_level = st.level_id
        hwm_x = st.kid_x
        hwm_blw2_upper = st.kid_x if (st.level_id == LEVEL_BLW2 and st.kid_y <= 115) else 2000
        _, hy0, _ = read_heady_pos(ram) if st.level_id == LEVEL_PLETHORA else (256, 40, 450)
        hwm_heady_y = hy0
        left_plethora_ledge = st.kid_x >= 140
        best_flag_dist = 9999
        reached_blocks = st.level_id == LEVEL_BLW2 and st.kid_x >= 2160 and st.kid_y <= 110
        reached_warp_block = False
        reached_warp_crouch = False
        best_warp_err = 32
        stagnant_steps = 0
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
            act_vec = ACTION_TABLE[PPO_ACTION_INDICES[a_idx]]
            reward = -0.004  # gentle time pressure
            done = False
            won = False

            ram_pre = env.get_ram()
            st_pre = read_state(ram_pre)
            b_held_pre = u8(ram_pre, 0xF816) != 0

            for sf in range(frame_skip):
                # Legal Mega Drive rising-edge jump release when grounded (preserves airborne variable jump & crawl+B warp!)
                if sf == 0 and act_vec[BTN_IDX["B"]] == 1 and b_held_pre and st_pre.movement not in (1, 3):
                    step_vec = act_vec.copy()
                    step_vec[BTN_IDX["B"]] = 0
                    env.step(step_vec)
                else:
                    env.step(act_vec)
                ram = env.get_ram()
                st = read_state(ram)

                if st.is_ending:
                    reward += 100.0
                    done = True
                    won = True
                    break

                # Detect level clear (flag or BLW2 Plethora warp)
                if st.is_level_clear or st.level_id != prev_level or st.game_mode == GAME_MODE_TITLECARD:
                    old_lvl = prev_level
                    st = _ff_transition(env, old_lvl)
                    ram = env.get_ram()
                    if st.is_ending:
                        reward += 100.0
                        done = True
                        won = True
                        break
                    if old_lvl == LEVEL_BLW1 and st.level_id == LEVEL_BLW2:
                        reward += 40.0
                        if task == "blw1":
                            done = True
                            won = True
                            break
                        prev_level = st.level_id
                        hwm_x = st.kid_x
                        hwm_blw2_upper = 2000
                        stagnant_steps = 0
                        break
                    elif old_lvl == LEVEL_BLW2 and st.level_id == LEVEL_PLETHORA:
                        reward += 100.0
                        if task == "blw2_warp":
                            done = True
                            won = True
                            break
                        if st.level_id == LEVEL_PLETHORA:
                            _, hy_p, _ = read_heady_pos(ram)
                            hwm_heady_y = hy_p
                            left_plethora_ledge = st.kid_x >= 140
                            best_flag_dist = 9999
                        prev_level = st.level_id
                        prev_boss_hp = st.boss_hp
                        stagnant_steps = 0
                        break
                    elif old_lvl == LEVEL_BLW2 and st.level_id == 0x02:
                        # Took normal BLW2 flag instead of warp
                        reward -= 12.0
                        done = True
                        break
                    else:
                        prev_level = st.level_id
                        hwm_x = st.kid_x
                        break

                # Detect life loss
                if st.lives < start_lives:
                    reward -= 10.0
                    done = True
                    break

                # Detect HP hit
                if st.hp < prev_hp:
                    reward -= 1.5
                prev_hp = st.hp

                # Dense HWM progress shaping per stage
                if st.in_game and st.kid_alive:
                    if st.level_id == LEVEL_BLW1:
                        if st.kid_x > hwm_x:
                            reward += 0.025 * (st.kid_x - hwm_x)
                            hwm_x = st.kid_x
                            stagnant_steps = 0
                    elif st.level_id == LEVEL_BLW2:
                        # Phase 1: reach hill at x=2032
                        if st.kid_x <= 2050 and st.kid_x > hwm_x:
                            reward += 0.025 * (st.kid_x - hwm_x)
                            hwm_x = st.kid_x
                            stagnant_steps = 0
                        # Phase 2: climb onto [P] blocks (y <= 110) and cross to (2515, 95)
                        if st.kid_x >= 2150 and st.kid_y <= 112:
                            if not reached_blocks:
                                reached_blocks = True
                                reward += 8.0
                                stagnant_steps = 0
                            if st.kid_x > hwm_blw2_upper:
                                reward += 0.08 * (st.kid_x - hwm_blw2_upper)
                                hwm_blw2_upper = st.kid_x
                                stagnant_steps = 0
                            if not reached_warp_block and 2496 <= st.kid_x <= 2522 and st.kid_y <= 102:
                                reached_warp_block = True
                                reward += 15.0
                                stagnant_steps = 0
                            # Strictly HWM (one-time) fine alignment on the final warp block (no loitering farm!)
                            if 2496 <= st.kid_x <= 2522 and st.kid_y <= 102:
                                err = abs(st.kid_x - 2515)
                                if err < best_warp_err:
                                    reward += 0.6 * (best_warp_err - err)
                                    best_warp_err = err
                                    stagnant_steps = 0
                                if not reached_warp_crouch and err <= 1 and st.movement == 1:
                                    reached_warp_crouch = True
                                    reward += 8.0
                                    stagnant_steps = 0
                        elif reached_blocks and st.kid_x >= 2150 and st.kid_y > 175:
                            # Fell off the [P] blocks; penalise and allow climbing back from hill
                            reward -= 3.0
                            reached_blocks = False
                            reached_warp_block = False
                    elif st.level_id == LEVEL_PLETHORA:
                        hx, hy, death_timer = read_heady_pos(ram)
                        if not left_plethora_ledge and st.kid_x >= 140:
                            left_plethora_ledge = True
                            reward += 4.0
                            stagnant_steps = 0
                        if st.boss_hp > 0 and hy > hwm_heady_y and hy <= 250:
                            reward += 0.04 * (hy - hwm_heady_y)
                            hwm_heady_y = hy
                            stagnant_steps = 0
                        if st.boss_hp < prev_boss_hp:
                            dmg = prev_boss_hp - st.boss_hp
                            reward += 8.0 * dmg
                            prev_boss_hp = st.boss_hp
                            stagnant_steps = 0
                        elif st.boss_hp == 0:
                            # Boss dead! Prevent stagnation during 450-frame death wobble, then guide to exit flag (48, 384)
                            if death_timer > 0:
                                stagnant_steps = 0
                            fx = st.flag_x if st.flag_x > 0 else 48
                            fy = st.flag_y if st.flag_y > 0 else 384
                            dist = abs(st.kid_x - fx) + abs(st.kid_y - fy)
                            if dist < best_flag_dist:
                                if best_flag_dist < 9000:
                                    reward += 0.05 * (best_flag_dist - dist)
                                best_flag_dist = dist
                                stagnant_steps = 0

            ep_steps += 1
            stagnant_steps += 1
            # Truncation without terminal bonus (closes truncation loophole!)
            trunc = False
            stag_limit = 650 if st.level_id == LEVEL_PLETHORA else 400
            if not done and (ep_steps >= max_ep_steps or stagnant_steps >= stag_limit):
                done = True
                trunc = True
                reward -= 2.0

            info = {
                "won": won,
                "trunc": trunc,
                "state": cur_state_name,
                "level_id": st.level_id,
                "hwm_x": hwm_x,
                "boss_hp": st.boss_hp,
                "ep_steps": ep_steps,
            }
            if done:
                next_obs = reset_env()
            else:
                next_obs = extract_struct_obs(ram, st, mode="any_percent")
            conn.send((next_obs, float(reward), done, info))


def evaluate_struct_policy(
    model: StructKidPolicy,
    task: str,
    eval_state_z: bytes,
    frame_skip: int,
    episodes: int = 8,
    jitter_prob: float = 0.0,
    max_steps: int = 2500,
    record_dir: Path | None = None,
) -> dict:
    """Closed-loop real-ROM evaluation with optional sticky-action jitter and .bk2 export."""
    model.eval()
    device = next(model.parameters()).device
    raw_st = zlib.decompress(eval_state_z)
    wins = 0
    max_xs: list[int] = []
    min_bhps: list[int] = []
    rng = np.random.default_rng(777)

    for ep in range(episodes):
        kwargs = {"state": "BlueLakeWoods1", "render_mode": None}
        if record_dir is not None and ep == 0:
            record_dir.mkdir(parents=True, exist_ok=True)
            kwargs["record"] = str(record_dir)
        env = retro.make("KidChameleon-Genesis-v0", **kwargs)
        env.reset()
        # Only set_state if NOT recording a full BLW1 .bk2 movie from start!
        if not (record_dir is not None and ep == 0 and task in ("blw1", "full_anypct")):
            env.em.set_state(raw_st)
        else:
            noop = ACTION_TABLE[0]
            st0 = read_state(env.get_ram())
            while not (st0.in_game and st0.kid_alive):
                env.step(noop)
                st0 = read_state(env.get_ram())

        # Start jitter on non-zero episodes
        if ep > 0 and jitter_prob > 0.0:
            for _ in range(int(rng.integers(0, 10))):
                env.step(ACTION_TABLE[0])

        hx = model.initial_state(1, device)
        st = read_state(env.get_ram())
        start_lives = st.lives
        prev_lvl = st.level_id
        best_x = st.kid_x
        min_bhp = st.boss_hp if st.level_id == LEVEL_PLETHORA else 37
        prev_a = 0
        won = False

        with torch.no_grad():
            for step in range(max_steps):
                ram = env.get_ram()
                st = read_state(ram)
                if st.in_game and st.kid_alive:
                    best_x = max(best_x, st.kid_x)
                    if st.level_id == LEVEL_PLETHORA:
                        min_bhp = min(min_bhp, st.boss_hp)

                obs = torch.from_numpy(extract_struct_obs(ram, st, mode="any_percent")).view(1, 1, -1).to(device)
                logits, _, hx = model(obs, hx)
                if jitter_prob > 0.0 and rng.random() < jitter_prob:
                    a_idx = prev_a
                else:
                    a_idx = int(logits[0, 0].argmax().item())
                prev_a = a_idx

                act_vec = ACTION_TABLE[PPO_ACTION_INDICES[a_idx]]
                b_held_pre = u8(ram, 0xF816) != 0
                done = False
                for sf in range(frame_skip):
                    if sf == 0 and act_vec[BTN_IDX["B"]] == 1 and b_held_pre and st.movement not in (1, 3):
                        step_vec = act_vec.copy()
                        step_vec[BTN_IDX["B"]] = 0
                        frame_rgb, _, _, _, _ = env.step(step_vec)
                    else:
                        frame_rgb, _, _, _, _ = env.step(act_vec)
                    st = read_state(env.get_ram())
                    if st.is_ending:
                        won = True
                        done = True
                        break
                    if st.is_level_clear or st.level_id != prev_lvl or st.game_mode == GAME_MODE_TITLECARD:
                        old_lvl = prev_lvl
                        st = _ff_transition(env, old_lvl)
                        if st.is_ending:
                            won = True
                            done = True
                            break
                        if old_lvl == LEVEL_BLW1 and st.level_id == LEVEL_BLW2 and task == "blw1":
                            won = True
                            done = True
                            break
                        if old_lvl == LEVEL_BLW2 and st.level_id == LEVEL_PLETHORA and task == "blw2_warp":
                            won = True
                            done = True
                            break
                        if old_lvl == LEVEL_BLW2 and st.level_id == 0x02:
                            done = True
                            break
                        prev_lvl = st.level_id
                        break
                    if st.lives < start_lives:
                        done = True
                        break
                if done:
                    if record_dir is not None and ep == 0:
                        Image.fromarray(frame_rgb).save(record_dir / f"{task}_end.png")
                    break
        env.close()
        wins += int(won)
        max_xs.append(best_x)
        min_bhps.append(min_bhp)

    return {
        "win_rate": wins / max(episodes, 1),
        "wins": wins,
        "episodes": episodes,
        "mean_max_x": float(np.mean(max_xs)),
        "min_boss_hp": int(min(min_bhps)),
        "jitter_prob": jitter_prob,
    }


def train_ppo(
    task: str,
    out_dir: Path,
    winning_trace: Path | None = None,
    init_ckpt: Path | None = None,
    num_envs: int = 8,
    frame_skip: int = 3,
    rollout_steps: int = 128,
    total_updates: int = 400,
    lr: float = 3e-4,
    ent_coef: float = 0.015,
    kl_coef: float = 0.05,
    critic_warmup: int = 0,
    init_logit_scale: float = 1.0,
    max_ep_steps: int = 0,
    eval_every: int = 25,
) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    if max_ep_steps <= 0:
        max_ep_steps = 2400 if task in ("plethora", "full_anypct") else 1400
    eval_max_steps = 5500 if task == "full_anypct" else (3000 if task == "plethora" else 2200)
    device = torch.device("cpu")  # ~938k decoupled MLP-GRU is ultra-fast on Apple M5 CPU!
    states_z = build_curriculum_states(task, winning_trace)

    model = StructKidPolicy(obs_dim=STRUCT_OBS_DIM, num_actions=NUM_PPO_ACTIONS).to(device)
    if init_ckpt is not None and init_ckpt.exists():
        sd = torch.load(init_ckpt, map_location=device, weights_only=True)
        model.load_state_dict(sd["model"])
        if init_logit_scale != 1.0:
            with torch.no_grad():
                model.actor[-1].weight.mul_(init_logit_scale)
                model.actor[-1].bias.mul_(init_logit_scale)
        print(f"[PPO] Loaded init weights from {init_ckpt} (logit_scale={init_logit_scale})", flush=True)

    anchor = copy.deepcopy(model).eval()
    for p in anchor.parameters():
        p.requires_grad_(False)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, eps=1e-5, weight_decay=1e-4)
    print(
        f"[PPO] task={task} envs={num_envs} fs={frame_skip} params={model.param_count():,} "
        f"updates={total_updates} steps/upd={num_envs * rollout_steps} kl={kl_coef}",
        flush=True,
    )

    # Spawn persistent worker processes
    parent_conns, child_conns, procs = [], [], []
    for i in range(num_envs):
        pc, cc = mp.Pipe()
        p = mp.Process(
            target=_env_worker,
            args=(cc, task, states_z, frame_skip, max_ep_steps, 1000 + i),
            daemon=True,
        )
        p.start()
        parent_conns.append(pc)
        child_conns.append(cc)
        procs.append(p)

    obs = np.stack([pc.recv() for pc in parent_conns], axis=0)  # (N, D)
    hx = model.initial_state(num_envs, device)

    t0 = time.perf_counter()
    total_env_steps = 0
    best_win_rate = -1.0
    best_metric = -1e9
    metrics_log = []
    ep_wins_recent: list[int] = []
    ep_rets_recent: list[float] = []
    state_wins: dict[str, list[int]] = {name: [] for name, _ in states_z}
    running_ret = np.zeros(num_envs, dtype=np.float64)

    try:
        for upd in range(1, total_updates + 1):
            # Linear LR anneal
            cur_lr = lr * (1.0 - 0.7 * (upd - 1) / max(total_updates, 1))
            for pg in opt.param_groups:
                pg["lr"] = cur_lr

            # Rollout storage: (T, N, ...)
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
                    dist = torch.distributions.Categorical(logits=logits[:, 0])
                    act = dist.sample()
                    logp = dist.log_prob(act)

                    b_act[t] = act.cpu().numpy()
                    b_logp[t] = logp.cpu().numpy()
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
                            ep_wins_recent.append(int(info["won"]))
                            ep_rets_recent.append(float(running_ret[i]))
                            sn = info.get("state", "")
                            if sn in state_wins:
                                state_wins[sn].append(int(info["won"]))
                            running_ret[i] = 0.0
                    obs = np.stack(next_obs_list, axis=0)
                    total_env_steps += N

                # Bootstrap value
                _, next_val, _ = model(torch.from_numpy(obs).unsqueeze(1).to(device), hx)
                next_val_np = next_val[:, 0].cpu().numpy()

            # Compute GAE
            gamma, lam = 0.995, 0.95
            adv = np.zeros((T, N), dtype=np.float32)
            last_gae = np.zeros(N, dtype=np.float32)
            for t in reversed(range(T)):
                non_term = 1.0 - b_done[t]
                nv = next_val_np if t == T - 1 else b_val[t + 1]
                delta = b_rew[t] + gamma * nv * non_term - b_val[t]
                last_gae = delta + gamma * lam * non_term * last_gae
                adv[t] = last_gae
            ret = adv + b_val

            # Convert to (N, T, ...) for sequential recurrent PPO updates
            t_obs = torch.from_numpy(b_obs.transpose(1, 0, 2)).to(device)
            t_act = torch.from_numpy(b_act.transpose(1, 0)).to(device)
            t_old_logp = torch.from_numpy(b_logp.transpose(1, 0)).to(device)
            t_adv = torch.from_numpy(adv.transpose(1, 0)).to(device)
            t_ret = torch.from_numpy(ret.transpose(1, 0)).to(device)
            t_done = torch.from_numpy(b_done.transpose(1, 0)).to(device)
            t_adv = (t_adv - t_adv.mean()) / (t_adv.std() + 1e-8)

            model.train()
            pg_losses, v_losses, ents, kls = [], [], [], []
            for _ in range(4):
                logits_seq, vals_seq, _ = model(t_obs, init_hx.clone(), dones=t_done)
                dist = torch.distributions.Categorical(logits=logits_seq)
                new_logp = dist.log_prob(t_act)
                ent = dist.entropy().mean()

                ratio = (new_logp - t_old_logp).exp()
                pg1 = -t_adv * ratio
                pg2 = -t_adv * torch.clamp(ratio, 0.8, 1.2)
                pg_loss = torch.max(pg1, pg2).mean()
                v_loss = F.smooth_l1_loss(vals_seq, t_ret)

                kl_loss = torch.tensor(0.0, device=device)
                if kl_coef > 0.0:
                    with torch.no_grad():
                        anc_seq, _, _ = anchor(t_obs, init_hx.clone(), dones=t_done)
                    kl_loss = (
                        F.kl_div(
                            F.log_softmax(logits_seq, dim=-1),
                            F.softmax(anc_seq, dim=-1),
                            reduction="none",
                        )
                        .sum(dim=-1)
                        .mean()
                    )

                if upd <= critic_warmup:
                    # Strictly decoupled critic warmup: zero gradient into actor weights (kl == 0.000)!
                    loss = 0.5 * v_loss
                else:
                    loss = pg_loss + 0.5 * v_loss - ent_coef * ent + kl_coef * kl_loss
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 0.5)
                opt.step()

                pg_losses.append(float(pg_loss.item()))
                v_losses.append(float(v_loss.item()))
                ents.append(float(ent.item()))
                kls.append(float(kl_loss.item()))

            # Moving-KL anchor refresh every 10 updates (skip during critic warmup)
            if upd > critic_warmup and upd % 10 == 0 and kl_coef > 0.0:
                with torch.no_grad():
                    for pa, pm in zip(anchor.parameters(), model.parameters()):
                        pa.data.mul_(0.8).add_(pm.data, alpha=0.2)

            if upd % 10 == 0 or upd == 1:
                dt = time.perf_counter() - t0
                win_r = float(np.mean(ep_wins_recent[-40:])) if ep_wins_recent else 0.0
                ret_m = float(np.mean(ep_rets_recent[-40:])) if ep_rets_recent else 0.0
                print(
                    f"[upd {upd:4d}/{total_updates} steps={total_env_steps:7d} sps={total_env_steps/dt:6.0f}] "
                    f"trainWin={win_r*100:5.1f}% ret={ret_m:6.1f} "
                    f"pg={np.mean(pg_losses):+.3f} v={np.mean(v_losses):.2f} "
                    f"ent={np.mean(ents):.2f} kl={np.mean(kls):.3f} t={dt:.1f}s",
                    flush=True,
                )
                if upd % 20 == 0 and len(state_wins) > 1:
                    parts = [
                        f"{k}={np.mean(v[-20:])*100:.0f}%({len(v)})" if v else f"{k}=-%"
                        for k, v in state_wins.items()
                    ]
                    print(f"    byState: {' | '.join(parts)}", flush=True)

            if upd % eval_every == 0 or upd == total_updates:
                ev_clean = evaluate_struct_policy(
                    model, task, states_z[0][1], frame_skip=frame_skip, episodes=4, jitter_prob=0.0, max_steps=eval_max_steps
                )
                ev_jit = evaluate_struct_policy(
                    model, task, states_z[0][1], frame_skip=frame_skip, episodes=6, jitter_prob=0.10, max_steps=eval_max_steps
                )
                rec = {
                    "update": upd,
                    "steps": total_env_steps,
                    "clean_win": ev_clean["win_rate"],
                    "clean_max_x": ev_clean["mean_max_x"],
                    "clean_min_bhp": ev_clean["min_boss_hp"],
                    "jit10_win": ev_jit["win_rate"],
                    "jit10_max_x": ev_jit["mean_max_x"],
                    "jit10_min_bhp": ev_jit["min_boss_hp"],
                }
                metrics_log.append(rec)
                print(
                    f"  >> EVAL upd={upd}: cleanWin={ev_clean['win_rate']*100:.0f}% "
                    f"(x={ev_clean['mean_max_x']:.0f}, bhp={ev_clean['min_boss_hp']}) | "
                    f"jit10Win={ev_jit['win_rate']*100:.0f}% (x={ev_jit['mean_max_x']:.0f}, bhp={ev_jit['min_boss_hp']})",
                    flush=True,
                )
                score = ev_clean["win_rate"] * 1000 + ev_jit["win_rate"] * 1000 + ev_clean["mean_max_x"] * 0.05 - ev_clean["min_boss_hp"] * 10
                if score > best_metric:
                    best_metric = score
                    best_win_rate = max(best_win_rate, ev_clean["win_rate"])
                    tmp = out_dir / "best.pt.tmp"
                    torch.save(
                        {
                            "model": model.state_dict(),
                            "task": task,
                            "frame_skip": frame_skip,
                            "obs_dim": STRUCT_OBS_DIM,
                            "num_actions": NUM_PPO_ACTIONS,
                            "update": upd,
                            "eval": rec,
                        },
                        tmp,
                    )
                    os.replace(tmp, out_dir / "best.pt")

                if ev_clean["win_rate"] >= 1.0 and ev_jit["win_rate"] >= 0.83:
                    print(f"[PPO] TARGET SOLVED at upd={upd}! clean=100%, jit10={ev_jit['win_rate']*100:.0f}%", flush=True)
                    break
    finally:
        for pc in parent_conns:
            try:
                pc.send(("close", None))
            except Exception:
                pass
        for p in procs:
            p.join(timeout=2)

    # Record verified .bk2 movie of the best checkpoint
    best_p = out_dir / "best.pt"
    if best_p.exists():
        sd = torch.load(best_p, map_location=device, weights_only=True)
        model.load_state_dict(sd["model"])
        final_ev = evaluate_struct_policy(
            model,
            task,
            states_z[0][1],
            frame_skip=frame_skip,
            episodes=1,
            jitter_prob=0.0,
            max_steps=eval_max_steps,
            record_dir=out_dir / "replay",
        )
        print(f"[PPO] Recorded final replay for best.pt: {final_ev}", flush=True)

    (out_dir / "metrics.json").write_text(json.dumps(metrics_log, indent=2))
    return {"best_win_rate": best_win_rate, "updates": upd, "steps": total_env_steps}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--task", choices=("blw1", "blw2_warp", "plethora", "full_anypct"), default="blw1")
    p.add_argument("--out-dir", default="checkpoints/ppo_blw1")
    p.add_argument("--winning-trace", default="archives/plethora_boss_run5/best_trace.json")
    p.add_argument("--init-ckpt", default=None)
    p.add_argument("--envs", type=int, default=8)
    p.add_argument("--frame-skip", type=int, default=3)
    p.add_argument("--updates", type=int, default=400)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--ent-coef", type=float, default=0.005)
    p.add_argument("--kl-coef", type=float, default=0.01)
    p.add_argument("--critic-warmup", type=int, default=0)
    p.add_argument("--init-logit-scale", type=float, default=1.0)
    p.add_argument("--eval-every", type=int, default=40)
    args = p.parse_args()
    train_ppo(
        task=args.task,
        out_dir=Path(args.out_dir),
        winning_trace=Path(args.winning_trace) if args.winning_trace else None,
        init_ckpt=Path(args.init_ckpt) if args.init_ckpt else None,
        num_envs=args.envs,
        frame_skip=args.frame_skip,
        total_updates=args.updates,
        lr=args.lr,
        ent_coef=args.ent_coef,
        kl_coef=args.kl_coef,
        critic_warmup=args.critic_warmup,
        init_logit_scale=args.init_logit_scale,
        eval_every=args.eval_every,
    )


if __name__ == "__main__":
    main()

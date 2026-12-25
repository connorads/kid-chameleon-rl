"""Bit-exact Native Student MDP (frame_skip=2, 12 PPO actions) + Multi-Core Native Go-Explore.

Guarantees 100% zero-mismatch parity between:
- Native Go-Explore teacher / recovery rollouts,
- Structured-state BC / DAgger dataset extraction,
- Closed-loop neural policy evaluation, and
- Continuous .bk2 movie verification.
"""
from __future__ import annotations

import json
import math
import multiprocessing as mp
import os
import time
import zlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import stable_retro as retro

from src.actions import ACTION_START, ACTION_TABLE, BTN_IDX
from src.kc_ram import (
    BOSS_LEVELS,
    GAME_MODE_TITLECARD,
    LEVEL_BLW1,
    LEVEL_BLW2,
    LEVEL_PLETHORA,
    KidState,
    read_heady_pos,
    read_state,
    u8,
)
from src.struct_obs import NUM_PPO_ACTIONS, PPO_ACTION_INDICES, extract_struct_obs

NATIVE_FRAME_SKIP = 2

# Action sampling priors over the 12 PPO actions (index 0..11)
# 0:NOOP, 1:R+A, 2:L+A, 3:B, 4:R+A+B, 5:L+A+B, 6:DOWN, 7:D+R, 8:D+L, 9:D+B, 10:R+C, 11:L+C
NATIVE_PLATFORM_PROBS = np.array(
    [0.03, 0.24, 0.08, 0.08, 0.34, 0.10, 0.02, 0.03, 0.02, 0.02, 0.02, 0.02], dtype=np.float64
)
NATIVE_PLATFORM_PROBS /= NATIVE_PLATFORM_PROBS.sum()

NATIVE_WARP_PROBS = np.array(
    [0.04, 0.06, 0.06, 0.02, 0.04, 0.04, 0.14, 0.20, 0.20, 0.20, 0.00, 0.00], dtype=np.float64
)
NATIVE_WARP_PROBS /= NATIVE_WARP_PROBS.sum()

NATIVE_BOSS_PROBS = np.array(
    [0.04, 0.16, 0.16, 0.10, 0.24, 0.24, 0.02, 0.01, 0.01, 0.00, 0.01, 0.01], dtype=np.float64
)
NATIVE_BOSS_PROBS /= NATIVE_BOSS_PROBS.sum()


def ff_transition_native(env, prev_level: int, max_frames: int = 1200) -> tuple[int, KidState]:
    """Fast-forward Results tally + TitleCard (START pulse) until next active gameplay or Ending."""
    noop = ACTION_TABLE[0]
    start_vec = ACTION_TABLE[ACTION_START]
    st = read_state(env.get_ram())
    saw_tc = False
    frames = 0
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
        frames += 1
        st = read_state(env.get_ram())
    return frames, st


def step_native(
    env,
    ppo_action: int,
    prev_level: int,
    frame_skip: int = NATIVE_FRAME_SKIP,
) -> tuple[KidState, bool, int, np.ndarray | None]:
    """Execute one student action in the exact native MDP.

    Returns (state_after, transitioned_level, frames_consumed, last_rgb_frame).
    """
    act_vec = ACTION_TABLE[PPO_ACTION_INDICES[ppo_action]]
    ram_pre = env.get_ram()
    st_pre = read_state(ram_pre)
    b_held_pre = u8(ram_pre, 0xF816) != 0

    frames = 0
    transitioned = False
    last_rgb = None
    st = st_pre

    for sf in range(frame_skip):
        # Legal 1-frame grounded B release for clean rising-edge jumps; preserves airborne jump & crawl+B warp!
        if sf == 0 and act_vec[BTN_IDX["B"]] == 1 and b_held_pre and st_pre.movement not in (1, 3):
            step_vec = act_vec.copy()
            step_vec[BTN_IDX["B"]] = 0
            obs_rgb, _, _, _, _ = env.step(step_vec)
        else:
            obs_rgb, _, _, _, _ = env.step(act_vec)
        last_rgb = obs_rgb
        frames += 1
        st = read_state(env.get_ram())
        if st.is_ending:
            return st, True, frames, last_rgb
        if st.lives < st_pre.lives:
            return st, False, frames, last_rgb
        if st.is_level_clear or st.level_id != prev_level:
            ff_f, st = ff_transition_native(env, prev_level)
            frames += ff_f
            transitioned = True
            return st, transitioned, frames, last_rgb

    return st, transitioned, frames, last_rgb


def _cell_key(st: KidState, heady_y: int) -> tuple[int, ...]:
    if st.is_ending:
        return (999, 0, 0, 0, 0)
    if not st.in_game:
        return (st.level_id, -1, st.game_mode, st.helmet, 0)
    if st.level_id == LEVEL_BLW2 and 2450 <= st.kid_x <= 2550 and 40 <= st.kid_y <= 150:
        if 2496 <= st.kid_x <= 2525 and 75 <= st.kid_y <= 105:
            return (st.level_id, 10000 + st.kid_x, st.kid_y, int(st.movement == 1), st.helmet)
        return (st.level_id, 5000 + (st.kid_x // 8), st.kid_y // 8, int(st.movement == 1), st.helmet)
    if st.level_id == LEVEL_BLW2 and st.kid_y >= 540 and st.kid_x >= 2490 and 0 < st.telepad_timer < 90:
        return (st.level_id, 8000, st.telepad_timer // 15, st.helmet, min(st.lives, 5))
    if st.level_id == LEVEL_PLETHORA:
        return (st.level_id, st.kid_x // 32, st.kid_y // 32, heady_y // 40, st.boss_hp, min(st.lives, 3))
    return (st.level_id, st.kid_x // 24, st.kid_y // 24, st.helmet, min(st.lives, 5))


def _score_state(
    st: KidState,
    total_steps: int,
    heady_pos: tuple[int, int, int],
    target_level: int | None,
) -> float:
    if st.is_ending:
        return 1_000_000.0 - total_steps * 0.02
    rank = {LEVEL_BLW1: 0, LEVEL_BLW2: 1, 0x32: 2, LEVEL_PLETHORA: 3}.get(st.level_id, 0)
    base = rank * 10_000.0
    if not st.in_game:
        return base + 500.0 - total_steps * 0.01
    if st.level_id == LEVEL_BLW1:
        return base + st.kid_x + st.lives * 200.0 - total_steps * 0.02
    if st.level_id == LEVEL_BLW2:
        # BLW2 has a two-tier topology connected by a telepad at (2512, 575) -> (445, 130)!
        if st.kid_x < 400 and st.kid_y < 420:
            # Start ledge: drop down into cave at x=362
            dist_drop = abs(st.kid_x - 362) + abs(st.kid_y - 475)
            return base + max(0.0, 900.0 - dist_drop) + st.lives * 150.0 - total_steps * 0.02
        if st.kid_y >= 420:
            # Lower cave tier: race right to the telepad at (2522, 575) and let telepad_timer count 90 -> 0!
            pit_pen = -600.0 if st.kid_y > 605 else 0.0
            dist_tp = abs(st.kid_x - 2522) + 1.5 * abs(st.kid_y - 575)
            tp_bonus = (90 - st.telepad_timer) * 15.0 if (0 < st.telepad_timer < 90) else 0.0
            return base + 900.0 + max(0.0, 2600.0 - dist_tp) + tp_bonus + pit_pen + st.lives * 150.0 - total_steps * 0.02
        # Upper sky tier (x >= 400, y < 420, after telepad!): climb hill -> [P] blocks -> (2515, 95)
        dist_w = abs(st.kid_x - 2515) + 1.8 * abs(st.kid_y - 95)
        upper_bonus = 700.0 if (st.kid_x >= 2150 and st.kid_y <= 112) else 0.0
        crawl_b = 350.0 if (st.movement == 1 and dist_w < 30 and st.kid_y <= 102) else 0.0
        return base + 4000.0 + max(0.0, 3000.0 - dist_w) + upper_bonus + crawl_b + st.lives * 150.0 - total_steps * 0.02
    if st.level_id == LEVEL_PLETHORA:
        hx, hy, death_timer = heady_pos
        if st.boss_hp > 0:
            boss_prog = (37 - st.boss_hp) * 1500.0
            align = max(0.0, 260.0 - abs(st.kid_x - hx))
            above = 250.0 if (st.kid_y < hy and abs(st.kid_x - hx) < 120) else 0.0
            # Strongly prefer keeping Heady Metal lured into mid/lower arena (hy >= 160) and Kid off the y<90 ceiling!
            lure = max(-40, min(hy, 300)) * 2.2
            ceil_pen = -500.0 if st.kid_y < 90 else 0.0
            return base + boss_prog + align + above + lure + ceil_pen + st.lives * 300.0 + st.hp * 60.0 - total_steps * 0.01
        wobble_prog = (450 - min(death_timer, 450)) * 4.0
        fx = st.flag_x if st.flag_x > 0 else 48
        fy = st.flag_y if st.flag_y > 0 else 384
        dist_f = abs(st.kid_x - fx) + abs(st.kid_y - fy)
        return base + 60_000.0 + wobble_prog + max(0.0, 1000.0 - dist_f) + st.lives * 300.0 - total_steps * 0.01
    return base + st.kid_x - total_steps * 0.02


_W_ENV = None


def _init_native_worker() -> None:
    global _W_ENV
    _W_ENV = retro.make("KidChameleon-Genesis-v0", state="BlueLakeWoods1", render_mode=None)
    _W_ENV.reset()


def _native_worker_batch(args):
    (
        state_z,
        base_actions,
        seed,
        bursts,
        burst_steps,
        frame_skip,
        target_level,
        stop_on_ending,
        allow_death,
    ) = args
    env = _W_ENV
    rng = np.random.default_rng(seed)
    raw_state = zlib.decompress(state_z)

    # Read start state metadata
    env.em.set_state(raw_state)
    st0 = read_state(env.get_ram())
    start_lives = st0.lives

    local_best: dict[tuple[int, ...], tuple] = {}
    steps_run = 0

    for _ in range(bursts):
        env.em.set_state(raw_state)
        st = st0
        prev_lvl = st.level_id
        actions = list(base_actions)
        cur_steps = len(actions)

        near_warp = (
            st.level_id == LEVEL_BLW2 and 2496 <= st.kid_x <= 2525 and 75 <= st.kid_y <= 104
        )
        rem = burst_steps
        dead = False

        while rem > 0 and not dead:
            if near_warp:
                a = int(rng.choice(NUM_PPO_ACTIONS, p=NATIVE_WARP_PROBS))
                hold = int(rng.integers(1, 4))
            elif st.level_id == LEVEL_PLETHORA:
                a = int(rng.choice(NUM_PPO_ACTIONS, p=NATIVE_BOSS_PROBS))
                hold = int(rng.integers(2, 10))
            else:
                a = int(rng.choice(NUM_PPO_ACTIONS, p=NATIVE_PLATFORM_PROBS))
                hold = int(rng.integers(2, 12))
            hold = min(hold, rem)

            prev_bhp_step = st.boss_hp
            for k in range(hold):
                st, trans, _, _ = step_native(env, a, prev_lvl, frame_skip=frame_skip)
                actions.append(a)
                cur_steps += 1
                steps_run += 1

                if not allow_death and st.lives < start_lives and not st.is_ending:
                    dead = True
                    break

                if trans:
                    # Reject accidental normal BLW2 flag (0x02) when aiming for Plethora warp
                    if prev_lvl == LEVEL_BLW2 and st.level_id == 0x02:
                        dead = True
                        break
                    hp_info = read_heady_pos(env.get_ram()) if st.level_id == LEVEL_PLETHORA else (256, 40, 450)
                    key = _cell_key(st, hp_info[1])
                    sc = _score_state(st, cur_steps, hp_info, target_level)
                    prev_e = local_best.get(key)
                    if prev_e is None or sc > prev_e[0]:
                        snap = zlib.compress(env.em.get_state(), level=1)
                        local_best[key] = (
                            sc,
                            cur_steps,
                            snap,
                            list(actions),
                            {
                                "level_id": st.level_id,
                                "kid_x": st.kid_x,
                                "kid_y": st.kid_y,
                                "lives": st.lives,
                                "hp": st.hp,
                                "boss_hp": st.boss_hp,
                                "is_ending": st.is_ending,
                                "steps": cur_steps,
                            },
                        )
                    prev_lvl = st.level_id
                    if (stop_on_ending and st.is_ending) or (target_level is not None and st.level_id == target_level):
                        dead = True
                        break
                    break

                boss_hit = st.level_id == LEVEL_PLETHORA and st.boss_hp < prev_bhp_step
                prev_bhp_step = st.boss_hp

                # Record cell on end of hold, boss hit, or every step near 1px warp
                if near_warp or k == hold - 1 or boss_hit:
                    if st.in_game and st.kid_alive:
                        hp_info = read_heady_pos(env.get_ram()) if st.level_id == LEVEL_PLETHORA else (256, 40, 450)
                        key = _cell_key(st, hp_info[1])
                        sc = _score_state(st, cur_steps, hp_info, target_level)
                        prev_e = local_best.get(key)
                        if prev_e is None or sc > prev_e[0]:
                            snap = zlib.compress(env.em.get_state(), level=1)
                            local_best[key] = (
                                sc,
                                cur_steps,
                                snap,
                                list(actions),
                                {
                                    "level_id": st.level_id,
                                    "kid_x": st.kid_x,
                                    "kid_y": st.kid_y,
                                    "lives": st.lives,
                                    "hp": st.hp,
                                    "boss_hp": st.boss_hp,
                                    "is_ending": st.is_ending,
                                    "steps": cur_steps,
                                },
                            )

                if (
                    not near_warp
                    and st.level_id == LEVEL_BLW2
                    and 2496 <= st.kid_x <= 2525
                    and 75 <= st.kid_y <= 104
                ):
                    near_warp = True
                    break

            rem -= hold

    return steps_run, [(k, *v) for k, v in local_best.items()]


@dataclass
class NativeCell:
    key: tuple[int, ...]
    score: float
    steps: int
    state_z: bytes
    actions: list[int]
    meta: dict
    times_chosen: int = 0


def solve_native_segment(
    start_state_z: bytes,
    target_level: int | None = None,
    stop_on_ending: bool = True,
    max_seconds: float = 90.0,
    workers: int = 8,
    frame_skip: int = NATIVE_FRAME_SKIP,
    bursts_per_task: int = 8,
    burst_steps: int = 90,
    seed_offset: int = 0,
    pool: mp.pool.Pool | None = None,
    verbose: bool = True,
) -> tuple[bool, list[int], bytes, dict]:
    """Run native (fs=2, 12-action) Go-Explore from an arbitrary compressed Genesis savestate.

    Returns (solved, action_sequence, end_state_z, best_meta).
    """
    env = retro.make("KidChameleon-Genesis-v0", state="BlueLakeWoods1", render_mode=None)
    env.reset()
    env.em.set_state(zlib.decompress(start_state_z))
    st0 = read_state(env.get_ram())
    hp0 = read_heady_pos(env.get_ram()) if st0.level_id == LEVEL_PLETHORA else (256, 40, 450)
    env.close()

    root_key = _cell_key(st0, hp0[1])
    root_meta = {
        "level_id": st0.level_id,
        "kid_x": st0.kid_x,
        "kid_y": st0.kid_y,
        "lives": st0.lives,
        "hp": st0.hp,
        "boss_hp": st0.boss_hp,
        "is_ending": st0.is_ending,
        "steps": 0,
    }
    archive: dict[tuple[int, ...], NativeCell] = {
        root_key: NativeCell(
            key=root_key,
            score=_score_state(st0, 0, hp0, target_level),
            steps=0,
            state_z=start_state_z,
            actions=[],
            meta=root_meta,
        )
    }

    own_pool = pool is None
    if own_pool:
        ctx = mp.get_context("spawn")
        pool = ctx.Pool(processes=workers, initializer=_init_native_worker)

    rng = np.random.default_rng(2026 + seed_offset)
    t0 = time.perf_counter()
    total_steps = 0
    iteration = 0
    solved_cell: NativeCell | None = None

    try:
        while time.perf_counter() - t0 < max_seconds:
            iteration += 1
            cells = list(archive.values())

            # Focus on highest stage reached
            max_rank = max(
                {LEVEL_BLW1: 0, LEVEL_BLW2: 1, 0x32: 2, LEVEL_PLETHORA: 3}.get(c.meta["level_id"], 0)
                for c in cells
            )
            front = [
                c
                for c in cells
                if {LEVEL_BLW1: 0, LEVEL_BLW2: 1, 0x32: 2, LEVEL_PLETHORA: 3}.get(c.meta["level_id"], 0) == max_rank
            ]
            # Split workers: half top-score progress frontier, half novelty-weighted
            is_pleth = front[0].meta["level_id"] == LEVEL_PLETHORA
            selected: list[NativeCell] = []
            for w_i in range(workers):
                if is_pleth:
                    min_bhp = min(c.meta["boss_hp"] for c in front)
                    band = 3 if w_i < workers // 2 else 10
                    cand = [c for c in front if c.meta["boss_hp"] <= min_bhp + band] or front
                else:
                    cand = front

                if w_i < workers // 2:
                    # Top-scoring cells weighted by freshness
                    cand_s = sorted(cand, key=lambda c: c.score, reverse=True)[: max(8, len(cand) // 6)]
                    ws = np.array([1.0 / (1.0 + c.times_chosen) for c in cand_s], dtype=np.float64)
                    ws /= ws.sum()
                    chosen = cand_s[int(rng.choice(len(cand_s), p=ws))]
                else:
                    ws = np.array([1.0 / math.sqrt(1.0 + c.times_chosen) for c in cand], dtype=np.float64)
                    ws /= ws.sum()
                    chosen = cand[int(rng.choice(len(cand), p=ws))]
                chosen.times_chosen += 1
                selected.append(chosen)

            tasks = [
                (
                    c.state_z,
                    c.actions,
                    int(rng.integers(0, 2**31 - 1)),
                    bursts_per_task,
                    burst_steps,
                    frame_skip,
                    target_level,
                    stop_on_ending,
                    False,
                )
                for c in selected
            ]
            results = pool.map(_native_worker_batch, tasks)
            for s_run, disc in results:
                total_steps += s_run
                for k, sc, steps_c, snap, acts, meta in disc:
                    ex = archive.get(k)
                    if ex is None or sc > ex.score:
                        nc = NativeCell(key=k, score=sc, steps=steps_c, state_z=snap, actions=acts, meta=meta)
                        archive[k] = nc
                        if (stop_on_ending and meta["is_ending"]) or (
                            target_level is not None and meta["level_id"] == target_level
                        ):
                            if solved_cell is None or nc.score > solved_cell.score:
                                solved_cell = nc

            if solved_cell is not None:
                if verbose:
                    dt = time.perf_counter() - t0
                    print(
                        f"  [native-ge] SOLVED in {dt:.1f}s ({total_steps:,} steps, cells={len(archive)}): "
                        f"{solved_cell.meta}",
                        flush=True,
                    )
                return True, solved_cell.actions, solved_cell.state_z, solved_cell.meta

            if verbose and iteration % 10 == 0:
                best = max(archive.values(), key=lambda c: c.score)
                dt = time.perf_counter() - t0
                print(
                    f"  [native-ge it={iteration:3d} t={dt:5.1f}s fps={total_steps*frame_skip/dt:6.0f}] "
                    f"cells={len(archive):5d} lvl={best.meta['level_id']:#x} "
                    f"x={best.meta['kid_x']} y={best.meta['kid_y']} bhp={best.meta['boss_hp']} "
                    f"steps={best.steps}",
                    flush=True,
                )
    finally:
        if own_pool:
            pool.close()
            pool.join()

    best = max(archive.values(), key=lambda c: c.score)
    return False, best.actions, best.state_z, best.meta


def capture_blw1_start() -> bytes:
    env = retro.make("KidChameleon-Genesis-v0", state="BlueLakeWoods1", render_mode=None)
    env.reset()
    st = read_state(env.get_ram())
    while not (st.in_game and st.kid_alive):
        env.step(ACTION_TABLE[0])
        st = read_state(env.get_ram())
    sz = zlib.compress(env.em.get_state(), level=1)
    env.close()
    return sz


def extract_native_episode(
    start_state_z: bytes,
    actions: list[int],
    frame_skip: int = NATIVE_FRAME_SKIP,
) -> tuple[np.ndarray, np.ndarray, bytes, KidState]:
    """Replay a native action list from start_state_z and extract exact (obs, actions) pairs."""
    env = retro.make("KidChameleon-Genesis-v0", state="BlueLakeWoods1", render_mode=None)
    env.reset()
    env.em.set_state(zlib.decompress(start_state_z))

    obs_list: list[np.ndarray] = []
    act_list: list[int] = []
    st = read_state(env.get_ram())
    prev_lvl = st.level_id

    for a in actions:
        ram = env.get_ram()
        st = read_state(ram)
        obs_list.append(extract_struct_obs(ram, st, mode="any_percent"))
        act_list.append(a)
        st, trans, _, _ = step_native(env, a, prev_lvl, frame_skip=frame_skip)
        if trans:
            prev_lvl = st.level_id
        if st.is_ending:
            break

    end_z = zlib.compress(env.em.get_state(), level=1)
    env.close()
    return np.stack(obs_list, axis=0), np.asarray(act_list, dtype=np.int64), end_z, st

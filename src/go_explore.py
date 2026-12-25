"""Multi-core Go-Explore archive search for Kid Chameleon on stock stable-retro.

Uses Genesis Plus GX savestates (`em.get_state` / `em.set_state`) with zlib
compression and exact run-length action traces so every discovered cell can be
replayed deterministically from the root state without savestate stitching.
"""
from __future__ import annotations

import argparse
import heapq
import json
import math
import multiprocessing as mp
import os
import time
import zlib
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import stable_retro as retro

from src.actions import (
    ACTION_START,
    ACTION_TABLE,
    BOSS_WEIGHTS,
    GAMEPLAY_ACTION_INDICES,
    PLATFORM_WEIGHTS,
    VERTICAL_CLIMB_WEIGHTS,
)
from src.kc_ram import (
    ADDR_LEVEL_HEIGHT_BLK,
    ADDR_LEVEL_LAYOUT,
    ADDR_LEVEL_WIDTH_BLK,
    BOSS_LEVELS,
    GAME_MODE_ENDSEQUENCE,
    GAME_MODE_INGAME,
    GAME_MODE_TITLECARD,
    LEVEL_BLW2,
    LEVEL_FINAL_MARATHON,
    LEVEL_PLETHORA,
    KidState,
    read_heady_pos,
    read_state,
    u16,
)

# Worker-local emulator instance & per-stage WRAM Level_Layout BFS distance cache
_WORKER_ENV = None
_BFS_CACHE: dict[tuple[int, int, int], np.ndarray] = {}


def _lookup_bfs_dist(ram: np.ndarray, st: KidState) -> float | None:
    """Compute/lookup shortest-path tile distance to exit flag on 68k WRAM Level_Layout ($FFFFA652)."""
    if st.flag_x <= 0 or st.flag_y <= 0:
        return None
    w_blk = u16(ram, ADDR_LEVEL_WIDTH_BLK)
    h_blk = u16(ram, ADDR_LEVEL_HEIGHT_BLK)
    if not (1 <= w_blk <= 300 and 1 <= h_blk <= 160):
        return None
    fx = min(w_blk - 1, max(0, st.flag_x // 16))
    fy = min(h_blk - 1, max(0, st.flag_y // 16))
    cache_key = (st.level_id, fx, fy)
    dist = _BFS_CACHE.get(cache_key)
    if dist is None:
        # Build tile traversal cost grid directly from 68k WRAM Level_Layout
        cost = np.ones((h_blk, w_blk), dtype=np.int16)
        ys = np.arange(h_blk)[:, None]
        xs = np.arange(w_blk)[None, :]
        offs = (ADDR_LEVEL_LAYOUT + 2 * (ys * w_blk + xs)) & 0xFFFF
        cells = ram[offs].astype(np.uint16) | (ram[(offs + 1) & 0xFFFF].astype(np.uint16) << 8)
        col = (cells >> 12) & 0x7
        blk = (cells >> 8) & 0xF
        prize = (blk >= 1) & (blk <= 5)
        solid = (col != 0) | ((blk >= 1) & (blk <= 9) & (blk != 6))
        cost[solid] = 10
        cost[prize] = 2

        dist = np.full((h_blk, w_blk), 1_000_000, dtype=np.int32)
        dist[fy, fx] = 0
        pq: list[tuple[int, int, int]] = [(0, fy, fx)]
        while pq:
            d, y, x = heapq.heappop(pq)
            if d > dist[y, x]:
                continue
            for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                ny, nx = y + dy, x + dx
                if 0 <= ny < h_blk and 0 <= nx < w_blk:
                    nd = d + int(cost[ny, nx])
                    if nd < dist[ny, nx]:
                        dist[ny, nx] = nd
                        heapq.heappush(pq, (nd, ny, nx))
        _BFS_CACHE[cache_key] = dist
    kx = min(w_blk - 1, max(0, st.kid_x // 16))
    ky = min(h_blk - 1, max(0, st.kid_y // 16))
    return float(dist[ky, kx])


def _init_worker(state_name: str) -> None:
    global _WORKER_ENV
    _WORKER_ENV = retro.make("KidChameleon-Genesis-v0", state=state_name, render_mode=None)
    _WORKER_ENV.reset()


def make_cell_key(st: KidState, mode: str, heady_y: int = 0, teleports: int = 0) -> tuple[int, ...]:
    """Coarse cell key that avoids aliasing across levels, helmets, warps, teleports, and bosses."""
    if st.is_ending:
        return (999, 0, 0, 0, 0)
    if not st.in_game:
        return (st.level_id, -1, st.game_mode, st.helmet, 0)

    # Fine-grain cell resolution near the BLW2 Plethora warp block (2515, 95)
    if mode == "any_percent" and st.level_id == LEVEL_BLW2:
        if 2440 <= st.kid_x <= 2580 and 40 <= st.kid_y <= 160:
            # 1-pixel precision right around (2515, 95), 8px nearby
            if 2495 <= st.kid_x <= 2535 and 75 <= st.kid_y <= 115:
                return (st.level_id, 10000 + st.kid_x, st.kid_y, st.movement == 1, st.helmet)
            return (st.level_id, 5000 + (st.kid_x // 8), st.kid_y // 8, st.movement == 1, st.helmet)

    if st.level_id == LEVEL_PLETHORA:
        # Include Heady Metal's Y bucket so archive keeps lured-down boss states!
        return (st.level_id, st.kid_x // 32, st.kid_y // 32, heady_y // 48, st.boss_hp, min(st.lives, 3))

    if st.level_id in BOSS_LEVELS:
        # Boss arenas are small; track exact boss HP + coarse position + player HP/lives
        return (st.level_id, st.kid_x // 32, st.kid_y // 32, st.boss_hp, min(st.lives, 3), min(st.hp, 2))

    if 0 < st.telepad_timer < 90:
        return (st.level_id, st.kid_x // 24, st.kid_y // 24, 900 + st.telepad_timer // 15, min(teleports, 4))

    return (st.level_id, st.kid_x // 24, st.kid_y // 24, st.helmet, min(teleports, 4), min(st.lives, 5))


def score_state(
    st: KidState,
    mode: str,
    level_order: dict[int, int],
    total_frames: int,
    heady_pos: tuple[int, int, int] = (256, 40, 450),
    teleports: int = 0,
    bfs_dist: float | None = None,
) -> float:
    """Monotonic-ish progress score used to pick better trajectories into the same cell."""
    if st.is_ending:
        return 1_000_000.0 - total_frames * 0.01

    stage_rank = level_order.get(st.level_id, 0)
    base = stage_rank * 10_000.0

    if not st.in_game:
        return base + 500.0 - total_frames * 0.005

    if mode == "any_percent" and st.level_id == LEVEL_BLW2:
        # Guide toward the Plethora warp prize block at (2515, 95)
        dist_warp = abs(st.kid_x - 2515) + 1.5 * abs(st.kid_y - 95)
        crawl_bonus = 250.0 if (st.movement == 1 and dist_warp < 40) else 0.0
        return base + max(0.0, 4000.0 - dist_warp) + crawl_bonus + st.lives * 100.0 - total_frames * 0.005

    if st.level_id == LEVEL_PLETHORA:
        hx, hy, death_timer = heady_pos
        if st.boss_hp > 0:
            boss_prog = (37 - st.boss_hp) * 1500.0
            # Reward luring Heady Metal down (higher hy) and positioning above/aligned with its head!
            align = max(0.0, 260.0 - abs(st.kid_x - hx))
            above = 250.0 if (st.kid_y < hy and abs(st.kid_x - hx) < 120) else 0.0
            lure = min(hy, 260) * 1.2
            return base + boss_prog + align + above + lure + st.lives * 300.0 + st.hp * 60.0 - total_frames * 0.005
        else:
            # Boss is dying (death_timer 450->0) then exit flag spawns at (48, 384)!
            wobble_prog = (450 - min(death_timer, 450)) * 4.0
            flag_x = st.flag_x if st.flag_x > 0 else 48
            flag_y = st.flag_y if st.flag_y > 0 else 384
            dist_flag = abs(st.kid_x - flag_x) + abs(st.kid_y - flag_y)
            return base + 60_000.0 + wobble_prog + max(0.0, 1000.0 - dist_flag) + st.lives * 300.0 - total_frames * 0.005

    if st.level_id in BOSS_LEVELS:
        if st.boss_hp > 0:
            boss_prog = (100 - st.boss_hp) * 300.0
            return base + boss_prog + st.lives * 250.0 + st.hp * 60.0 - total_frames * 0.005
        else:
            flag_x = st.flag_x if st.flag_x > 0 else 48
            flag_y = st.flag_y if st.flag_y > 0 else 384
            dist_flag = abs(st.kid_x - flag_x) + abs(st.kid_y - flag_y)
            return base + 20_000.0 + max(0.0, 1000.0 - dist_flag) + st.lives * 250.0 - total_frames * 0.005

    # Standard stage: WRAM Level_Layout BFS flow-field distance (navigates switchbacks & towers!)
    if bfs_dist is not None:
        prog = max(0.0, 6000.0 - bfs_dist * 16.0)
    else:
        flag_x = st.flag_x if st.flag_x > 0 else st.level_w_px
        flag_y = st.flag_y if st.flag_y > 0 else st.kid_y
        dist_flag = abs(st.kid_x - flag_x) + abs(st.kid_y - flag_y)
        max_dist = max(float(st.level_w_px + st.level_h_px), 1000.0)
        prog = max(0.0, max_dist - dist_flag)
    tp_bonus = (90 - st.telepad_timer) * 12.0 if (0 < st.telepad_timer < 90) else 0.0
    # Universal multi-tier telepad bonus: taking a telepad unlocks a higher tier in the level!
    return base + prog + min(teleports, 4) * 3500.0 + tp_bonus + st.lives * 80.0 + st.hp * 20.0 - total_frames * 0.005


def _append_rle(trace: list[tuple[int, int]], a_idx: int, count: int) -> None:
    if count <= 0:
        return
    if trace and trace[-1][0] == a_idx:
        trace[-1] = (a_idx, trace[-1][1] + count)
    else:
        trace.append((a_idx, count))


def _fast_forward_transition(env, trace: list[tuple[int, int]], prev_level: int, max_frames: int = 1100) -> tuple[int, KidState]:
    """Advance deterministically through Results tally and TitleCard (START pulse)."""
    noop = ACTION_TABLE[0]
    start_vec = ACTION_TABLE[ACTION_START]
    frames = 0
    st = read_state(env.get_ram())
    saw_titlecard = False
    for f in range(max_frames):
        if st.is_ending:
            break
        if st.game_mode == GAME_MODE_TITLECARD:
            saw_titlecard = True
        if saw_titlecard and st.in_game and st.kid_alive and not st.is_level_clear and st.level_id != prev_level:
            break
        if st.game_mode == GAME_MODE_TITLECARD and f % 16 == 4:
            env.step(start_vec)
            _append_rle(trace, ACTION_START, 1)
        else:
            env.step(noop)
            _append_rle(trace, 0, 1)
        frames += 1
        st = read_state(env.get_ram())
    return frames, st
def _run_bursts(args: tuple) -> tuple[int, list[tuple]]:
    """Worker: restore a cell savestate and run K randomised action-macro bursts."""
    (
        state_z,
        base_trace,
        base_frames,
        base_lives,
        base_teleports,
        mode,
        level_order,
        n_bursts,
        burst_frames,
        seed,
        target_level_id,
    ) = args

    env = _WORKER_ENV
    raw_state = zlib.decompress(state_z)
    rng = np.random.default_rng(seed)

    # Best discovery per cell within this worker batch
    local_best: dict[tuple[int, ...], tuple[float, int, bytes, list[tuple[int, int]], dict]] = {}
    frames_run = 0

    for b_idx in range(n_bursts):
        env.em.set_state(raw_state)
        st0 = read_state(env.get_ram())
        trace = list(base_trace)
        cur_frames = base_frames
        prev_level = st0.level_id
        cur_teleports = base_teleports
        last_x, last_y = st0.kid_x, st0.kid_y

        # Pick action weights and hold lengths for this burst
        # Only enter micro-crawl warp mode once Kid is actually standing ON the prize block (y <= 104)!
        near_warp = (
            mode == "any_percent"
            and st0.level_id == LEVEL_BLW2
            and 2495 <= st0.kid_x <= 2535
            and 75 <= st0.kid_y <= 104
        )
        in_boss = st0.level_id in BOSS_LEVELS

        if near_warp:
            # Fine micro-adjustments on the block at (2515, 95): crawl left/right, down, down+B
            warp_actions = np.array([0, 1, 2, 10, 11, 12, 13], dtype=np.int32)
            warp_probs = np.array([0.04, 0.14, 0.14, 0.14, 0.18, 0.18, 0.18])
            hold_min, hold_max = 1, 5
        elif in_boss:
            weights = BOSS_WEIGHTS
            hold_min, hold_max = 3, 16
        elif mode == "main_route" and (st0.level_h_px > 600 or st0.helmet == 6):
            weights = VERTICAL_CLIMB_WEIGHTS
            # Short 3-14f holds let Iron Knight tap C rapidly while clinging (mov==4)!
            hold_min, hold_max = (2, 10) if st0.movement == 4 else (3, 18)
        else:
            weights = PLATFORM_WEIGHTS
            hold_min, hold_max = 4, 24

        rem = burst_frames
        # Dedicated legal rapid-tap C wall-climb burst when Iron Knight (hlm==6) is on a vertical tower!
        climb_dir = 0
        if mode == "main_route" and st0.helmet == 6 and (st0.movement == 4 or rng.random() < 0.30):
            climb_dir = -1 if rng.random() < 0.5 else 1
        climb_phase = 0
        while rem > 0:
            if climb_dir != 0:
                if climb_dir < 0:
                    a_idx = 26 if (climb_phase % 2 == 0) else 22  # UP+LEFT+C / UP+LEFT
                else:
                    a_idx = 27 if (climb_phase % 2 == 0) else 23  # UP+RIGHT+C / UP+RIGHT
                climb_phase += 1
                hold = min(3, rem)
                if climb_phase >= 32:
                    climb_dir = 0  # Switch back to free platforming after climbing ~100px to hop off ledge!
            elif near_warp:
                a_idx = int(rng.choice(warp_actions, p=warp_probs))
                hold = min(int(rng.integers(hold_min, hold_max + 1)), rem)
            else:
                a_idx = int(rng.choice(GAMEPLAY_ACTION_INDICES, p=weights))
                hold = min(int(rng.integers(hold_min, hold_max + 1)), rem)
            act_vec = ACTION_TABLE[a_idx]

            dead = False
            recorded = 0
            for _ in range(hold):
                env.step(act_vec)
                frames_run += 1
                cur_frames += 1
                recorded += 1
                ram = env.get_ram()
                st = read_state(ram)
                if st.in_game and st.kid_alive and st.level_id == prev_level:
                    if abs(st.kid_x - last_x) + abs(st.kid_y - last_y) > 260:
                        cur_teleports += 1
                    last_x, last_y = st.kid_x, st.kid_y

                # Stop early on life loss (unless we transitioned to a new level or ending!)
                if st.lives < base_lives and st.level_id == prev_level and not st.is_ending:
                    # On boss levels, allow surviving if we dealt boss damage and still have lives > 0
                    if not (st.level_id in BOSS_LEVELS and st.lives >= 1 and st.boss_hp < st0.boss_hp):
                        dead = True
                        break

                # On boss levels, sample IMMEDIATELY whenever boss_hp decreases!
                hp_info = read_heady_pos(ram) if st.level_id == LEVEL_PLETHORA else (256, 40, 450)
                if st.level_id in BOSS_LEVELS and st.boss_hp < st0.boss_hp and st.in_game and st.kid_alive:
                    key = make_cell_key(st, mode, hp_info[1], cur_teleports)
                    sc = score_state(st, mode, level_order, cur_frames, hp_info, cur_teleports)
                    prev_entry = local_best.get(key)
                    if prev_entry is None or sc > prev_entry[0]:
                        snap = zlib.compress(env.em.get_state(), level=1)
                        t_copy = list(trace)
                        if recorded > 0:
                            _append_rle(t_copy, a_idx, recorded)
                        meta = {
                            "level_id": st.level_id,
                            "game_mode": st.game_mode,
                            "kid_x": st.kid_x,
                            "kid_y": st.kid_y,
                            "helmet": st.helmet,
                            "lives": st.lives,
                            "hp": st.hp,
                            "boss_hp": st.boss_hp,
                            "score": st.score,
                            "frames": cur_frames,
                            "teleports": cur_teleports,
                        }
                        local_best[key] = (sc, cur_frames, snap, t_copy, meta)

                # Detect level clear (meta==0xA0), level transition, TitleCard, or Ending!
                if st.is_ending or st.is_level_clear or st.level_id != prev_level or st.game_mode == GAME_MODE_TITLECARD:
                    _append_rle(trace, a_idx, recorded)
                    recorded = 0
                    if not st.is_ending:
                        ff_f, st = _fast_forward_transition(env, trace, prev_level)
                        frames_run += ff_f
                        cur_frames += ff_f
                    if mode == "any_percent" and prev_level == LEVEL_BLW2 and st.level_id == 0x02:
                        dead = True
                        break
                    if mode == "main_route" and st.level_id >= 0x49:
                        # Skip Elsewhere bonus dead-end warps so main_route chains sequential numbered stages
                        dead = True
                        break
                    if st.level_id != prev_level:
                        cur_teleports = 0
                        last_x, last_y = st.kid_x, st.kid_y
                    hp_after = read_heady_pos(env.get_ram()) if st.level_id == LEVEL_PLETHORA else (256, 40, 450)
                    key = make_cell_key(st, mode, hp_after[1], cur_teleports)
                    sc = score_state(st, mode, level_order, cur_frames, hp_after, cur_teleports)
                    prev_entry = local_best.get(key)
                    if prev_entry is None or sc > prev_entry[0]:
                        snap = zlib.compress(env.em.get_state(), level=1)
                        meta = {
                            "level_id": st.level_id,
                            "game_mode": st.game_mode,
                            "kid_x": st.kid_x,
                            "kid_y": st.kid_y,
                            "helmet": st.helmet,
                            "lives": st.lives,
                            "hp": st.hp,
                            "boss_hp": st.boss_hp,
                            "score": st.score,
                            "frames": cur_frames,
                            "teleports": cur_teleports,
                        }
                        local_best[key] = (sc, cur_frames, snap, list(trace), meta)
                    prev_level = st.level_id
                    if st.is_ending or (target_level_id is not None and st.level_id == target_level_id):
                        dead = True
                        break
                    break

                # Sample cell every hold (or every frame near the 1px Plethora warp!)
                if near_warp or (recorded == hold):
                    if st.in_game and st.kid_alive:
                        key = make_cell_key(st, mode, hp_info[1], cur_teleports)
                        bfs_d = _lookup_bfs_dist(ram, st) if (mode == "main_route" and st.level_id not in BOSS_LEVELS) else None
                        sc = score_state(st, mode, level_order, cur_frames, hp_info, cur_teleports, bfs_dist=bfs_d)
                        prev_entry = local_best.get(key)
                        if prev_entry is None or sc > prev_entry[0]:
                            snap = zlib.compress(env.em.get_state(), level=1)
                            t_copy = list(trace)
                            if recorded > 0:
                                t_copy.append((a_idx, recorded))
                            meta = {
                                "level_id": st.level_id,
                                "game_mode": st.game_mode,
                                "kid_x": st.kid_x,
                                "kid_y": st.kid_y,
                                "helmet": st.helmet,
                                "lives": st.lives,
                                "hp": st.hp,
                                "boss_hp": st.boss_hp,
                                "score": st.score,
                                "frames": cur_frames,
                                "teleports": cur_teleports,
                            }
                            local_best[key] = (sc, cur_frames, snap, t_copy, meta)

                # Dynamically enter near-warp fine mode only once Kid lands ON the block (y <= 104)!
                if (
                    not near_warp
                    and mode == "any_percent"
                    and st.level_id == LEVEL_BLW2
                    and 2495 <= st.kid_x <= 2535
                    and 75 <= st.kid_y <= 104
                ):
                    near_warp = True
                    warp_actions = np.array([0, 1, 2, 10, 11, 12, 13], dtype=np.int32)
                    warp_probs = np.array([0.04, 0.14, 0.14, 0.14, 0.18, 0.18, 0.18])
                    hold_min, hold_max = 1, 5
                    break

            if recorded > 0:
                trace.append((a_idx, recorded))
            rem -= hold
            if dead:
                break

    discoveries = [(k, *v) for k, v in local_best.items()]
    return frames_run, discoveries


@dataclass
class ArchiveCell:
    key: tuple[int, ...]
    score: float
    frames: int
    state_z: bytes
    trace: list[tuple[int, int]]
    meta: dict
    times_chosen: int = 0


def run_go_explore(
    start_state: str = "BlueLakeWoods1",
    mode: str = "any_percent",
    workers: int = 8,
    max_seconds: float = 120.0,
    bursts_per_task: int = 8,
    burst_frames: int = 240,
    out_dir: Path = Path("archives/spike"),
    stop_on_level: int | None = None,
    stop_on_ending: bool = True,
    seed_trace_path: Path | None = None,
    stop_on_any_new_level: bool = False,
) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)

    # Dynamic level ordering as new levels are encountered
    level_order: dict[int, int] = {
        0x00: 0,
        0x01: 1,
        0x02: 2,
        0x03: 3,
        0x32: 10,
        0x33: 11,
    }

    # Bootstrap root cell (either fresh spawn or replayed from a prior seed trace)
    env = retro.make("KidChameleon-Genesis-v0", state=start_state, render_mode=None)
    env.reset()
    if seed_trace_path is not None and seed_trace_path.exists():
        sd = json.loads(seed_trace_path.read_text())
        root_trace = [(int(a), int(n)) for a, n in sd["trace"]]
        boot_frames = 0
        for a, n in root_trace:
            av = ACTION_TABLE[a]
            for _ in range(n):
                env.step(av)
                boot_frames += 1
        st = read_state(env.get_ram())
    else:
        noop = ACTION_TABLE[0]
        boot_frames = 0
        st = read_state(env.get_ram())
        while (not st.in_game or not st.kid_alive) and boot_frames < 300:
            env.step(noop)
            boot_frames += 1
            st = read_state(env.get_ram())
        root_trace = [(0, boot_frames)] if boot_frames > 0 else []
    root_snap = zlib.compress(env.em.get_state(), level=1)
    root_key = make_cell_key(st, mode)
    root_score = score_state(st, mode, level_order, boot_frames)
    root_meta = {
        "level_id": st.level_id,
        "game_mode": st.game_mode,
        "kid_x": st.kid_x,
        "kid_y": st.kid_y,
        "helmet": st.helmet,
        "lives": st.lives,
        "hp": st.hp,
        "boss_hp": st.boss_hp,
        "score": st.score,
        "frames": boot_frames,
    }
    env.close()

    archive: dict[tuple[int, ...], ArchiveCell] = {
        root_key: ArchiveCell(
            key=root_key,
            score=root_score,
            frames=boot_frames,
            state_z=root_snap,
            trace=root_trace,
            meta=root_meta,
        )
    }
    best_cell = archive[root_key]
    best_by_level: dict[int, ArchiveCell] = {st.level_id: best_cell}
    root_level_id = st.level_id

    print(
        f"[Go-Explore] start={start_state} mode={mode} workers={workers} "
        f"root=lvl 0x{st.level_id:02X} pos=({st.kid_x},{st.kid_y}) flag=({st.flag_x},{st.flag_y})"
    )

    t0 = time.perf_counter()
    total_frames = 0
    gen = 0
    rng = np.random.default_rng(42)
    solved = False

    with mp.Pool(workers, initializer=_init_worker, initargs=(start_state,)) as pool:
        while time.perf_counter() - t0 < max_seconds:
            gen += 1
            cells = list(archive.values())

            # Focus selection on frontier: top-ranked levels (+ split tight/wide boss HP bands on boss levels!)
            max_rank = max(level_order.get(c.meta["level_id"], 0) for c in cells)
            frontier = [c for c in cells if level_order.get(c.meta["level_id"], 0) >= max_rank]
            if frontier and frontier[0].meta["level_id"] in BOSS_LEVELS:
                min_bhp = min(c.meta["boss_hp"] for c in frontier)
                tight = [c for c in frontier if c.meta["boss_hp"] <= min_bhp + 3]
                wide = [c for c in frontier if c.meta["boss_hp"] <= min_bhp + 10]
                if not tight:
                    tight = frontier
                if not wide:
                    wide = frontier
                # 4 workers exploit tight lowest-HP frontier; 4 workers explore wider HP band (prevents ceiling lock-in!)
                t_scores = np.array([c.score for c in tight], dtype=np.float64)
                t_norm = (t_scores - t_scores.min()) / (t_scores.max() - t_scores.min() + 1e-6)
                t_vis = np.array([c.times_chosen for c in tight], dtype=np.float64)
                t_w = (0.08 + t_norm**2) / (np.sqrt(t_vis) + 1.0)
                t_w /= t_w.sum()

                w_vis = np.array([c.times_chosen for c in wide], dtype=np.float64)
                w_w = 1.0 / (w_vis + 1.0)
                w_w /= w_w.sum()

                n_prog = workers // 2
                n_nov = workers - n_prog
                chosen_cells = [tight[int(i)] for i in rng.choice(len(tight), size=n_prog, replace=len(tight) < n_prog, p=t_w)]
                chosen_cells += [wide[int(i)] for i in rng.choice(len(wide), size=n_nov, replace=len(wide) < n_nov, p=w_w)]
                tasks = []
                for c in chosen_cells:
                    c.times_chosen += 1
                    tasks.append(
                        (
                            c.state_z,
                            c.trace,
                            c.frames,
                            c.meta["lives"],
                            c.meta.get("teleports", 0),
                            mode,
                            level_order,
                            bursts_per_task,
                            burst_frames,
                            int(rng.integers(0, 2**31 - 1)),
                            stop_on_level,
                        )
                    )
                results = pool.map(_run_bursts, tasks)
                new_cells = 0
                improved = 0
                for f_run, discoveries in results:
                    total_frames += f_run
                    for key, sc, frames, snap, trace, meta in discoveries:
                        lvl = meta["level_id"]
                        if lvl not in level_order:
                            level_order[lvl] = max(level_order.values()) + 1
                        existing = archive.get(key)
                        if existing is None:
                            cell = ArchiveCell(key=key, score=sc, frames=frames, state_z=snap, trace=trace, meta=meta)
                            archive[key] = cell
                            new_cells += 1
                            if sc > best_cell.score:
                                best_cell = cell
                            prev_lvl_best = best_by_level.get(lvl)
                            if prev_lvl_best is None or sc > prev_lvl_best.score:
                                best_by_level[lvl] = cell
                        elif sc > existing.score + 1e-3:
                            existing.score = sc
                            existing.frames = frames
                            existing.state_z = snap
                            existing.trace = trace
                            existing.meta = meta
                            improved += 1
                            if sc > best_cell.score:
                                best_cell = existing
                            prev_lvl_best = best_by_level.get(lvl)
                            if prev_lvl_best is None or sc > prev_lvl_best.score:
                                best_by_level[lvl] = existing
                        if stop_on_ending and meta["game_mode"] == GAME_MODE_ENDSEQUENCE:
                            solved = True
                        if stop_on_level is not None and lvl == stop_on_level:
                            solved = True
                        if stop_on_any_new_level and lvl != root_level_id and meta["game_mode"] == GAME_MODE_INGAME:
                            solved = True

                elapsed = time.perf_counter() - t0
                if gen % 5 == 0 or solved or (new_cells > 0 and gen <= 5):
                    lvls_str = ",".join(f"0x{l:02X}" for l in sorted(best_by_level))
                    bm = best_cell.meta
                    print(
                        f"[gen={gen:4d} t={elapsed:5.1f}s fps={total_frames/elapsed:7.0f}] "
                        f"cells={len(archive):5d} (+{new_cells:3d}/~{improved:2d}) "
                        f"lvls=[{lvls_str}] best=lvl0x{bm['level_id']:02X} "
                        f"pos=({bm['kid_x']},{bm['kid_y']}) hlm={bm['helmet']} "
                        f"bossHP={bm['boss_hp']} f={bm['frames']} sc={best_cell.score:.1f}",
                        flush=True,
                    )
                if solved:
                    print(f"[Go-Explore] TARGET REACHED in {elapsed:.1f}s ({total_frames:,} frames)!")
                    break
                continue
            elif len(frontier) < workers * 2:
                frontier = cells

            scores = np.array([c.score for c in frontier], dtype=np.float64)
            s_min, s_max = scores.min(), scores.max()
            norm_s = (scores - s_min) / (s_max - s_min + 1e-6)
            visits = np.array([c.times_chosen for c in frontier], dtype=np.float64)
            # Half workers exploit high-progress frontier; half explore least-visited cells (anti-deception!)
            prog_w = (0.05 + norm_s**3) / (np.sqrt(visits) + 1.0)
            prog_w /= prog_w.sum()
            nov_w = 1.0 / (visits + 1.0)
            nov_w /= nov_w.sum()

            n_prog = workers // 2
            n_nov = workers - n_prog
            chosen_prog = rng.choice(len(frontier), size=n_prog, replace=len(frontier) < n_prog, p=prog_w)
            chosen_nov = rng.choice(len(frontier), size=n_nov, replace=len(frontier) < n_nov, p=nov_w)
            chosen_idxs = np.concatenate([chosen_prog, chosen_nov])
            tasks = []
            for idx in chosen_idxs:
                c = frontier[int(idx)]
                c.times_chosen += 1
                tasks.append(
                    (
                        c.state_z,
                        c.trace,
                        c.frames,
                        c.meta["lives"],
                        c.meta.get("teleports", 0),
                        mode,
                        level_order,
                        bursts_per_task,
                        burst_frames,
                        int(rng.integers(0, 2**31 - 1)),
                        stop_on_level,
                    )
                )

            results = pool.map(_run_bursts, tasks)
            new_cells = 0
            improved = 0
            for f_run, discoveries in results:
                total_frames += f_run
                for key, sc, frames, snap, trace, meta in discoveries:
                    lvl = meta["level_id"]
                    if lvl not in level_order:
                        level_order[lvl] = max(level_order.values()) + 1
                    existing = archive.get(key)
                    if existing is None:
                        cell = ArchiveCell(key=key, score=sc, frames=frames, state_z=snap, trace=trace, meta=meta)
                        archive[key] = cell
                        new_cells += 1
                        if sc > best_cell.score:
                            best_cell = cell
                        prev_lvl_best = best_by_level.get(lvl)
                        if prev_lvl_best is None or sc > prev_lvl_best.score:
                            best_by_level[lvl] = cell
                    elif sc > existing.score + 1e-3:
                        existing.score = sc
                        existing.frames = frames
                        existing.state_z = snap
                        existing.trace = trace
                        existing.meta = meta
                        improved += 1
                        if sc > best_cell.score:
                            best_cell = existing
                        prev_lvl_best = best_by_level.get(lvl)
                        if prev_lvl_best is None or sc > prev_lvl_best.score:
                            best_by_level[lvl] = existing

                    if stop_on_ending and meta["game_mode"] == GAME_MODE_ENDSEQUENCE:
                        solved = True
                    if stop_on_level is not None and lvl == stop_on_level:
                        solved = True
                    if stop_on_any_new_level and lvl != root_level_id and meta["game_mode"] == GAME_MODE_INGAME:
                        solved = True

            elapsed = time.perf_counter() - t0
            if gen % 5 == 0 or solved or new_cells > 0 and gen <= 5:
                lvls_str = ",".join(f"0x{l:02X}" for l in sorted(best_by_level))
                bm = best_cell.meta
                print(
                    f"[gen={gen:4d} t={elapsed:5.1f}s fps={total_frames/elapsed:7.0f}] "
                    f"cells={len(archive):5d} (+{new_cells:3d}/~{improved:2d}) "
                    f"lvls=[{lvls_str}] best=lvl0x{bm['level_id']:02X} "
                    f"pos=({bm['kid_x']},{bm['kid_y']}) hlm={bm['helmet']} "
                    f"bossHP={bm['boss_hp']} f={bm['frames']} sc={best_cell.score:.1f}",
                    flush=True,
                )

            if solved:
                print(f"[Go-Explore] TARGET REACHED in {elapsed:.1f}s ({total_frames:,} frames)!")
                break

    # Save best trace per level + overall best trace and savestates
    summary = {
        "start_state": start_state,
        "mode": mode,
        "elapsed_sec": time.perf_counter() - t0,
        "total_frames": total_frames,
        "effective_fps": total_frames / max(time.perf_counter() - t0, 1e-6),
        "num_cells": len(archive),
        "solved": solved,
        "levels_reached": [f"0x{l:02X}" for l in sorted(best_by_level)],
        "best_meta": best_cell.meta,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    (out_dir / "best_trace.json").write_text(
        json.dumps({"start_state": start_state, "meta": best_cell.meta, "trace": best_cell.trace})
    )
    for lvl, cell in sorted(best_by_level.items()):
        (out_dir / f"level_0x{lvl:02X}_trace.json").write_text(
            json.dumps({"start_state": start_state, "meta": cell.meta, "trace": cell.trace})
        )
        (out_dir / f"level_0x{lvl:02X}.state.zlib").write_bytes(cell.state_z)
    return summary


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--start-state", default="BlueLakeWoods1")
    p.add_argument("--mode", choices=("any_percent", "main_route"), default="any_percent")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--max-seconds", type=float, default=60.0)
    p.add_argument("--bursts-per-task", type=int, default=8)
    p.add_argument("--burst-frames", type=int, default=240)
    p.add_argument("--out-dir", default="archives/spike")
    p.add_argument("--stop-on-level", type=lambda x: int(x, 0), default=None)
    p.add_argument("--seed-trace", default=None)
    args = p.parse_args()
    run_go_explore(
        start_state=args.start_state,
        mode=args.mode,
        workers=args.workers,
        max_seconds=args.max_seconds,
        bursts_per_task=args.bursts_per_task,
        burst_frames=args.burst_frames,
        out_dir=Path(args.out_dir),
        stop_on_level=args.stop_on_level,
        seed_trace_path=Path(args.seed_trace) if args.seed_trace else None,
    )


if __name__ == "__main__":
    main()

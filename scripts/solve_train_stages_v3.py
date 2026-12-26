#!/usr/bin/env python3
"""Zero-human-demo Go-Explore v3 Algorithmic Search Teacher (STRICTLY train + train-derived proc WRAM!).

NEVER touches any `split="unseen"` stage.
Implements all Phase 1 Go-Explore v3 upgrades over `solve_train_stages.py`:
1. Hard `hp > 0` death guard & corpse-free archiving (eliminates intangible death-fall poisoning).
2. Dual-mode physics-accurate solver BFS (`compute_solver_bfs`) with:
   - `col == 6` guard on `soft_blk` (eliminates phantom air floors on 0x34, 0x19, 0x0F, 0x2D, 0x38)
   - 1-row virtual sky buffer above `y=0` (unlocks over-the-top routes on 0x0F, 0x2F, 0x19)
   - Capped `pit_void` cost (30 ground, 8 Skycutter, 4 Cyclone; eliminates 9590-BFS explosions on 0x1B/0x1C)
   - Helmet-conditioned block costs (Berzerker/Red Stealth/Juggernaut smash blk=2/5/10 at cost 6;
     non-breakers price blk=2/5/10 at 450 so open detours like 0x17 are routed cleanly)
   - Live `layout_crc` recomputation when blocks smash during search.
3. Capability-matched helmet portfolios + helmet/telepad-aware fine cell keys (16x16px near flag &
   globally on narrow/vertical maps `wb <= 80`, 24x24px elsewhere).
4. Upgraded 14-action macro library (controlled walks & non-sprint jumps, 1-tile crawl detection,
   telepad 90-frame dwell, Berzerker sustained dash-smash, Cyclone aerial flight, combat specials).
5. Normalized Pareto + 35% BFS-agnostic novelty selection, with immediate clean frame-1 replay
   verification (if replay fails, log and keep searching).

Saves verified, replay-checked `(obs, action, stage_idx, helmet_id, is_proc)` episodes into:
  archives/expert_v3_r1/dataset.npz
  archives/expert_v3_r1/summary.json
"""
from __future__ import annotations

import argparse
import heapq
import json
import math
import multiprocessing as mp
import time
import zlib
from collections import OrderedDict
from pathlib import Path
from typing import Any

import numpy as np

from src.generalist_v3_env import GeneralistV3KidEnv
from src.generalist_v3_obs import NUM_GEN_V3_ACTIONS, layout_crc
from src.kc_ram import (
    ADDR_LEVEL_HEIGHT_BLK,
    ADDR_LEVEL_LAYOUT,
    ADDR_LEVEL_WIDTH_BLK,
    KidState,
    read_state,
    u16,
)
from src.proc_wram_gen import ARCHETYPES

_BENCH_DIR = "archives/generalist_bench"
_PROC_POOL_DIR = "archives/proc_wram_pool"

# Capability-matched helmet portfolios for the 26 direct train stages.
# Helmets: 0=Kid, 1=Skycutter, 2=Cyclone, 3=Red Stealth, 4=EyeClops,
#          5=Juggernaut, 6=Iron Knight, 7=Berzerker, 8=Maniaxe, 9=Micromax
UNSOLVED_PORTFOLIOS: dict[str, tuple[int, ...]] = {
    # blk=2/5/10 barrier stages -> Berzerker (7), Red Stealth (3), Kid (0) / Skycutter (1)
    "0x17": (7, 3, 0),
    "0x20": (7, 3, 0),
    "0x2F": (3, 7, 0),
    "0x0F": (7, 3, 0),
    "0x09": (7, 3, 1),
    "0x14": (3, 7, 5),
    "0x34": (2, 7, 3),
    # Vertical / sky-void stages -> Skycutter (1), Cyclone (2), Micromax (9)
    "0x1B": (1, 2, 0),
    "0x1C": (1, 2, 9),
    "0x38": (1, 2, 9),
    "0x19": (1, 2, 9),
    "0x2D": (1, 2, 9),
    # Long 519-tile open maze -> Kid (0), Skycutter (1), Cyclone (2)
    "0x22": (0, 1, 2),
}

# Proven fast + diverse helmet pairs for the 13 previously-solved direct train stages (covers helmets 0..9)
SOLVED_PORTFOLIOS: dict[str, tuple[int, int]] = {
    "0x00": (0, 1),  # Kid + Skycutter
    "0x05": (2, 0),  # Cyclone + Kid
    "0x06": (2, 1),  # Cyclone + Skycutter
    "0x07": (2, 4),  # Cyclone + EyeClops
    "0x08": (7, 0),  # Berzerker + Kid
    "0x0A": (6, 0),  # Iron Knight + Kid
    "0x0B": (7, 0),  # Berzerker + Kid
    "0x1A": (1, 8),  # Skycutter + Maniaxe
    "0x21": (0, 9),  # Kid + Micromax
    "0x24": (1, 0),  # Skycutter + Kid
    "0x25": (8, 3),  # Maniaxe + Red Stealth
    "0x29": (0, 2),  # Kid + Cyclone
    "0x36": (2, 0),  # Cyclone + Kid
}

SOLVER_INF = 10**8
SOLVER_WALL_COST = 1800


def _helmet_bfs_mode(helmet: int) -> str:
    if helmet == 2:
        return "fly"
    if helmet == 1:
        return "hover"
    if helmet in (3, 5, 7):
        return "break"
    return "ground"


def compute_solver_bfs(
    ram: np.ndarray,
    st: KidState,
    helmet_mode: str,
) -> tuple[np.ndarray, int, int] | None:
    """Physics-accurate, helmet-conditioned reverse Dijkstra BFS for Go-Explore guidance.

    Fixes all 3 v2 BFS failure modes without mutating `src/platformer_bfs.py` or `bfs_cache.npz`:
    1. Requires `(col == 6)` on `soft_blk` so `col == 0, blk == 1` air tiles never form phantom floors.
    2. Adds a 1-row virtual sky buffer above `y = 0` so over-the-top jumps (0x0F, 0x2F, 0x19) are routable.
    3. Caps `pit_void` cost (30 ground, 8 hover, 4 fly) and conditions `blk in {2,5,10}` barrier costs
       on helmet breaking capability (6 for breakers vs 450 for non-breakers).
    """
    wb = u16(ram, ADDR_LEVEL_WIDTH_BLK)
    hb = u16(ram, ADDR_LEVEL_HEIGHT_BLK)
    if not (1 <= wb <= 512 and 1 <= hb <= 250):
        return None
    if not (0 < st.flag_x < st.level_w_px and 0 < st.flag_y < st.level_h_px):
        return None

    ys = np.arange(hb)[:, None]
    xs = np.arange(wb)[None, :]
    offs = (ADDR_LEVEL_LAYOUT + 2 * (ys * wb + xs)) & 0xFFFF
    cells = ram[offs].astype(np.uint16) | (ram[(offs + 1) & 0xFFFF].astype(np.uint16) << 8)
    col = (cells >> 12) & 0x7
    blk = (cells >> 8) & 0xF

    wall = (col == 6) & (blk == 0)
    hard_blk = (col == 6) & ((blk == 2) | (blk == 5) | (blk == 10))
    soft_blk = (col == 6) & (blk >= 1) & (blk <= 11) & (blk != 6) & (~hard_blk)
    real_hazard = (col == 7) | (blk == 6)
    stand = wall | hard_blk | soft_blk | (col == 2) | (col == 4) | (col == 5)

    h_above = np.full((hb, wb), 99, dtype=np.int16)
    for y in range(hb - 2, -1, -1):
        on_s = stand[y + 1] & (~wall[y])
        h_above[y] = np.where(on_s, 0, np.minimum(99, h_above[y + 1] + 1))
    h_above[(col == 4) | (col == 5)] = 0

    void_mask = (h_above >= 99) & (~wall)
    safe_arc = h_above <= 5
    dilations = 6 if helmet_mode in ("hover", "fly") else 4
    for _ in range(dilations):
        sp = np.pad(safe_arc, ((0, 0), (1, 1)), constant_values=False)
        safe_arc = safe_arc | sp[:, :-2] | sp[:, 2:]
    pit_void = void_mask & (~safe_arc)

    if helmet_mode == "fly":
        # Cyclone glides far horizontally across voids (pit_cost=6), but still needs ledges to climb high!
        pit_cost = 6
        air_up_cost = 18
        air_horiz_cost = 2
        hard_blk_cost = 450
        soft_blk_cost = 8
        haz_cost = 120
    elif helmet_mode == "hover":
        pit_cost = 8
        air_up_cost = 16
        air_horiz_cost = 2
        hard_blk_cost = 450
        soft_blk_cost = 8
        haz_cost = 120
    elif helmet_mode == "break":
        pit_cost = 30
        air_up_cost = 22
        air_horiz_cost = 3
        hard_blk_cost = 6
        soft_blk_cost = 6
        haz_cost = 120
    else:
        pit_cost = 30
        air_up_cost = 25
        air_horiz_cost = 3
        hard_blk_cost = 450
        soft_blk_cost = 8
        haz_cost = 120

    # Precompute per-cell horizontal/fall/up costs on padded (hb + 1, wb) grid where row 0 is virtual sky (y=-1)
    hbp = hb + 1
    c_horiz = np.full((hbp, wb), air_horiz_cost, dtype=np.int32)
    c_fall = np.ones((hbp, wb), dtype=np.int32)
    c_up = np.full((hbp, wb), air_up_cost, dtype=np.int32)

    # Virtual sky row 0: jumpable from row 1 if row 1 is not a wall
    c_horiz[0, :] = 2
    c_fall[0, :] = 2
    c_up[0, :] = 4

    # Real rows 1..hb
    ch = c_horiz[1:]
    cf = c_fall[1:]
    cu = c_up[1:]

    ch[safe_arc] = 1
    cu[safe_arc] = 2

    ch[pit_void] = pit_cost
    cf[pit_void] = pit_cost
    cu[pit_void] = max(pit_cost, air_up_cost if helmet_mode != "fly" else 4)

    ch[soft_blk] = soft_blk_cost
    cf[soft_blk] = soft_blk_cost
    cu[soft_blk] = soft_blk_cost + 1

    ch[hard_blk] = hard_blk_cost
    cf[hard_blk] = hard_blk_cost
    cu[hard_blk] = hard_blk_cost + 1

    ch[real_hazard] = haz_cost
    cf[real_hazard] = haz_cost
    cu[real_hazard] = haz_cost

    ch[wall] = SOLVER_WALL_COST
    cf[wall] = SOLVER_WALL_COST
    cu[wall] = SOLVER_WALL_COST

    fx = min(wb - 1, max(0, st.flag_x // 16))
    fy = min(hb - 1, max(0, st.flag_y // 16)) + 1  # +1 for virtual sky row

    dist_pad = np.full((hbp, wb), SOLVER_INF, dtype=np.int32)
    dist_pad[fy, fx] = 0
    pq: list[tuple[int, int, int]] = [(0, fy, fx)]

    # Fast local references for tight Python Dijkstra loop
    ch_l = c_horiz.tolist()
    cf_l = c_fall.tolist()
    cu_l = c_up.tolist()
    dist_l = dist_pad.tolist()
    heappop = heapq.heappop
    heappush = heapq.heappush
    wb_m1 = wb - 1
    hbp_m1 = hbp - 1

    while pq:
        d, y, x = heappop(pq)
        row_d = dist_l[y]
        if d > row_d[x]:
            continue

        row_ch = ch_l[y]
        if x > 0:
            px = x - 1
            nd = d + row_ch[px]
            if nd < row_d[px]:
                row_d[px] = nd
                heappush(pq, (nd, y, px))
        if x < wb_m1:
            px = x + 1
            nd = d + row_ch[px]
            if nd < row_d[px]:
                row_d[px] = nd
                heappush(pq, (nd, y, px))

        # Fall down: (y-1, x) -> (y, x)
        if y > 0:
            py = y - 1
            nd = d + cf_l[py][x]
            if nd < dist_l[py][x]:
                dist_l[py][x] = nd
                heappush(pq, (nd, py, x))

        # Jump up: (y+1, x) -> (y, x)
        if y < hbp_m1:
            py = y + 1
            nd = d + cu_l[py][x]
            if nd < dist_l[py][x]:
                dist_l[py][x] = nd
                heappush(pq, (nd, py, x))

    dist = np.asarray(dist_l[1:], dtype=np.int32)
    return dist, wb, hb


def _solver_flow_dir(
    bfs_field: tuple[np.ndarray, int, int] | None,
    kid_x: int,
    kid_y: int,
    flag_x: int,
    flag_y: int,
) -> tuple[float, float]:
    fallback_dx = float(flag_x - kid_x)
    fallback_dy = float(flag_y - kid_y)
    if bfs_field is None:
        m = math.hypot(fallback_dx, fallback_dy) + 1e-6
        return fallback_dx / m, fallback_dy / m
    dist, wb, hb = bfs_field
    kx = min(wb - 1, max(0, kid_x // 16))
    ky = min(hb - 1, max(0, kid_y // 16))
    cur_d = int(dist[ky, kx])
    best_d = cur_d
    best_dx = 0.0
    best_dy = 0.0
    y0, y1 = max(0, ky - 6), min(hb - 1, ky + 6)
    x0, x1 = max(0, kx - 6), min(wb - 1, kx + 6)
    for ny in range(y0, y1 + 1):
        for nx in range(x0, x1 + 1):
            nd = int(dist[ny, nx])
            if nd < best_d:
                best_d = nd
                best_dx = float(nx - kx)
                best_dy = float(ny - ky)
    if best_d < cur_d:
        m = math.hypot(best_dx, best_dy) + 1e-6
        return best_dx / m, best_dy / m
    m = math.hypot(fallback_dx, fallback_dy) + 1e-6
    return fallback_dx / m, fallback_dy / m


def _read_cell(ram: np.ndarray, wb: int, hb: int, x: int, y: int) -> tuple[int, int]:
    if not (0 <= x < wb and 0 <= y < hb):
        return 6, 0
    off = (ADDR_LEVEL_LAYOUT + 2 * (y * wb + x)) & 0xFFFF
    val = int(ram[off]) | (int(ram[(off + 1) & 0xFFFF]) << 8)
    return (val >> 12) & 0x7, (val >> 8) & 0xF


def _sense_local_geometry(ram: np.ndarray, st: KidState, wb: int, hb: int) -> dict[str, bool]:
    """O(1) local tile sensor for telepads, 1-tile crawl tunnels, and breakable walls."""
    kx = min(wb - 1, max(0, st.kid_x // 16))
    ky = min(hb - 1, max(0, st.kid_y // 16))
    _, blk_u = _read_cell(ram, wb, hb, kx, ky + 1)
    _, blk_c = _read_cell(ram, wb, hb, kx, ky)
    on_telepad = (blk_u == 12) or (blk_c == 12) or (0 < st.telepad_timer < 90)

    def _is_crawl(dx: int) -> bool:
        c0, b0 = _read_cell(ram, wb, hb, kx + dx, ky)
        c1, _ = _read_cell(ram, wb, hb, kx + dx, ky - 1)
        return (c0 == 0 and b0 == 0) and (c1 == 6)

    def _is_breakable(dx: int) -> bool:
        for d in (dx, 2 * dx):
            c0, b0 = _read_cell(ram, wb, hb, kx + d, ky)
            if c0 == 6 and b0 in (1, 2, 3, 4, 5, 10):
                return True
        return False

    c_below, _ = _read_cell(ram, wb, hb, kx, ky + 1)
    c_below2, _ = _read_cell(ram, wb, hb, kx, ky + 2)
    over_air = (c_below == 0) and (c_below2 == 0)

    return {
        "on_telepad": on_telepad,
        "crawl_r": _is_crawl(1),
        "crawl_l": _is_crawl(-1),
        "break_r": _is_breakable(1),
        "break_l": _is_breakable(-1),
        "over_air": over_air,
    }


def _propose_macro_v3(
    rng: np.random.Generator,
    fdx: float,
    fdy: float,
    helmet: int,
    near_enemy: bool,
    geom: dict[str, bool],
    wb: int,
    force_explore: bool,
    near_flag: bool,
) -> tuple[int, int]:
    """Propose a physically coherent 14-action macro + hold duration (in 4-frame steps).

    14-action Generalist v3 space (`GEN_V3_ACTION_INDICES`):
      0: RIGHT       1: LEFT
      2: RIGHT+A     3: LEFT+A
      4: RIGHT+B     5: LEFT+B
      6: RIGHT+A+B   7: LEFT+A+B
      8: B           9: DOWN
     10: DOWN+RIGHT 11: DOWN+LEFT
     12: RIGHT+C    13: LEFT+C
    """
    go_right = fdx >= 0.0
    narrow_map = wb <= 80

    # 1. Telepad 90-frame dwell macro (24-28 steps = 96-112 frames completes countdown!)
    if geom["on_telepad"] and rng.random() < (0.65 if force_explore else 0.45):
        return 9, int(rng.integers(24, 29))

    # 2. 1-tile crawl tunnel macro when a low ceiling is right ahead!
    if go_right and geom["crawl_r"] and rng.random() < 0.72:
        return 10, int(rng.integers(6, 15))
    if (not go_right) and geom["crawl_l"] and rng.random() < 0.72:
        return 11, int(rng.integers(6, 15))
    if force_explore and (geom["crawl_r"] or geom["crawl_l"]) and rng.random() < 0.45:
        return (10 if geom["crawl_r"] else 11), int(rng.integers(6, 15))

    # 3. Berzerker (h=7) sustained dash-smash macro for blk=2/5/10 walls!
    if helmet == 7:
        if (go_right and geom["break_r"]) or ((not go_right) and geom["break_l"]):
            if rng.random() < 0.70:
                return (2 if go_right else 3), int(rng.integers(14, 24))
            return (12 if go_right else 13), int(rng.integers(6, 13))
        if not near_flag and rng.random() < 0.25:
            return (2 if go_right else 3), int(rng.integers(12, 22))

    # 4. Cyclone (h=2) aerial tornado flight macro (env auto-pulses B on frame 0 when held!)
    if helmet == 2 and (fdy < -0.15 or geom["over_air"] or force_explore):
        p = rng.random()
        if fdy < -0.55 and abs(fdx) < 0.45 and p < 0.45:
            return 8, int(rng.integers(8, 18))
        if p < 0.45:
            return (6 if go_right else 7), int(rng.integers(8, 20))
        if p < 0.80:
            return (4 if go_right else 5), int(rng.integers(7, 16))
        if p < 0.90:
            return (7 if go_right else 6), int(rng.integers(6, 14))
        return 8, int(rng.integers(6, 14))

    # 5. Skycutter (h=1) high-speed hoverboard jumps
    if helmet == 1 and (fdy < -0.20 or geom["over_air"]):
        p = rng.random()
        if p < 0.55:
            return (6 if go_right else 7), int(rng.integers(6, 14))
        if p < 0.85:
            return (4 if go_right else 5), int(rng.integers(5, 11))
        return (12 if go_right else 13), int(rng.integers(3, 6))

    # 6. Broad exploration burst
    if force_explore or rng.random() < 0.24:
        probs = np.array(
            [0.08, 0.08, 0.11, 0.11, 0.12, 0.12, 0.11, 0.11, 0.05, 0.02, 0.025, 0.025, 0.02, 0.02],
            dtype=np.float64,
        )
        probs /= probs.sum()
        a = int(rng.choice(NUM_GEN_V3_ACTIONS, p=probs))
        hold = int(rng.integers(2, 9))
        return a, hold

    # 7. Combat / block-breaking specials for Red Stealth (3), EyeClops (4), Juggernaut (5), Maniaxe (8)
    if helmet in (3, 5) and (geom["break_r"] or geom["break_l"]):
        if rng.random() < 0.55:
            return (12 if go_right else 13), int(rng.integers(3, 8))
    if near_enemy and helmet in (3, 4, 5, 7, 8) and rng.random() < 0.35:
        return (12 if go_right else 13), int(rng.integers(2, 6))

    # 8. Precision flag-capture or narrow vertical shaft mode
    if near_flag:
        if fdy < -0.25:
            a = (4 if go_right else 5) if rng.random() < 0.65 else 8
        elif fdy > 0.45 and abs(fdx) < 0.45:
            a = 9 if rng.random() < 0.45 else (0 if go_right else 1)
        else:
            r = rng.random()
            if r < 0.45:
                a = 0 if go_right else 1
            elif r < 0.80:
                a = 4 if go_right else 5
            else:
                a = 6 if go_right else 7
        return a, int(rng.integers(1, 3))

    # 9. Flow-guided vertical climbing
    if fdy < -0.30:
        r = rng.random()
        if narrow_map:
            # Prefer controlled non-sprint jumps & vertical jumps in tight shafts!
            if r < 0.42:
                return (4 if go_right else 5), int(rng.integers(3, 8))
            if r < 0.65:
                return (6 if go_right else 7), int(rng.integers(3, 8))
            if r < 0.80:
                return 8, int(rng.integers(2, 6))
            if r < 0.92:
                # Reverse-jump clearance off opposite wall/ledge!
                return (5 if go_right else 4), int(rng.integers(3, 7))
            return (0 if go_right else 1), int(rng.integers(2, 5))
        else:
            if r < 0.45:
                return (6 if go_right else 7), int(rng.integers(3, 8))
            if r < 0.72:
                return (4 if go_right else 5), int(rng.integers(3, 7))
            if r < 0.86:
                return 8, int(rng.integers(2, 6))
            return (7 if go_right else 6), int(rng.integers(3, 7))

    # 10. Flow-guided descent / drop / crawl
    if fdy > 0.55 and abs(fdx) < 0.45:
        r = rng.random()
        if r < 0.30:
            return (10 if go_right else 11), int(rng.integers(3, 8))
        if r < 0.55:
            return 9, int(rng.integers(2, 6))
        if r < 0.80:
            return (0 if go_right else 1), int(rng.integers(2, 6))
        return (2 if go_right else 3), int(rng.integers(2, 6))

    # 11. Horizontal traversal (blend controlled walk/jump + sprint/sprint-jump)
    r = rng.random()
    if narrow_map:
        if r < 0.32:
            return (4 if go_right else 5), int(rng.integers(2, 7))
        if r < 0.56:
            return (0 if go_right else 1), int(rng.integers(2, 6))
        if r < 0.76:
            return (6 if go_right else 7), int(rng.integers(2, 7))
        if r < 0.92:
            return (2 if go_right else 3), int(rng.integers(2, 6))
        return 8, int(rng.integers(2, 5))
    else:
        if r < 0.36:
            return (6 if go_right else 7), int(rng.integers(2, 8))
        if r < 0.62:
            return (2 if go_right else 3), int(rng.integers(2, 8))
        if r < 0.78:
            return (4 if go_right else 5), int(rng.integers(2, 6))
        if r < 0.90:
            return (0 if go_right else 1), int(rng.integers(2, 6))
        if r < 0.95:
            return 8, int(rng.integers(2, 5))
        return (12 if go_right else 13), int(rng.integers(2, 6))


def _verify_replay(
    env: GeneralistV3KidEnv,
    is_proc: bool,
    target_idx: int,
    helmet_id: int,
    win_actions: list[int],
) -> tuple[bool, np.ndarray | None, np.ndarray | None]:
    """Replay winning actions from clean frame-1 spawn to verify determinism and record exact v3 obs."""
    if is_proc:
        obs, _ = env.reset(proc_id=target_idx, helmet_id=helmet_id, jitter_frames=0)
    else:
        obs, _ = env.reset(stage_idx=target_idx, helmet_id=helmet_id, jitter_frames=0)

    o_list: list[np.ndarray] = []
    a_list: list[int] = []
    replay_ok = False
    for a in win_actions:
        o_list.append(obs.copy())
        a_list.append(int(a))
        obs, _, tm, tr, inf = env.step(int(a))
        if inf["won"]:
            replay_ok = True
            break
        if tm or tr:
            break
    if replay_ok and o_list:
        return True, np.asarray(o_list, dtype=np.float16), np.asarray(a_list, dtype=np.int16)
    return False, None, None


def _init_worker(bench_dir: str, proc_pool_dir: str | None) -> None:
    global _BENCH_DIR, _PROC_POOL_DIR
    _BENCH_DIR = bench_dir
    _PROC_POOL_DIR = proc_pool_dir or ""


def solve_one_v3(job: tuple[bool, int, int, int, int, float, int]) -> dict[str, Any]:
    """Go-Explore v3 cell-archive rewind search on ONE (is_proc, target_idx, helmet_id) task."""
    is_proc, target_idx, helmet_id, budget_steps, max_ep_steps, time_limit_s, seed_offset = job
    t0 = time.perf_counter()
    rng = np.random.default_rng(17000 + (100000 if is_proc else 0) + target_idx * 131 + helmet_id * 17 + seed_offset * 997)

    env = GeneralistV3KidEnv(
        bench_dir=_BENCH_DIR,
        split="train",
        proc_pool_dir=(_PROC_POOL_DIR if is_proc and _PROC_POOL_DIR else None),
        proc_prob=0.0,
        frame_skip=4,
        max_steps=max_ep_steps,
        stall_steps=max_ep_steps,
        sticky_prob=0.0,
        random_helmet_prob=0.0,
        start_jitter_max=0,
        frontier_prob=0.0,
        seed=9000 + target_idx * 41 + helmet_id + seed_offset,
    )

    if is_proc:
        env.reset(proc_id=target_idx, helmet_id=helmet_id, jitter_frames=0)
    else:
        env.reset(stage_idx=target_idx, helmet_id=helmet_id, jitter_frames=0)

    ram0 = env.env.get_ram()
    st0 = env.prev_st
    assert st0 is not None
    wb = u16(ram0, ADDR_LEVEL_WIDTH_BLK)
    hb = u16(ram0, ADDR_LEVEL_HEIGHT_BLK)
    is_vertical = hb > wb or (st0.flag_y < st0.kid_y - 240)

    # Small LRU cache for live solver BFS keyed by (layout_crc, helmet_mode)
    solver_bfs_cache: OrderedDict[tuple[int, str], tuple[np.ndarray, int, int] | None] = OrderedDict()

    def get_solver_field(ram: np.ndarray, st: KidState) -> tuple[np.ndarray, int, int] | None:
        crc = layout_crc(ram)
        mode = _helmet_bfs_mode(st.helmet)
        k = (crc, mode)
        if k in solver_bfs_cache:
            solver_bfs_cache.move_to_end(k)
            return solver_bfs_cache[k]
        bf = compute_solver_bfs(ram, st, mode)
        solver_bfs_cache[k] = bf
        if len(solver_bfs_cache) > 24:
            solver_bfs_cache.popitem(last=False)
        return bf

    def get_solver_dist(ram: np.ndarray, st: KidState) -> float:
        bf = get_solver_field(ram, st)
        if bf is None:
            return float(abs(st.kid_x - st.flag_x) + abs(st.kid_y - st.flag_y)) / 16.0
        dist, dw, dh = bf
        kx = min(dw - 1, max(0, st.kid_x // 16))
        ky = min(dh - 1, max(0, st.kid_y // 16))
        return float(dist[ky, kx])

    start_sbfs = max(get_solver_dist(ram0, st0), 1.0)
    root_state = zlib.compress(env.env.em.get_state(), level=1)

    def cell_key(st: KidState, bfs_val: float) -> tuple[int, int, int, int, int]:
        cell_px = 16 if (bfs_val <= 48.0 or wb <= 80) else 24
        res = 1 if cell_px == 16 else 0
        tp_flag = 1 if (0 < st.telepad_timer < 90) else 0
        return (res, st.kid_x // cell_px, st.kid_y // cell_px, st.helmet, tp_flag)

    archive: dict[tuple[int, int, int, int, int], dict[str, Any]] = {
        cell_key(st0, start_sbfs): {
            "bfs": start_sbfs,
            "steps": 0,
            "visits": 0,
            "state_z": root_state,
            "actions": [],
            "prev_action": None,
            "prev_b": False,
            "prev_c": False,
            "hp": st0.hp,
            "helmet": st0.helmet,
            "x": st0.kid_x,
            "y": st0.kid_y,
        }
    }

    best_bfs = start_sbfs
    obs_seq: np.ndarray | None = None
    act_seq: np.ndarray | None = None
    replay_ok = False
    replay_fails = 0
    total_sim_steps = 0

    while total_sim_steps < budget_steps and (time.perf_counter() - t0) < time_limit_s and not replay_ok:
        cells = list(archive.values())
        if len(cells) == 1:
            node = cells[0]
        else:
            r_sel = rng.random()
            if best_bfs <= 20.0 and r_sel < 0.35:
                # Surgical Flag-Capture Focus: keep hammering the closest cells until we touch the flag!
                near_cells = [c for c in cells if c["bfs"] <= best_bfs + 8.0]
                if near_cells:
                    sc = np.array([-3.0 * c["bfs"] - 1.5 * math.sqrt(c["visits"]) for c in near_cells], dtype=np.float64)
                    top_k = np.argsort(-sc)[: min(6, len(near_cells))]
                    s = sc[top_k] - sc[top_k].max()
                    p = np.exp(s / 4.0)
                    p /= p.sum()
                    node = near_cells[int(rng.choice(top_k, p=p))]
                else:
                    node = min(cells, key=lambda c: c["bfs"])
            elif r_sel < 0.82:
                # Calibrated normalized Pareto frontier (never abandons 95-99% cells after 2 visits!)
                scores = np.array(
                    [
                        -150.0 * (c["bfs"] / start_sbfs)
                        - 5.5 * math.sqrt(c["visits"])
                        + 2.0 * min(c["hp"], 3)
                        - 0.008 * c["steps"]
                        for c in cells
                    ],
                    dtype=np.float64,
                )
                top_k = np.argsort(-scores)[: min(8, len(cells))]
                sc = scores[top_k] - scores[top_k].max()
                p = np.exp(sc / 8.0)
                p /= p.sum()
                node = cells[int(rng.choice(top_k, p=p))]
            elif r_sel < 0.92:
                # Pure BFS-agnostic novelty: least-visited cells anywhere in archive
                vis = np.array([1.0 / ((1.0 + c["visits"]) ** 1.5) for c in cells], dtype=np.float64)
                vis /= vis.sum()
                node = cells[int(rng.choice(len(cells), p=vis))]
            else:
                # Extreme-coordinate / helmet-diversity novelty to escape BFS local traps
                if is_vertical:
                    ys_arr = np.array([c["y"] for c in cells], dtype=np.float64)
                    y_span = max(float(ys_arr.max() - ys_arr.min()), 16.0)
                    ext = (ys_arr.max() - ys_arr) / y_span
                else:
                    xs_arr = np.array([c["x"] for c in cells], dtype=np.float64)
                    x_span = max(float(xs_arr.max() - xs_arr.min()), 16.0)
                    ext = ((xs_arr - xs_arr.min()) / x_span) if (st0.flag_x >= st0.kid_x) else ((xs_arr.max() - xs_arr) / x_span)
                w = np.array(
                    [(0.2 + ext[i]) / (1.0 + c["visits"]) * (1.3 if c["helmet"] != helmet_id else 1.0) for i, c in enumerate(cells)],
                    dtype=np.float64,
                )
                w /= w.sum()
                node = cells[int(rng.choice(len(cells), p=w))]

        node["visits"] += 1
        if node["steps"] >= max_ep_steps - 12:
            continue

        # Restore exact savestate & input-edge state cleanly (zero obs/BFS overhead during search!)
        env.env.em.set_state(zlib.decompress(node["state_z"]))
        env.step_count = node["steps"]
        env.prev_action = node["prev_action"]
        env.prev_b_held = node["prev_b"]
        env.prev_c_held = node["prev_c"]
        ram = env.env.get_ram()
        st = read_state(ram)
        env.prev_st = st

        cur_actions = list(node["actions"])
        cur_sbfs = node["bfs"]
        if cur_sbfs <= 14.0:
            burst_len = int(rng.integers(8, 18))
        elif cur_sbfs <= 32.0:
            burst_len = int(rng.integers(14, 28))
        else:
            burst_len = int(rng.integers(24, 58))
        force_explore = node["visits"] >= 6

        cur_a = 0
        hold_left = 0

        for _ in range(burst_len):
            if env.step_count >= max_ep_steps:
                break
            if hold_left <= 0:
                ram_now = env.env.get_ram()
                st_now = env.prev_st
                assert st_now is not None
                sbf = get_solver_field(ram_now, st_now)
                cur_sbfs = get_solver_dist(ram_now, st_now)
                geom = _sense_local_geometry(ram_now, st_now, wb, hb)
                near_flag = cur_sbfs <= 14.0
                if near_flag:
                    ddx = float(st_now.flag_x - st_now.kid_x)
                    ddy = float(st_now.flag_y - st_now.kid_y)
                    mag = max(1.0, math.hypot(ddx, ddy))
                    fdx, fdy = ddx / mag, ddy / mag
                else:
                    fdx, fdy = _solver_flow_dir(sbf, st_now.kid_x, st_now.kid_y, st_now.flag_x, st_now.flag_y)
                cur_a, hold_left = _propose_macro_v3(
                    rng,
                    fdx,
                    fdy,
                    st_now.helmet,
                    False,
                    geom,
                    wb,
                    force_explore,
                    near_flag,
                )
                if cur_sbfs <= 28.0 and cur_a != 9:
                    hold_left = min(hold_left, 4)
            hold_left -= 1

            st_n, won, died, warp_trap = env.step_fast(cur_a)
            cur_actions.append(cur_a)
            total_sim_steps += 1

            if won:
                # Immediately verify clean frame-1 replay; if it fails, log and keep searching!
                ok, o_seq, a_seq = _verify_replay(env, is_proc, target_idx, helmet_id, cur_actions)
                if ok:
                    replay_ok = True
                    obs_seq = o_seq
                    act_seq = a_seq
                    best_bfs = 0.0
                    break
                else:
                    replay_fails += 1
                    break

            if died or warp_trap:
                break

            # Hard hp > 0 corpse guard BEFORE updating best_bfs or archive!
            if st_n.hp <= 0 or (not st_n.kid_alive) or (not st_n.in_game):
                break
            if st_n.level_id != env.stage.level_id:
                break

            ram_n = env.env.get_ram()
            cur_sbfs = get_solver_dist(ram_n, st_n)
            if cur_sbfs < best_bfs:
                best_bfs = cur_sbfs

            # Archive healthy grounded/climbing/telepad states (+ mid-air states for flyers h=1,2)
            ck = cell_key(st_n, cur_sbfs)
            existing = archive.get(ck)
            better = (
                existing is None
                or cur_sbfs < existing["bfs"] - 1.0
                or (
                    abs(cur_sbfs - existing["bfs"]) <= 1.0
                    and (st_n.hp > existing["hp"] or len(cur_actions) < existing["steps"] - 8)
                )
            )
            valid_pose = (
                st_n.movement in (0, 1, 2, 4, 5, 6)
                or (st_n.helmet in (1, 2) and st_n.movement == 3)
                or existing is None
            )
            if better and valid_pose:
                archive[ck] = {
                    "bfs": cur_sbfs,
                    "steps": len(cur_actions),
                    "visits": 0 if existing is None else min(existing["visits"], 1),
                    "state_z": zlib.compress(env.env.em.get_state(), level=1),
                    "actions": list(cur_actions),
                    "prev_action": env.prev_action,
                    "prev_b": env.prev_b_held,
                    "prev_c": env.prev_c_held,
                    "hp": st_n.hp,
                    "helmet": st_n.helmet,
                    "x": st_n.kid_x,
                    "y": st_n.kid_y,
                }

    stage_meta = env.stage
    env.close()
    prog = float(np.clip(1.0 - best_bfs / start_sbfs, 0.0, 1.0))
    return {
        "is_proc": bool(is_proc),
        "stage_idx": int(target_idx),
        "proc_id": int(target_idx if is_proc else -1),
        "level_id": int(stage_meta.level_id),
        "hex_id": stage_meta.hex_id,
        "donor_hex_id": stage_meta.donor_hex_id,
        "archetype": stage_meta.archetype,
        "stage_name": stage_meta.name,
        "tier": stage_meta.tier,
        "helmet_id": int(helmet_id),
        "solved": bool(replay_ok),
        "replay_fails": int(replay_fails),
        "best_bfs_prog": round(prog, 4),
        "start_solver_bfs": round(start_sbfs, 1),
        "win_len": int(len(act_seq)) if act_seq is not None else 0,
        "sim_steps": int(total_sim_steps),
        "archive_cells": int(len(archive)),
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "obs_seq": obs_seq,
        "act_seq": act_seq,
    }


def select_diverse_proc_jobs(
    proc_pool_dir: str | Path,
    proc_count: int = 80,
    proc_budget: int = 10000,
    proc_time_limit: float = 18.0,
    proc_max_ep_steps: int = 900,
    seed_offset: int = 0,
) -> list[tuple[bool, int, int, int, int, float, int]]:
    """Select `proc_count` diverse procedural WRAM levels balanced across all 5 archetypes."""
    pman = json.loads((Path(proc_pool_dir) / "manifest.json").read_text())
    assert pman.get("source_split") == "train", "ZERO LEAKAGE: procedural pool must derive from train split only"
    levels = pman["levels"]

    per_arch = proc_count // len(ARCHETYPES)
    rem = proc_count % len(ARCHETYPES)
    tier_rank = {"easy": 0, "medium": 1, "hard": 2}

    # Archetype-matched helmet choices (50% bare Kid + 50% diverse helmets 1..9)
    arch_helmets: dict[str, tuple[int, ...]] = {
        "gap_pit_gauntlet": (0, 1, 2, 0, 9, 0, 2, 1),
        "crawl_tunnel": (0, 9, 0, 3, 0, 7, 0, 4),
        "staircase_tower": (0, 2, 0, 1, 0, 9, 0, 6),
        "breakable_hazard": (7, 0, 3, 0, 5, 0, 7, 8),
        "room_column_remix": (0, 7, 0, 2, 0, 3, 0, 1),
    }

    jobs: list[tuple[bool, int, int, int, int, float, int]] = []
    for a_i, arch in enumerate(ARCHETYPES):
        target_n = per_arch + (1 if a_i < rem else 0)
        cand = [lv for lv in levels if lv["archetype"] == arch]
        # Sort by tier + start_bfs, then pick round-robin across distinct donors for maximum variety
        cand.sort(key=lambda lv: (tier_rank.get(lv["donor_tier"], 3), int(lv["start_bfs"]), int(lv["proc_id"])))
        by_donor: dict[str, list[dict[str, Any]]] = {}
        for lv in cand:
            by_donor.setdefault(str(lv["donor_hex_id"]), []).append(lv)
        donor_keys = sorted(
            by_donor.keys(),
            key=lambda dk: (tier_rank.get(by_donor[dk][0]["donor_tier"], 3), int(by_donor[dk][0]["start_bfs"])),
        )

        picked: list[dict[str, Any]] = []
        round_i = 0
        while len(picked) < target_n:
            added_any = False
            for dk in donor_keys:
                if len(picked) >= target_n:
                    break
                lst = by_donor[dk]
                if round_i < len(lst):
                    picked.append(lst[round_i])
                    added_any = True
            if not added_any:
                break
            round_i += 1

        h_cycle = arch_helmets[arch]
        for j, lv in enumerate(picked):
            hid = h_cycle[j % len(h_cycle)]
            jobs.append((True, int(lv["proc_id"]), hid, proc_budget, proc_max_ep_steps, proc_time_limit, seed_offset))
    return jobs


def save_dataset(
    out_dir: Path,
    episodes: list[tuple[dict[str, Any], np.ndarray, np.ndarray]],
    all_rows: list[dict[str, Any]],
    elapsed_s: float,
    jobs_total: int,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    arrays: dict[str, np.ndarray] = {}
    n_eps = len(episodes)
    ep_stage_idx = np.zeros(n_eps, dtype=np.int32)
    ep_level_id = np.zeros(n_eps, dtype=np.int32)
    ep_helmet_id = np.zeros(n_eps, dtype=np.int32)
    ep_is_proc = np.zeros(n_eps, dtype=np.int8)
    ep_proc_id = np.full(n_eps, -1, dtype=np.int32)
    ep_lengths = np.zeros(n_eps, dtype=np.int32)

    real_solved_hex: set[str] = set()
    proc_solved_ids: set[int] = set()
    proc_by_arch: dict[str, int] = {a: 0 for a in ARCHETYPES}
    helmets_used: dict[int, int] = {}

    for i, (meta, obs_seq, act_seq) in enumerate(episodes):
        is_p = 1 if meta["is_proc"] else 0
        s_idx = int(meta["stage_idx"])
        lid = int(meta["level_id"])
        hid = int(meta["helmet_id"])
        pid = int(meta["proc_id"])

        arrays[f"obs_{i}"] = obs_seq
        arrays[f"act_{i}"] = act_seq
        arrays[f"meta_{i}"] = np.array([s_idx, lid, hid, is_p, pid], dtype=np.int32)

        ep_stage_idx[i] = s_idx
        ep_level_id[i] = lid
        ep_helmet_id[i] = hid
        ep_is_proc[i] = is_p
        ep_proc_id[i] = pid
        ep_lengths[i] = len(act_seq)

        helmets_used[hid] = helmets_used.get(hid, 0) + 1
        if is_p:
            proc_solved_ids.add(pid)
            arch = str(meta.get("archetype", ""))
            if arch in proc_by_arch:
                proc_by_arch[arch] += 1
        else:
            real_solved_hex.add(str(meta["hex_id"]))

    arrays["num_episodes"] = np.array(n_eps, dtype=np.int32)
    arrays["ep_stage_idx"] = ep_stage_idx
    arrays["ep_level_id"] = ep_level_id
    arrays["ep_helmet_id"] = ep_helmet_id
    arrays["ep_is_proc"] = ep_is_proc
    arrays["ep_proc_id"] = ep_proc_id
    arrays["ep_lengths"] = ep_lengths

    np.savez_compressed(out_dir / "dataset.npz", **arrays)

    total_steps = int(ep_lengths.sum()) if n_eps > 0 else 0
    real_eps = int(np.sum(ep_is_proc == 0))
    proc_eps = int(np.sum(ep_is_proc == 1))
    summary = {
        "elapsed_s": round(elapsed_s, 1),
        "jobs_total": int(jobs_total),
        "total_episodes": int(n_eps),
        "real_episodes": real_eps,
        "proc_episodes": proc_eps,
        "real_train_solved_count": len(real_solved_hex),
        "real_train_solved_hex": sorted(real_solved_hex),
        "proc_solved_count": len(proc_solved_ids),
        "proc_solved_by_archetype": proc_by_arch,
        "helmets_episode_counts": {str(k): v for k, v in sorted(helmets_used.items())},
        "total_steps": total_steps,
        "dataset_path": str(out_dir / "dataset.npz"),
        "rows": all_rows,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="archives/expert_v3_r1")
    ap.add_argument("--bench-dir", default="archives/generalist_bench")
    ap.add_argument("--proc-pool-dir", default="archives/proc_wram_pool")
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--easy-budget", type=int, default=18000)
    ap.add_argument("--easy-time", type=float, default=45.0)
    ap.add_argument("--hard-budget", type=int, default=45000)
    ap.add_argument("--hard-time", type=float, default=110.0)
    ap.add_argument("--max-ep-steps", type=int, default=1500)
    ap.add_argument("--proc-count", type=int, default=80)
    ap.add_argument("--proc-budget", type=int, default=10000)
    ap.add_argument("--proc-time", type=float, default=18.0)
    ap.add_argument("--tiers", default="easy,medium,hard")
    ap.add_argument("--only-stages", default="", help="Optional comma-separated hex IDs e.g. 0x17,0x20")
    ap.add_argument("--skip-real", action="store_true")
    ap.add_argument("--skip-proc", action="store_true")
    ap.add_argument("--merge-into", default="", help="Optional existing out-dir to append/merge newly solved episodes into")
    ap.add_argument("--seed-offset", type=int, default=0)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    manifest = json.loads(Path(args.bench_dir, "manifest.json").read_text())
    allowed_tiers = set(args.tiers.split(","))
    only_set = {x.strip().lower() for x in args.only_stages.split(",") if x.strip()} if args.only_stages else None

    jobs: list[tuple[bool, int, int, int, int, float, int]] = []
    if not args.skip_real:
        for idx, st in enumerate(manifest["train"]):
            if st["tier"] not in allowed_tiers:
                continue
            hid = str(st["hex_id"])
            if only_set is not None and hid.lower() not in only_set:
                continue
            if hid in UNSOLVED_PORTFOLIOS:
                for h in UNSOLVED_PORTFOLIOS[hid]:
                    jobs.append((False, idx, h, args.hard_budget, args.max_ep_steps, args.hard_time, args.seed_offset))
            else:
                h_pair = SOLVED_PORTFOLIOS.get(hid, (0, ((idx + args.seed_offset) % 9) + 1))
                for h in h_pair:
                    jobs.append((False, idx, h, args.easy_budget, 1200, args.easy_time, args.seed_offset))

    if not args.skip_proc and args.proc_count > 0:
        jobs.extend(
            select_diverse_proc_jobs(
                args.proc_pool_dir,
                proc_count=args.proc_count,
                proc_budget=args.proc_budget,
                proc_time_limit=args.proc_time,
                proc_max_ep_steps=900,
                seed_offset=args.seed_offset,
            )
        )

    n_real_jobs = sum(1 for j in jobs if not j[0])
    n_proc_jobs = sum(1 for j in jobs if j[0])
    print(
        f"Launching Go-Explore v3 Teacher on {len(jobs)} jobs "
        f"({n_real_jobs} real train + {n_proc_jobs} proc WRAM, {args.workers} workers)...",
        flush=True,
    )

    t0 = time.perf_counter()
    ctx = mp.get_context("spawn")
    results: list[dict[str, Any]] = []
    episodes: list[tuple[dict[str, Any], np.ndarray, np.ndarray]] = []
    all_rows: list[dict[str, Any]] = []

    # Load existing episodes if merging
    if args.merge_into:
        m_dir = Path(args.merge_into)
        if (m_dir / "dataset.npz").exists() and (m_dir / "summary.json").exists():
            old_sum = json.loads((m_dir / "summary.json").read_text())
            old_solved_rows = [r for r in old_sum.get("rows", []) if r.get("solved")]
            all_rows.extend(old_sum.get("rows", []))
            with np.load(m_dir / "dataset.npz") as zf:
                n_old = int(zf["num_episodes"])
                for i in range(n_old):
                    m_arr = zf[f"meta_{i}"]
                    row_meta = (
                        old_solved_rows[i]
                        if i < len(old_solved_rows)
                        else {
                            "stage_idx": int(m_arr[0]),
                            "level_id": int(m_arr[1]),
                            "helmet_id": int(m_arr[2]),
                            "is_proc": bool(m_arr[3]),
                            "proc_id": int(m_arr[4]),
                            "hex_id": f"0x{int(m_arr[1]):02X}" if not m_arr[3] else f"proc_{int(m_arr[4]):04d}",
                            "archetype": "real" if not m_arr[3] else "proc",
                        }
                    )
                    episodes.append((row_meta, zf[f"obs_{i}"], zf[f"act_{i}"]))
            print(f"Loaded {len(episodes)} existing verified episodes from {m_dir}", flush=True)

    with ctx.Pool(
        processes=args.workers,
        initializer=_init_worker,
        initargs=(args.bench_dir, args.proc_pool_dir),
    ) as pool:
        for r in pool.imap_unordered(solve_one_v3, jobs):
            obs_seq = r.pop("obs_seq")
            act_seq = r.pop("act_seq")
            results.append(r)
            all_rows.append(r)
            if r["solved"] and obs_seq is not None and act_seq is not None:
                episodes.append((r, obs_seq, act_seq))
            mark = "SOLVED" if r["solved"] else f"{r['best_bfs_prog']*100:5.1f}%"
            tag = "PROC" if r["is_proc"] else "REAL"
            rf = f" rf={r['replay_fails']}" if r["replay_fails"] > 0 else ""
            print(
                f"  [{tag}] {r['hex_id']:9s} {r['stage_name'][:32]:32s} [{r['tier']:6s}] h={r['helmet_id']} -> "
                f"{mark:7s} len={r['win_len']:4d} cells={r['archive_cells']:4d} ({r['elapsed_s']:5.1f}s){rf}",
                flush=True,
            )

    elapsed = time.perf_counter() - t0
    summary = save_dataset(out_dir, episodes, all_rows, elapsed, len(jobs))
    print(
        f"\nDONE in {summary['elapsed_s']}s: "
        f"real_train_solved={summary['real_train_solved_count']}/26 ({summary['real_episodes']} eps), "
        f"proc_solved={summary['proc_solved_count']}/{args.proc_count if not args.skip_proc else 0} ({summary['proc_episodes']} eps), "
        f"total={summary['total_episodes']} verified episodes, {summary['total_steps']:,} steps -> {summary['dataset_path']}",
        flush=True,
    )
    print("  Real solved hex:", summary["real_train_solved_hex"], flush=True)
    print("  Proc by archetype:", json.dumps(summary["proc_solved_by_archetype"]), flush=True)
    print("  Helmets used:", json.dumps(summary["helmets_episode_counts"]), flush=True)


if __name__ == "__main__":
    main()

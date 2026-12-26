"""Gravity-aware platformer Dijkstra reachability field for Kid Chameleon 68k Level_Layout.

Unlike naive 4-neighbour open-air BFS (which points straight up into ceilings on vertical
stages and baits agents toward Elsewhere telepads), this computes physical platformer
reachability from the true exit flag:
- Walking along ground, slopes, and one-way ledges costs 1.
- Jumping up is cheap (cost 2) ONLY within Kid's jump envelope (<=5 tiles above a standable
  surface or <=3 tiles horizontally across a gap), and expensive (cost 25) in high open air.
- Falling downward is always cheap (cost 1).
- Breakable/interactive blocks (blk 1..11 except hurt blk 6) cost 4 (passable/breakable).
- True solid rock walls (col==6 & blk==0) cost 1500; hazards (col==7 | blk==6) cost 250.
"""
from __future__ import annotations

import heapq
import math

import numpy as np

from src.kc_ram import (
    ADDR_LEVEL_HEIGHT_BLK,
    ADDR_LEVEL_LAYOUT,
    ADDR_LEVEL_WIDTH_BLK,
    KidState,
    u16,
)

WALL_COST = 1500
HAZARD_COST = 250
SOFT_BLK_COST = 4
AIR_UP_COST = 25
INF_DIST = 10**8


def compute_gravity_bfs_and_void(ram: np.ndarray, st: KidState) -> tuple[np.ndarray, np.ndarray, int, int] | None:
    """Compute gravity-aware reverse Dijkstra distance grid AND bottomless-pit void mask."""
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
    soft_blk = (blk >= 1) & (blk <= 11) & (blk != 6)
    hazard = (col == 7) | (blk == 6)
    stand = wall | soft_blk | (col == 2) | (col == 4) | (col == 5)

    # Distance above nearest standable surface below each tile (99 = open bottomless pit!)
    h_above = np.full((hb, wb), 99, dtype=np.int16)
    for y in range(hb - 2, -1, -1):
        on_s = stand[y + 1] & (~wall[y])
        h_above[y] = np.where(on_s, 0, np.minimum(99, h_above[y + 1] + 1))
    h_above[(col == 4) | (col == 5)] = 0

    # Column-void mask: EVERY open-air tile with NO floor anywhere below it!
    void_mask = (h_above >= 99) & (~wall)

    # Mark deep bottomless pits as hazard so BFS never lures Kid off a cliff, while allowing
    # full running jumps (up to 8 tiles wide at cliff height = 4-tile dilation from each lip).
    safe_arc = h_above <= 5
    for _ in range(4):
        sp = np.pad(safe_arc, ((0, 0), (1, 1)), constant_values=False)
        safe_arc = safe_arc | sp[:, :-2] | sp[:, 2:]
    pit_void = void_mask & (~safe_arc)
    hazard = hazard | pit_void

    jumpable = safe_arc

    fx = min(wb - 1, max(0, st.flag_x // 16))
    fy = min(hb - 1, max(0, st.flag_y // 16))
    dist = np.full((hb, wb), INF_DIST, dtype=np.int32)
    dist[fy, fx] = 0
    pq: list[tuple[int, int, int]] = [(0, fy, fx)]

    # Reverse Dijkstra: pop target u=(y,x), relax predecessor p=(py,px) that moves p -> u
    while pq:
        d, y, x = heapq.heappop(pq)
        if d > dist[y, x]:
            continue

        # 1. Horizontal move: (y, x+-1) -> (y, x)
        for px in (x - 1, x + 1):
            if 0 <= px < wb:
                if wall[y, px]:
                    c = WALL_COST
                elif hazard[y, px]:
                    c = HAZARD_COST
                elif soft_blk[y, px]:
                    c = SOFT_BLK_COST
                elif jumpable[y, px]:
                    c = 1
                else:
                    c = 3
                nd = d + c
                if nd < dist[y, px]:
                    dist[y, px] = nd
                    heapq.heappush(pq, (nd, y, px))

        # 2. Fall down: (y-1, x) -> (y, x)
        if y > 0:
            py = y - 1
            if wall[py, x]:
                c = WALL_COST
            elif hazard[py, x]:
                c = HAZARD_COST
            elif soft_blk[py, x]:
                c = SOFT_BLK_COST
            else:
                c = 1
            nd = d + c
            if nd < dist[py, x]:
                dist[py, x] = nd
                heapq.heappush(pq, (nd, py, x))

        # 3. Jump up: (y+1, x) -> (y, x)
        if y + 1 < hb:
            py = y + 1
            if wall[py, x]:
                c = WALL_COST
            elif hazard[py, x]:
                c = HAZARD_COST
            elif soft_blk[py, x]:
                c = SOFT_BLK_COST + 1
            elif jumpable[py, x]:
                c = 2
            else:
                c = AIR_UP_COST
            nd = d + c
            if nd < dist[py, x]:
                dist[py, x] = nd
                heapq.heappush(pq, (nd, py, x))

    return dist, void_mask, wb, hb


def compute_gravity_bfs(ram: np.ndarray, st: KidState) -> tuple[np.ndarray, int, int] | None:
    """Backward-compatible wrapper returning (dist, wb, hb)."""
    res = compute_gravity_bfs_and_void(ram, st)
    if res is None:
        return None
    dist, _, wb, hb = res
    return dist, wb, hb


def local_flow_dir(
    bfs_field: tuple[np.ndarray, int, int] | None,
    kid_x: int,
    kid_y: int,
    fallback_dx: float,
    fallback_dy: float,
) -> tuple[float, float]:
    """Return unit compass vector (dx, dy) pointing toward steepest local gravity-BFS descent."""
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
    y0, y1 = max(0, ky - 5), min(hb - 1, ky + 5)
    x0, x1 = max(0, kx - 5), min(wb - 1, kx + 5)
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

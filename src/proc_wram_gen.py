"""Live 68k WRAM Procedural Level Generator for Kid Chameleon (Genesis Plus GX).

Modifies `Level_Layout` ($FFFFA652) directly inside uncompressed Genesis Plus GX
savestate bytes using ONLY `split="train"` direct stages (easy+medium+hard) from
`archives/generalist_bench/manifest.json` as donor templates (zero leakage).

Implements 5 physically verified procedural archetypes:
1. `gap_pit_gauntlet`  - Carves 2-to-5-tile bottomless pits + floating stepping stones.
2. `crawl_tunnel`      - Inserts 1-tile-high solid-ceiling corridors requiring crawl.
3. `staircase_tower`   - Inserts alternating jump-through/solid vertical ledge climbs.
4. `breakable_hazard`  - Inserts breakable/prize block barriers & real col=7 spikes.
5. `room_column_remix` - Slices 6-to-12-tile vertical terrain strips and re-stitches/mirrors them.

Every generated level passes a strict physical verification gate:
- Gravity-aware reverse Dijkstra BFS (`20 <= start_bfs < 1500`, zero wall-crossings).
- Live 8-frame Genesis Plus GX NOOP stability check (`kid_alive`, `in_game`, no crash).
"""
from __future__ import annotations

import hashlib
import json
import time
import zlib
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import stable_retro as retro

from src.kc_ram import (
    ADDR_LEVEL_HEIGHT_BLK,
    ADDR_LEVEL_LAYOUT,
    ADDR_LEVEL_WIDTH_BLK,
    KidState,
    read_state,
    u16,
)
from src.platformer_bfs import WALL_COST, compute_gravity_bfs_and_void

WRAM_OFFSET_IN_STATE = 16
WRAM_SIZE = 65536

ARCHETYPES: tuple[str, ...] = (
    "gap_pit_gauntlet",
    "crawl_tunnel",
    "staircase_tower",
    "breakable_hazard",
    "room_column_remix",
)

DIRECT_TIERS: tuple[str, ...] = ("easy", "medium", "hard")

# BFS validity bounds: strictly below WALL_COST (1500) so no shortest path ever crosses a solid wall
MIN_VALID_BFS = 20
MAX_VALID_BFS = WALL_COST - 1  # 1499 (< 15000 and guarantees zero WALL_COST crossings)


@dataclass(frozen=True, slots=True)
class TilePalette:
    """Native 16-bit tile IDs extracted from a donor stage's 68k Level_Layout."""

    air: int
    solid_fill: int
    solid_top: int
    oneway_left: int
    oneway_right: int
    breakable: int
    prize: int
    hazard: int
    has_native_hazard: bool
    has_native_slope: bool


@dataclass(slots=True)
class DonorTemplate:
    """Immutable donor stage loaded strictly from `split='train'`."""

    level_id: int
    hex_id: str
    name: str
    tier: str
    murder_wall: bool
    state_bytes: bytes
    wb: int
    hb: int
    kid_x: int
    kid_y: int
    flag_x: int
    flag_y: int
    kx: int
    ky: int
    fx: int
    fy: int
    base_layout: np.ndarray  # (hb, wb) uint16
    base_dist: np.ndarray  # (hb, wb) int32
    base_void: np.ndarray  # (hb, wb) bool
    start_bfs: int
    palette: TilePalette
    spine: list[tuple[int, int]]  # [(x, y), ...] steepest-descent route tiles
    walkable_runs: list[tuple[int, int, int]]  # [(y_floor, x0, x1), ...]


@dataclass(slots=True)
class GeneratedLevel:
    """A verified procedural WRAM level with compact patch representation."""

    proc_id: int
    donor_idx: int
    donor_level_id: int
    donor_hex_id: str
    donor_name: str
    donor_tier: str
    archetype: str
    seed: int
    wb: int
    hb: int
    kid_x: int
    kid_y: int
    flag_x: int
    flag_y: int
    donor_start_bfs: int
    start_bfs: int
    patch_ys: np.ndarray  # uint16
    patch_xs: np.ndarray  # uint16
    patch_vals: np.ndarray  # uint16
    layout_hash: str
    dist: np.ndarray  # (hb, wb) int32
    void_mask: np.ndarray  # (hb, wb) bool
    state_bytes: bytes


def extract_wram_view(state_bytes: bytes | bytearray) -> np.ndarray:
    """Return a 64 KB uint8 view of 68k WRAM inside an uncompressed Genesis Plus GX savestate."""
    if len(state_bytes) < WRAM_OFFSET_IN_STATE + WRAM_SIZE:
        raise ValueError(f"Savestate too short ({len(state_bytes)} bytes) for 68k WRAM slice")
    return np.frombuffer(state_bytes, dtype=np.uint8, count=WRAM_SIZE, offset=WRAM_OFFSET_IN_STATE)


def read_layout_from_ram(ram: np.ndarray, wb: int, hb: int) -> np.ndarray:
    """Read `(hb, wb)` uint16 `Level_Layout` grid from 68k WRAM."""
    n_cells = wb * hb
    end = ADDR_LEVEL_LAYOUT + 2 * n_cells
    if end <= WRAM_SIZE:
        raw = np.frombuffer(ram[ADDR_LEVEL_LAYOUT:end], dtype="<u2")
        return raw.reshape(hb, wb).copy()
    ys = np.arange(hb)[:, None]
    xs = np.arange(wb)[None, :]
    offs = (ADDR_LEVEL_LAYOUT + 2 * (ys * wb + xs)) & 0xFFFF
    return ram[offs].astype(np.uint16) | (ram[(offs + 1) & 0xFFFF].astype(np.uint16) << 8)


def write_layout_to_state(base_state: bytes, layout: np.ndarray) -> bytes:
    """Return a copy of `base_state` with `Level_Layout` replaced by `layout` (`(hb, wb)` uint16)."""
    blob = bytearray(base_state)
    hb, wb = layout.shape
    n_cells = hb * wb
    end = ADDR_LEVEL_LAYOUT + 2 * n_cells
    if end <= WRAM_SIZE:
        raw_bytes = np.ascontiguousarray(layout, dtype="<u2").tobytes()
        off = WRAM_OFFSET_IN_STATE + ADDR_LEVEL_LAYOUT
        blob[off : off + len(raw_bytes)] = raw_bytes
    else:
        flat = layout.reshape(-1)
        for idx in range(n_cells):
            addr = (ADDR_LEVEL_LAYOUT + 2 * idx) & 0xFFFF
            val = int(flat[idx])
            o = WRAM_OFFSET_IN_STATE + addr
            blob[o] = val & 0xFF
            blob[o + 1] = (val >> 8) & 0xFF
    return bytes(blob)


def apply_patch_ops(
    base_state: bytes,
    wb: int,
    ys: np.ndarray,
    xs: np.ndarray,
    vals: np.ndarray,
) -> bytes:
    """Fast reconstruction of a patched savestate from compact `(ys, xs, vals)` uint16 arrays."""
    blob = bytearray(base_state)
    mv = memoryview(blob)
    wram = np.frombuffer(mv, dtype=np.uint8, count=WRAM_SIZE, offset=WRAM_OFFSET_IN_STATE)
    offs = (ADDR_LEVEL_LAYOUT + 2 * (ys.astype(np.int32) * wb + xs.astype(np.int32))) & 0xFFFF
    v = vals.astype(np.uint16)
    wram[offs] = (v & 0xFF).astype(np.uint8)
    wram[(offs + 1) & 0xFFFF] = (v >> 8).astype(np.uint8)
    mv.release()
    return bytes(blob)


def diff_layouts(
    base_layout: np.ndarray,
    new_layout: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute compact `(ys, xs, vals)` uint16 patch ops transforming `base_layout` -> `new_layout`."""
    ys, xs = np.where(new_layout != base_layout)
    vals = new_layout[ys, xs]
    return ys.astype(np.uint16), xs.astype(np.uint16), vals.astype(np.uint16)


def _extract_palette(layout: np.ndarray) -> TilePalette:
    """Extract a donor stage's native solid, one-way, breakable, prize, and hazard tile IDs."""
    col = (layout >> 12) & 0x7
    blk = (layout >> 8) & 0xF
    vis = layout & 0xFF

    solid_mask = (col == 6) & (blk == 0)
    solid_vis = solid_mask & (vis != 0)
    solid_pool = layout[solid_vis] if np.any(solid_vis) else layout[solid_mask]
    solid_fill = int(Counter(solid_pool.tolist()).most_common(1)[0][0]) if solid_pool.size > 0 else 0x6001

    # Prefer a solid tile that naturally appears with open air directly above it (clean ground surface)
    top_mask = np.zeros_like(solid_mask)
    top_mask[1:, :] = solid_vis[1:, :] & (col[:-1, :] == 0) & (blk[:-1, :] == 0)
    top_pool = layout[top_mask]
    solid_top = int(Counter(top_pool.tolist()).most_common(1)[0][0]) if top_pool.size > 0 else solid_fill

    # Verified live on Genesis Plus GX: col=4 and col=5 allow jumping UP through from below
    # and landing cleanly on top (unlike bare col=2 which passes through from above).
    c4_pool = layout[(col == 4) & (vis != 0)]
    c5_pool = layout[(col == 5) & (vis != 0)]
    has_native_slope = bool(c4_pool.size > 0 or c5_pool.size > 0)
    oneway_left = (
        int(Counter(c4_pool.tolist()).most_common(1)[0][0])
        if c4_pool.size > 0
        else (0x4000 | (solid_top & 0xFF))
    )
    oneway_right = (
        int(Counter(c5_pool.tolist()).most_common(1)[0][0])
        if c5_pool.size > 0
        else (0x5000 | (solid_top & 0xFF))
    )

    # Breakable/prize blocks: require col==6 so they are genuinely solid horizontally & headbuttable
    prize_pool = layout[(col == 6) & (blk >= 1) & (blk <= 5)]
    rock_pool = layout[(col == 6) & (blk == 5)]
    soft_pool = layout[(col == 6) & (blk >= 1) & (blk <= 11) & (blk != 6)]
    if rock_pool.size > 0:
        breakable = int(Counter(rock_pool.tolist()).most_common(1)[0][0])
    elif soft_pool.size > 0:
        breakable = int(Counter(soft_pool.tolist()).most_common(1)[0][0])
    else:
        breakable = 0xE50B
    prize = (
        int(Counter(prize_pool.tolist()).most_common(1)[0][0])
        if prize_pool.size > 0
        else 0xE102
    )

    # Contact-damage hazards: col==7 deals immediate HP damage on touch in 68k physics
    haz_pool = layout[col == 7]
    has_native_hazard = bool(haz_pool.size > 0)
    hazard = (
        int(Counter(haz_pool.tolist()).most_common(1)[0][0])
        if haz_pool.size > 0
        else (0x7000 | (solid_top & 0xFF))
    )

    return TilePalette(
        air=0x0000,
        solid_fill=solid_fill,
        solid_top=solid_top,
        oneway_left=oneway_left,
        oneway_right=oneway_right,
        breakable=breakable,
        prize=prize,
        hazard=hazard,
        has_native_hazard=has_native_hazard,
        has_native_slope=has_native_slope,
    )


def _trace_bfs_spine(
    dist: np.ndarray,
    kx: int,
    ky: int,
    fx: int,
    fy: int,
    max_steps: int = 2000,
) -> list[tuple[int, int]]:
    """Trace steepest-descent BFS path from spawn `(kx, ky)` to flag `(fx, fy)`."""
    hb, wb = dist.shape
    cx, cy = kx, ky
    path: list[tuple[int, int]] = [(cx, cy)]
    visited: set[tuple[int, int]] = {(cx, cy)}
    for _ in range(max_steps):
        if abs(cx - fx) <= 1 and abs(cy - fy) <= 1:
            break
        cur_d = int(dist[cy, cx])
        best_next: tuple[int, int] | None = None
        best_score = (cur_d, 10**9)
        for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0)):
            nx, ny = cx + dx, cy + dy
            if 0 <= nx < wb and 0 <= ny < hb and (nx, ny) not in visited:
                nd = int(dist[ny, nx])
                sc = (nd, abs(nx - fx) + abs(ny - fy))
                if sc < best_score:
                    best_score = sc
                    best_next = (nx, ny)
        if best_next is None:
            # Local plateau fallback: look within radius 2 for strictly smaller dist
            for dy in range(-2, 3):
                for dx in range(-2, 3):
                    nx, ny = cx + dx, cy + dy
                    if 0 <= nx < wb and 0 <= ny < hb and (nx, ny) not in visited:
                        nd = int(dist[ny, nx])
                        if nd < cur_d:
                            sc = (nd, abs(nx - fx) + abs(ny - fy))
                            if sc < best_score:
                                best_score = sc
                                best_next = (nx, ny)
        if best_next is None:
            break
        cx, cy = best_next
        visited.add((cx, cy))
        path.append((cx, cy))
    return path


def _safe_zone_mask(wb: int, hb: int, kx: int, ky: int, fx: int, fy: int) -> np.ndarray:
    """Boolean mask of tiles that must NEVER be modified (spawn box, flag box, borders)."""
    prot = np.zeros((hb, wb), dtype=np.bool_)
    # Spawn safe box: generous margin around Kid + solid footing under Kid
    sy0, sy1 = max(0, ky - 4), min(hb, ky + 3)
    sx0, sx1 = max(0, kx - 4), min(wb, kx + 5)
    prot[sy0:sy1, sx0:sx1] = True
    # Exit flag safe box: keep flag GfxObject and landing ledge completely intact
    fy0, fy1 = max(0, fy - 4), min(hb, fy + 4)
    fx0, fx1 = max(0, fx - 5), min(wb, fx + 6)
    prot[fy0:fy1, fx0:fx1] = True
    # Keep outermost 1-tile left/right border intact
    prot[:, 0] = True
    prot[:, wb - 1] = True
    return prot


def _find_walkable_runs(
    layout: np.ndarray,
    dist: np.ndarray,
    spine: list[tuple[int, int]],
    prot: np.ndarray,
    start_bfs: int,
) -> list[tuple[int, int, int]]:
    """Find contiguous horizontal floor runs `(y_floor, x0, x1)` along the playable route."""
    hb, wb = layout.shape
    col = (layout >> 12) & 0x7
    blk = (layout >> 8) & 0xF
    solid = ((col == 6) & (blk == 0)) | ((col == 6) & (blk >= 1) & (blk <= 11) & (blk != 6))
    open_air = (col == 0) & (blk == 0)

    # Mark tiles near the BFS spine (within 3 rows and 3 cols) so we focus on real route terrain
    near_spine = np.zeros((hb, wb), dtype=np.bool_)
    for sx, sy in spine:
        y0, y1 = max(0, sy - 3), min(hb, sy + 4)
        x0, x1 = max(0, sx - 3), min(wb, sx + 4)
        near_spine[y0:y1, x0:x1] = True

    runs: list[tuple[int, int, int]] = []
    for y_floor in range(3, hb):
        y_walk = y_floor - 1
        ok_row = (
            solid[y_floor]
            & open_air[y_walk]
            & (~prot[y_floor])
            & (~prot[y_walk])
            & near_spine[y_walk]
            & (dist[y_walk] < start_bfs + 50)
            & (blk[y_floor] != 12)
        )
        # Extract contiguous runs of length >= 4
        x = 1
        while x < wb - 1:
            if ok_row[x]:
                x0 = x
                while x < wb - 1 and ok_row[x]:
                    x += 1
                if x - x0 >= 4:
                    runs.append((y_floor, x0, x - 1))
            else:
                x += 1
    return runs


def _protected_tiles(donor: DonorTemplate) -> np.ndarray:
    """Return full protection mask including spawn/flag boxes and telepads."""
    prot = _safe_zone_mask(donor.wb, donor.hb, donor.kx, donor.ky, donor.fx, donor.fy)
    blk = (donor.base_layout >> 8) & 0xF
    prot |= blk == 12  # Never destroy or overwrite Elsewhere telepads
    return prot


def _set_cell(
    layout: np.ndarray,
    prot: np.ndarray,
    y: int,
    x: int,
    val: int,
) -> bool:
    hb, wb = layout.shape
    if 0 <= y < hb and 0 <= x < wb and not prot[y, x]:
        layout[y, x] = val
        return True
    return False


# ---------------------------------------------------------------------------
# 5 Procedural Level Archetypes
# ---------------------------------------------------------------------------


def _gen_gap_pit_gauntlet(donor: DonorTemplate, rng: np.random.Generator) -> np.ndarray:
    """Archetype 1: Carve controlled 2-to-5-tile bottomless pits + floating stepping stones."""
    layout = donor.base_layout.copy()
    prot = _protected_tiles(donor)
    pal = donor.palette
    hb, wb = donor.hb, donor.wb

    runs = list(donor.walkable_runs)
    if not runs:
        return layout
    rng.shuffle(runs)

    n_pits = int(rng.integers(3, 10))
    carved_xs: list[tuple[int, int]] = []

    for y_floor, x0, x1 in runs:
        if len(carved_xs) >= n_pits:
            break
        span = x1 - x0 + 1
        if span < 4:
            continue
        pit_w = int(rng.integers(2, min(6, span)))  # 2 to 5 tiles wide
        # Keep at least 1 solid take-off and landing lip inside the run
        lo = x0 + 1
        hi = x1 - pit_w
        if hi < lo:
            lo = x0
            hi = x1 - pit_w + 1
        if hi < lo:
            continue
        px0 = int(rng.integers(lo, hi + 1))
        px1 = px0 + pit_w - 1

        # Avoid overlapping pits horizontally so jumps stay clean
        if any(not (px1 + 2 < a or px0 - 2 > b) for a, b in carved_xs):
            continue

        # Carve pit all the way to bottom + clear 3 tiles of jump headroom above
        for x in range(px0, px1 + 1):
            for y in range(max(0, y_floor - 3), hb):
                _set_cell(layout, prot, y, x, pal.air)

        # Ensure solid take-off & landing lips
        for lip_x in (px0 - 1, px1 + 1):
            _set_cell(layout, prot, y_floor, lip_x, pal.solid_top)
            _set_cell(layout, prot, y_floor - 1, lip_x, pal.air)
            _set_cell(layout, prot, y_floor - 2, lip_x, pal.air)

        # For wider pits (4-5 tiles), add a 1-to-2-tile floating stepping stone
        if pit_w >= 4 and rng.random() < 0.85:
            mid_x = (px0 + px1) // 2
            stone_y = int(np.clip(y_floor + int(rng.integers(-1, 2)), 3, hb - 2))
            stone_w = 2 if (pit_w >= 5 and rng.random() < 0.5) else 1
            for sx in range(mid_x, min(px1, mid_x + stone_w)):
                _set_cell(layout, prot, stone_y, sx, pal.solid_top)

        carved_xs.append((px0, px1))

    # Add 2-4 floating overhead bonus stepping-stone platforms along the route
    n_float = int(rng.integers(2, 5))
    for _ in range(n_float):
        y_floor, x0, x1 = runs[int(rng.integers(0, len(runs)))]
        if x1 - x0 < 3:
            continue
        fx0 = int(rng.integers(x0, x1 - 1))
        fw = int(rng.integers(2, 4))
        fy = y_floor - int(rng.integers(3, 5))
        if fy >= 2:
            for x in range(fx0, min(wb - 1, fx0 + fw)):
                _set_cell(layout, prot, fy, x, pal.solid_top)

    return layout


def _gen_crawl_tunnel(donor: DonorTemplate, rng: np.random.Generator) -> np.ndarray:
    """Archetype 2: Insert 1-tile-high solid-ceiling tunnels requiring DOWN+RIGHT / DOWN+LEFT crawl."""
    layout = donor.base_layout.copy()
    prot = _protected_tiles(donor)
    pal = donor.palette
    hb, wb = donor.hb, donor.wb

    runs = [r for r in donor.walkable_runs if (r[2] - r[1] + 1) >= 5]
    if not runs:
        runs = list(donor.walkable_runs)
    if not runs:
        return layout
    rng.shuffle(runs)

    n_tunnels = int(rng.integers(2, 7))
    placed: list[tuple[int, int, int]] = []

    for y_floor, x0, x1 in runs:
        if len(placed) >= n_tunnels:
            break
        if y_floor < 5:
            continue
        span = x1 - x0 + 1
        # Need 1 entry tile + tunnel length (3..8) + 1 exit tile
        max_len = min(8, span - 2)
        if max_len < 3:
            continue
        t_len = int(rng.integers(3, max_len + 1))
        tx0 = int(rng.integers(x0 + 1, x1 - t_len + 1))
        tx1 = tx0 + t_len - 1

        if any(abs(y_floor - py) <= 4 and not (tx1 + 2 < a or tx0 - 2 > b) for py, a, b in placed):
            continue

        # Build solid floor across entry + tunnel + exit
        for x in range(tx0 - 1, tx1 + 2):
            _set_cell(layout, prot, y_floor, x, pal.solid_top)
            # Clear the 1-tile crawl clearance row (y_floor - 1)
            _set_cell(layout, prot, y_floor - 1, x, pal.air)

        # Standing headroom at entry (tx0 - 1) and exit (tx1 + 1)
        for ex in (tx0 - 1, tx1 + 1):
            _set_cell(layout, prot, y_floor - 2, ex, pal.air)
            _set_cell(layout, prot, y_floor - 3, ex, pal.air)

        # Solid low ceiling at y_floor - 2 (verified live: blocks standing run, allows crawl!)
        # Make ceiling 2-3 tiles thick so standing Kid genuinely must crawl underneath
        ceil_thick = int(rng.integers(2, 4))
        for x in range(tx0, tx1 + 1):
            for dy in range(2, 2 + ceil_thick):
                cy = y_floor - dy
                if cy >= 1:
                    tile = pal.solid_top if dy == 2 + ceil_thick - 1 else pal.solid_fill
                    _set_cell(layout, prot, cy, x, tile)

        placed.append((y_floor, tx0, tx1))

    # If donor was very vertical with few long horizontal runs, carve a crawl tunnel at spine cells
    if not placed and len(donor.spine) > 10:
        for idx in rng.choice(len(donor.spine), size=min(8, len(donor.spine)), replace=False):
            sx, sy = donor.spine[int(idx)]
            if sy < 4 or sy >= hb - 1 or sx < 3 or sx >= wb - 5:
                continue
            if prot[sy, sx] or prot[sy + 1, sx]:
                continue
            for x in range(sx - 1, sx + 4):
                _set_cell(layout, prot, sy + 1, x, pal.solid_top)
                _set_cell(layout, prot, sy, x, pal.air)
            for x in range(sx, sx + 3):
                _set_cell(layout, prot, sy - 1, x, pal.solid_fill)
                _set_cell(layout, prot, sy - 2, x, pal.solid_top)
            _set_cell(layout, prot, sy - 1, sx - 1, pal.air)
            _set_cell(layout, prot, sy - 1, sx + 3, pal.air)
            break

    return layout


def _gen_staircase_tower(donor: DonorTemplate, rng: np.random.Generator) -> np.ndarray:
    """Archetype 3: Insert alternating jump-through/solid ledges and stepped vertical climbs."""
    layout = donor.base_layout.copy()
    prot = _protected_tiles(donor)
    pal = donor.palette
    hb, wb = donor.hb, donor.wb

    runs = list(donor.walkable_runs)
    rng.shuffle(runs)

    n_towers = int(rng.integers(2, 6))
    placed_xs: list[tuple[int, int]] = []

    for y_floor, x0, x1 in runs:
        if len(placed_xs) >= n_towers:
            break
        span = x1 - x0 + 1
        if span < 5 or y_floor < 6:
            continue
        cx = int(rng.integers(x0 + 2, x1 - 1))
        if any(abs(cx - px) < 7 for px, _ in placed_xs):
            continue

        # Decide climb height (2 to 5 tiles above y_floor) while leaving >= 2 tiles ceiling clearance
        max_h = min(5, y_floor - 3)
        if max_h < 2:
            continue
        wall_h = int(rng.integers(2, max_h + 1))

        # Build central stepped wall / barrier forcing vertical climb
        for dy in range(1, wall_h + 1):
            _set_cell(layout, prot, y_floor - dy, cx, pal.solid_fill)
        _set_cell(layout, prot, y_floor - wall_h, cx, pal.solid_top)

        # Clear 2 tiles of open headroom above the top of the barrier
        for x in range(max(1, cx - 2), min(wb - 1, cx + 3)):
            for dy in range(wall_h + 1, wall_h + 4):
                if y_floor - dy >= 1:
                    _set_cell(layout, prot, y_floor - dy, x, pal.air)

        # Build stepped ledges on BOTH sides so traversal works left->right AND right->left!
        use_oneway = bool(rng.random() < 0.65)
        n_steps = max(1, (wall_h + 1) // 2)
        for s in range(1, n_steps + 1):
            sy = y_floor - 2 * s
            if sy < 2:
                break
            # Left approach ledge
            lx0 = cx - 2 * (n_steps - s + 1)
            for lx in range(lx0, lx0 + 2):
                tile = pal.oneway_left if (use_oneway and s % 2 == 1) else pal.solid_top
                _set_cell(layout, prot, sy, lx, tile)
                _set_cell(layout, prot, sy - 1, lx, pal.air)
            # Right approach ledge
            rx0 = cx + 2 * (n_steps - s) + 1
            for rx in range(rx0, rx0 + 2):
                tile = pal.oneway_right if (use_oneway and s % 2 == 1) else pal.solid_top
                _set_cell(layout, prot, sy, rx, tile)
                _set_cell(layout, prot, sy - 1, rx, pal.air)

        placed_xs.append((cx, y_floor))

    # Also scatter 2-5 alternating vertical jump-through ledges along the BFS spine
    if len(donor.spine) > 12:
        step = max(4, len(donor.spine) // 8)
        for i in range(step, len(donor.spine) - step, step):
            sx, sy = donor.spine[i]
            if sy < 4 or sy >= hb - 2 or sx < 3 or sx >= wb - 4:
                continue
            ly = sy - int(rng.integers(1, 3))
            lw = int(rng.integers(2, 4))
            tile = pal.oneway_left if (i // step) % 2 == 0 else pal.solid_top
            for x in range(sx, min(wb - 1, sx + lw)):
                if layout[ly, x] == 0:
                    _set_cell(layout, prot, ly, x, tile)

    return layout


def _gen_breakable_hazard(donor: DonorTemplate, rng: np.random.Generator) -> np.ndarray:
    """Archetype 4: Insert breakable/prize block barriers & real col=7 hazard pockets."""
    layout = donor.base_layout.copy()
    prot = _protected_tiles(donor)
    pal = donor.palette
    hb, wb = donor.hb, donor.wb

    runs = list(donor.walkable_runs)
    if not runs:
        return layout
    rng.shuffle(runs)

    n_obstacles = int(rng.integers(4, 11))
    used_zones: list[tuple[int, int, int]] = []

    for y_floor, x0, x1 in runs:
        if len(used_zones) >= n_obstacles:
            break
        span = x1 - x0 + 1
        if span < 4 or y_floor < 4:
            continue
        ox = int(rng.integers(x0 + 1, x1 - 1))
        if any(abs(y_floor - uy) <= 3 and abs(ox - ux) < 5 for uy, ux, _ in used_zones):
            continue

        kind = int(rng.integers(0, 3))
        if kind == 0:
            # Breakable + prize block column barrier (height 2-3, passable by smashing or jumping over)
            bh = int(rng.integers(2, min(4, y_floor - 1)))
            for dy in range(1, bh + 1):
                tile = pal.prize if (dy == bh and rng.random() < 0.5) else pal.breakable
                _set_cell(layout, prot, y_floor - dy, ox, tile)
            # Ensure open air above barrier so Kid can jump over if desired
            for dy in range(bh + 1, bh + 3):
                if y_floor - dy >= 1:
                    _set_cell(layout, prot, y_floor - dy, ox, pal.air)
            # Optional overhead prize row 2 tiles up beside barrier
            for dx in (-2, 2):
                if 1 <= ox + dx < wb - 1 and y_floor - 3 >= 1:
                    if layout[y_floor - 3, ox + dx] == 0:
                        _set_cell(layout, prot, y_floor - 3, ox + dx, pal.prize)
        elif kind == 1:
            # Recessed 1-to-2-tile hazard spike pocket (real col=7 contact damage!)
            hw = 2 if (span >= 6 and rng.random() < 0.5) else 1
            for x in range(ox, min(x1, ox + hw)):
                _set_cell(layout, prot, y_floor, x, pal.hazard)
                _set_cell(layout, prot, y_floor - 1, x, pal.air)
                _set_cell(layout, prot, y_floor - 2, x, pal.air)
                if y_floor + 1 < hb:
                    _set_cell(layout, prot, y_floor + 1, x, pal.solid_fill)
            # Solid lips on either side
            _set_cell(layout, prot, y_floor, ox - 1, pal.solid_top)
            _set_cell(layout, prot, y_floor, min(wb - 2, ox + hw), pal.solid_top)
            # Floating prize block above the hazard pocket
            if y_floor - 3 >= 1 and rng.random() < 0.7:
                _set_cell(layout, prot, y_floor - 3, ox, pal.prize)
        else:
            # Stepped hazard + breakable bridge combo
            _set_cell(layout, prot, y_floor, ox, pal.hazard)
            _set_cell(layout, prot, y_floor - 1, ox, pal.air)
            if y_floor - 2 >= 2:
                for dx in (-1, 0, 1):
                    tile = pal.prize if dx == 0 else pal.breakable
                    _set_cell(layout, prot, y_floor - 2, ox + dx, tile)
                _set_cell(layout, prot, y_floor - 3, ox, pal.air)

        used_zones.append((y_floor, ox, kind))

    return layout


def _gen_room_column_remix(donor: DonorTemplate, rng: np.random.Generator) -> np.ndarray:
    """Archetype 5: Slice 6-to-12-tile vertical terrain strips and re-stitch/mirror them."""
    layout = donor.base_layout.copy()
    prot = _protected_tiles(donor)
    pal = donor.palette
    hb, wb = donor.hb, donor.wb

    # Identify all contiguous non-protected column spans (columns where spawn/flag are not present)
    col_prot = np.any(prot, axis=0)
    # Wait: telepads in a column might mark col_prot True; only exclude spawn & flag column bands!
    sf_prot = np.zeros(wb, dtype=np.bool_)
    sf_prot[max(0, donor.kx - 4) : min(wb, donor.kx + 5)] = True
    sf_prot[max(0, donor.fx - 5) : min(wb, donor.fx + 6)] = True
    sf_prot[0] = True
    sf_prot[wb - 1] = True

    spans: list[tuple[int, int]] = []
    x = 1
    while x < wb - 1:
        if not sf_prot[x]:
            x0 = x
            while x < wb - 1 and not sf_prot[x]:
                x += 1
            if x - x0 >= 12:
                spans.append((x0, x))
        else:
            x += 1

    if not spans:
        return layout

    # Choose the primary span (prefer span between kx and fx, else widest span)
    lo_kf, hi_kf = min(donor.kx, donor.fx), max(donor.kx, donor.fx)
    spans.sort(
        key=lambda sp: (
            1 if (sp[0] < hi_kf and sp[1] > lo_kf) else 0,
            sp[1] - sp[0],
        ),
        reverse=True,
    )
    span_x0, span_x1 = spans[0]
    span_w = span_x1 - span_x0

    # Slice the span into 6-to-12-tile-wide vertical strips
    strip_w = int(rng.integers(6, min(13, max(7, span_w // 2 + 1))))
    n_strips = span_w // strip_w
    if n_strips < 2:
        strip_w = max(6, span_w // 2)
        n_strips = span_w // strip_w
    if n_strips < 2:
        return layout

    orig_strips = [
        donor.base_layout[:, span_x0 + i * strip_w : span_x0 + (i + 1) * strip_w].copy()
        for i in range(n_strips)
    ]

    # Build a novel permutation (guaranteeing it differs from identity) + optional horizontal mirrors
    order = list(range(n_strips))
    if n_strips == 2:
        order = [1, 0]
    else:
        # Either swap a local subset of 2..5 strips (high solvability) or full shuffle
        if rng.random() < 0.65 and n_strips >= 4:
            k_swap = int(rng.integers(2, min(6, n_strips + 1)))
            chosen = rng.choice(n_strips, size=k_swap, replace=False).tolist()
            perm = list(chosen)
            rng.shuffle(perm)
            if perm == chosen:
                perm = perm[1:] + perm[:1]
            for src_i, dst_i in zip(chosen, perm):
                order[dst_i] = src_i
        else:
            rng.shuffle(order)
            if order == list(range(n_strips)):
                order[0], order[1] = order[1], order[0]

    mirror_prob = float(rng.uniform(0.25, 0.55))
    seam_xs: list[int] = []
    for i, src_idx in enumerate(order):
        dst_x0 = span_x0 + i * strip_w
        dst_x1 = dst_x0 + strip_w
        strip = orig_strips[src_idx].copy()
        if rng.random() < mirror_prob:
            strip = strip[:, ::-1]
            # Swap left/right slope collision bits (col 4 <-> col 5) when mirrored!
            c = (strip >> 12) & 0x7
            m4 = c == 4
            m5 = c == 5
            strip[m4] = (strip[m4] & 0x8FFF) | (5 << 12)
            strip[m5] = (strip[m5] & 0x8FFF) | (4 << 12)
        # Never overwrite protected tiles (telepads)
        sub_prot = prot[:, dst_x0:dst_x1]
        dst_slice = layout[:, dst_x0:dst_x1]
        dst_slice[~sub_prot] = strip[~sub_prot]
        seam_xs.append(dst_x0)
    seam_xs.append(span_x0 + n_strips * strip_w)

    # Smooth strip seams along the donor's spine height so remixed rooms stay physically connected
    spine_y_by_x: dict[int, list[int]] = {}
    for sx, sy in donor.spine:
        spine_y_by_x.setdefault(sx, []).append(sy)

    for seam_x in seam_xs:
        if seam_x <= 1 or seam_x >= wb - 2:
            continue
        # Find typical spine height near seam_x
        near_ys: list[int] = []
        for dx in range(-3, 4):
            near_ys.extend(spine_y_by_x.get(seam_x + dx, ()))
        if not near_ys:
            continue
        cy = int(np.median(near_ys))
        # Ensure a 3-tile-high passable doorway + solid sill right across the seam
        for dx in (-1, 0, 1):
            tx = seam_x + dx
            for dy in (-2, -1, 0):
                _set_cell(layout, prot, cy + dy, tx, pal.air)
            if cy + 1 < hb:
                col_below = (int(layout[cy + 1, tx]) >> 12) & 0x7
                if col_below not in (4, 5, 6):
                    _set_cell(layout, prot, cy + 1, tx, pal.solid_top)

    return layout


ARCHETYPE_FUNCS = {
    "gap_pit_gauntlet": _gen_gap_pit_gauntlet,
    "crawl_tunnel": _gen_crawl_tunnel,
    "staircase_tower": _gen_staircase_tower,
    "breakable_hazard": _gen_breakable_hazard,
    "room_column_remix": _gen_room_column_remix,
}


# ---------------------------------------------------------------------------
# Main Procedural WRAM Generator
# ---------------------------------------------------------------------------


class ProceduralWramGenerator:
    """Deterministic live 68k WRAM procedural level generator (train-split donors only)."""

    def __init__(
        self,
        bench_dir: str | Path = "archives/generalist_bench",
        seed: int = 0,
        tiers: tuple[str, ...] = DIRECT_TIERS,
    ) -> None:
        self.bench_dir = Path(bench_dir)
        self.seed = int(seed)
        self.rng = np.random.default_rng(self.seed)
        self.tiers = tiers
        self.donors: list[DonorTemplate] = self._load_train_donors()
        if not self.donors:
            raise RuntimeError(f"No train direct donor stages loaded from {self.bench_dir}")
        self._donor_by_hex: dict[str, DonorTemplate] = {d.hex_id: d for d in self.donors}

    def _load_train_donors(self) -> list[DonorTemplate]:
        manifest_path = self.bench_dir / "manifest.json"
        manifest = json.loads(manifest_path.read_text())
        # ZERO LEAKAGE: strictly read ONLY manifest["train"] and never touch unseen_* files!
        train_entries = manifest["train"]
        donors: list[DonorTemplate] = []
        for item in train_entries:
            state_file = str(item["state_file"])
            if state_file.startswith("unseen_") or "unseen" in state_file:
                raise AssertionError(f"ZERO LEAKAGE VIOLATION: refused to open {state_file}")
            tier = str(item.get("tier", ""))
            if tier not in self.tiers:
                continue
            raw = zlib.decompress((self.bench_dir / state_file).read_bytes())
            ram = extract_wram_view(raw)
            st = read_state(ram)
            wb = u16(ram, ADDR_LEVEL_WIDTH_BLK)
            hb = u16(ram, ADDR_LEVEL_HEIGHT_BLK)
            bfs_res = compute_gravity_bfs_and_void(ram, st)
            if bfs_res is None:
                continue
            dist, void_mask, b_wb, b_hb = bfs_res
            assert b_wb == wb and b_hb == hb
            kx = min(wb - 1, max(0, st.kid_x // 16))
            ky = min(hb - 1, max(0, st.kid_y // 16))
            fx = min(wb - 1, max(0, st.flag_x // 16))
            fy = min(hb - 1, max(0, st.flag_y // 16))
            start_bfs = int(dist[ky, kx])
            if not (MIN_VALID_BFS <= start_bfs <= MAX_VALID_BFS):
                continue

            layout = read_layout_from_ram(ram, wb, hb)
            palette = _extract_palette(layout)
            spine = _trace_bfs_spine(dist, kx, ky, fx, fy)
            prot = _safe_zone_mask(wb, hb, kx, ky, fx, fy)
            prot |= ((layout >> 8) & 0xF) == 12
            runs = _find_walkable_runs(layout, dist, spine, prot, start_bfs)

            donors.append(
                DonorTemplate(
                    level_id=int(item["level_id"]),
                    hex_id=str(item["hex_id"]),
                    name=str(item["name"]),
                    tier=tier,
                    murder_wall=bool(item.get("murder_wall", False)),
                    state_bytes=raw,
                    wb=wb,
                    hb=hb,
                    kid_x=st.kid_x,
                    kid_y=st.kid_y,
                    flag_x=st.flag_x,
                    flag_y=st.flag_y,
                    kx=kx,
                    ky=ky,
                    fx=fx,
                    fy=fy,
                    base_layout=layout,
                    base_dist=dist,
                    base_void=void_mask,
                    start_bfs=start_bfs,
                    palette=palette,
                    spine=spine,
                    walkable_runs=runs,
                )
            )
        return donors

    def generate_one(
        self,
        archetype: str,
        donor_idx: int | None = None,
        seed: int | None = None,
        env: Any | None = None,
        proc_id: int = 0,
        min_changed_tiles: int = 10,
        verify_emu_frames: int = 8,
    ) -> GeneratedLevel | None:
        """Generate and strictly verify a single procedural WRAM level.

        Returns `None` if the candidate fails BFS solvability, mutation count, or
        live Genesis Plus GX stability verification.
        """
        if archetype not in ARCHETYPE_FUNCS:
            raise ValueError(f"Unknown archetype {archetype!r}; expected one of {ARCHETYPES}")
        lvl_seed = int(self.rng.integers(0, 2**31 - 1)) if seed is None else int(seed)
        lvl_rng = np.random.default_rng(lvl_seed)

        if donor_idx is None:
            donor_idx = int(lvl_rng.integers(0, len(self.donors)))
        donor = self.donors[donor_idx]

        new_layout = ARCHETYPE_FUNCS[archetype](donor, lvl_rng)
        ys, xs, vals = diff_layouts(donor.base_layout, new_layout)
        if len(vals) < min_changed_tiles:
            return None

        patched_state = write_layout_to_state(donor.state_bytes, new_layout)
        ram = extract_wram_view(patched_state)
        st0 = read_state(ram)

        # Gate 1: Gravity-aware platformer BFS verification (zero solid wall-crossings!)
        bfs_res = compute_gravity_bfs_and_void(ram, st0)
        if bfs_res is None:
            return None
        dist, void_mask, wb, hb = bfs_res
        kx = min(wb - 1, max(0, st0.kid_x // 16))
        ky = min(hb - 1, max(0, st0.kid_y // 16))
        start_bfs = int(dist[ky, kx])
        if not (MIN_VALID_BFS <= start_bfs <= MAX_VALID_BFS):
            return None

        # Gate 2: Live Genesis Plus GX 8-frame NOOP stability verification
        if env is not None and verify_emu_frames > 0:
            noop = np.zeros(12, dtype=np.int8)
            try:
                env.em.set_state(patched_state)
                for _ in range(verify_emu_frames):
                    env.step(noop)
                ram_after = env.get_ram()
                st_after = read_state(ram_after)
            except Exception:
                return None
            if not (st_after.kid_alive and st_after.in_game and st_after.level_id == donor.level_id):
                return None
            if st_after.hp < 1:
                return None
            # Ensure Kid did not fall into an accidental pit immediately on spawn
            if st_after.kid_y - st0.kid_y > 24:
                return None

        h = hashlib.blake2b(digest_size=12)
        h.update(donor.hex_id.encode("ascii"))
        h.update(ys.tobytes())
        h.update(xs.tobytes())
        h.update(vals.tobytes())
        layout_hash = h.hexdigest()

        return GeneratedLevel(
            proc_id=proc_id,
            donor_idx=donor_idx,
            donor_level_id=donor.level_id,
            donor_hex_id=donor.hex_id,
            donor_name=donor.name,
            donor_tier=donor.tier,
            archetype=archetype,
            seed=lvl_seed,
            wb=wb,
            hb=hb,
            kid_x=st0.kid_x,
            kid_y=st0.kid_y,
            flag_x=st0.flag_x,
            flag_y=st0.flag_y,
            donor_start_bfs=donor.start_bfs,
            start_bfs=start_bfs,
            patch_ys=ys,
            patch_xs=xs,
            patch_vals=vals,
            layout_hash=layout_hash,
            dist=dist,
            void_mask=void_mask,
            state_bytes=patched_state,
        )

    def generate_pool(
        self,
        n_levels: int = 500,
        out_dir: str | Path = "archives/proc_wram_pool",
        verify_emu_frames: int = 8,
        max_attempt_factor: int = 12,
        verbose: bool = True,
    ) -> dict[str, Any]:
        """Generate, physically verify, and save a compact reproducible pool of `n_levels` levels.

        Stores:
        - `manifest.json`: per-level metadata + summary statistics (zero-leakage provenance).
        - `patches.npz`: flat uint16 patch_ops (`offsets`, `ys`, `xs`, `vals`).
        - `bfs_cache.npz`: compact packed BFS grids (`dist_data` uint16 + `void_packed` bit-packed).
        """
        t0 = time.perf_counter()
        out_path = Path(out_dir)
        out_path.mkdir(parents=True, exist_ok=True)

        env = retro.make("KidChameleon-Genesis-v0", state="BlueLakeWoods1", render_mode=None)
        env.reset()

        # Balanced target count across all 5 archetypes
        per_arch = n_levels // len(ARCHETYPES)
        rem = n_levels % len(ARCHETYPES)
        targets = {
            arch: per_arch + (1 if i < rem else 0)
            for i, arch in enumerate(ARCHETYPES)
        }

        accepted: list[GeneratedLevel] = []
        seen_hashes: set[str] = set()
        attempts_by_arch: dict[str, int] = {a: 0 for a in ARCHETYPES}
        accepted_by_arch: dict[str, int] = {a: 0 for a in ARCHETYPES}

        try:
            for arch in ARCHETYPES:
                target_n = targets[arch]
                max_attempts = max(target_n * max_attempt_factor, 200)
                donor_cursor = 0
                while accepted_by_arch[arch] < target_n and attempts_by_arch[arch] < max_attempts:
                    attempts_by_arch[arch] += 1
                    # Cycle across all train donors for uniform biome & topology diversity
                    donor_idx = donor_cursor % len(self.donors)
                    donor_cursor += 1
                    lvl_seed = int(self.rng.integers(0, 2**31 - 1))
                    lvl = self.generate_one(
                        archetype=arch,
                        donor_idx=donor_idx,
                        seed=lvl_seed,
                        env=env,
                        proc_id=len(accepted),
                        verify_emu_frames=verify_emu_frames,
                    )
                    if lvl is None or lvl.layout_hash in seen_hashes:
                        continue
                    seen_hashes.add(lvl.layout_hash)
                    accepted.append(lvl)
                    accepted_by_arch[arch] += 1
                if verbose:
                    att = attempts_by_arch[arch]
                    acc = accepted_by_arch[arch]
                    rate = (100.0 * acc / att) if att > 0 else 0.0
                    print(f"  [{arch:18s}] {acc:3d}/{target_n} verified ({att} attempts, {rate:5.1f}% pass)")
        finally:
            env.close()

        if len(accepted) < n_levels:
            raise RuntimeError(
                f"Only generated {len(accepted)}/{n_levels} verified levels "
                f"(counts={accepted_by_arch}, attempts={attempts_by_arch})"
            )

        # Pack compact patch_ops (`patches.npz`)
        patch_offsets = np.zeros(len(accepted) + 1, dtype=np.int32)
        all_ys: list[np.ndarray] = []
        all_xs: list[np.ndarray] = []
        all_vals: list[np.ndarray] = []
        for i, lvl in enumerate(accepted):
            patch_offsets[i + 1] = patch_offsets[i] + len(lvl.patch_vals)
            all_ys.append(lvl.patch_ys)
            all_xs.append(lvl.patch_xs)
            all_vals.append(lvl.patch_vals)

        np.savez_compressed(
            out_path / "patches.npz",
            offsets=patch_offsets,
            ys=np.concatenate(all_ys) if all_ys else np.zeros(0, dtype=np.uint16),
            xs=np.concatenate(all_xs) if all_xs else np.zeros(0, dtype=np.uint16),
            vals=np.concatenate(all_vals) if all_vals else np.zeros(0, dtype=np.uint16),
        )

        # Pack ultra-compact BFS + void cache (`bfs_cache.npz`):
        # dist stored as uint16 (clamped to 65535), void_mask bit-packed -> <10 MB RAM, <0.2s load!
        dist_offsets = np.zeros(len(accepted) + 1, dtype=np.int64)
        void_offsets = np.zeros(len(accepted) + 1, dtype=np.int64)
        shapes = np.zeros((len(accepted), 2), dtype=np.uint16)
        dist_chunks: list[np.ndarray] = []
        void_chunks: list[np.ndarray] = []
        for i, lvl in enumerate(accepted):
            shapes[i, 0] = lvl.hb
            shapes[i, 1] = lvl.wb
            d_u16 = np.minimum(lvl.dist, 65535).astype(np.uint16).reshape(-1)
            v_bits = np.packbits(lvl.void_mask.astype(np.uint8).reshape(-1))
            dist_offsets[i + 1] = dist_offsets[i] + d_u16.size
            void_offsets[i + 1] = void_offsets[i] + v_bits.size
            dist_chunks.append(d_u16)
            void_chunks.append(v_bits)

        np.savez_compressed(
            out_path / "bfs_cache.npz",
            shapes=shapes,
            dist_offsets=dist_offsets,
            dist_data=np.concatenate(dist_chunks),
            void_offsets=void_offsets,
            void_packed=np.concatenate(void_chunks),
        )

        elapsed = time.perf_counter() - t0
        total_attempts = sum(attempts_by_arch.values())
        bfs_vals = [lvl.start_bfs for lvl in accepted]
        meta_levels = [
            {
                "proc_id": lvl.proc_id,
                "donor_level_id": lvl.donor_level_id,
                "donor_hex_id": lvl.donor_hex_id,
                "donor_name": lvl.donor_name,
                "donor_tier": lvl.donor_tier,
                "archetype": lvl.archetype,
                "seed": lvl.seed,
                "wb": lvl.wb,
                "hb": lvl.hb,
                "kid_x": lvl.kid_x,
                "kid_y": lvl.kid_y,
                "flag_x": lvl.flag_x,
                "flag_y": lvl.flag_y,
                "donor_start_bfs": lvl.donor_start_bfs,
                "start_bfs": lvl.start_bfs,
                "n_patched_tiles": int(len(lvl.patch_vals)),
                "layout_hash": lvl.layout_hash,
            }
            for lvl in accepted
        ]

        summary: dict[str, Any] = {
            "source_bench_dir": str(self.bench_dir),
            "source_split": "train",
            "donor_tiers": list(self.tiers),
            "n_donors": len(self.donors),
            "donor_hex_ids": [d.hex_id for d in self.donors],
            "seed": self.seed,
            "n_levels": len(accepted),
            "total_attempts": total_attempts,
            "pass_rate": round(len(accepted) / max(1, total_attempts), 4),
            "elapsed_sec": round(elapsed, 3),
            "levels_per_sec": round(len(accepted) / max(1e-6, elapsed), 2),
            "archetype_counts": accepted_by_arch,
            "archetype_attempts": attempts_by_arch,
            "bfs_stats": {
                "min": int(min(bfs_vals)),
                "p25": int(np.percentile(bfs_vals, 25)),
                "median": int(np.median(bfs_vals)),
                "p75": int(np.percentile(bfs_vals, 75)),
                "max": int(max(bfs_vals)),
                "mean": round(float(np.mean(bfs_vals)), 1),
            },
            "levels": meta_levels,
        }
        (out_path / "manifest.json").write_text(json.dumps(summary, indent=2) + "\n")
        return summary


# ---------------------------------------------------------------------------
# Fast Compact Pool Loader (<2s load, <15 MB RAM for 500 levels!)
# ---------------------------------------------------------------------------


class ProcWramPool:
    """Fast, low-RAM loader for a pre-generated procedural WRAM level pool."""

    def __init__(
        self,
        pool_dir: str | Path = "archives/proc_wram_pool",
        bench_dir: str | Path | None = None,
    ) -> None:
        self.pool_dir = Path(pool_dir)
        self.manifest: dict[str, Any] = json.loads((self.pool_dir / "manifest.json").read_text())
        assert self.manifest.get("source_split") == "train", "Pool must be generated from train split only"
        self.levels: list[dict[str, Any]] = self.manifest["levels"]

        # Store referenced train donor states compressed (~1.5 MB RAM for 25 stages) and
        # decompress on episode reset (<1 ms) so 500 procedural levels stay well under 15 MB RAM.
        bdir = Path(bench_dir) if bench_dir is not None else Path(self.manifest["source_bench_dir"])
        bench_manifest = json.loads((bdir / "manifest.json").read_text())
        needed_hex = {str(m["donor_hex_id"]) for m in self.levels}
        self._donor_states_zlib: dict[str, bytes] = {}
        for item in bench_manifest["train"]:
            hid = str(item["hex_id"])
            if hid in needed_hex:
                sf = str(item["state_file"])
                assert not sf.startswith("unseen_"), f"ZERO LEAKAGE VIOLATION: {sf}"
                self._donor_states_zlib[hid] = (bdir / sf).read_bytes()

        with np.load(self.pool_dir / "patches.npz") as pz:
            self._patch_offsets: np.ndarray = pz["offsets"]
            self._patch_ys: np.ndarray = pz["ys"]
            self._patch_xs: np.ndarray = pz["xs"]
            self._patch_vals: np.ndarray = pz["vals"]

        with np.load(self.pool_dir / "bfs_cache.npz") as bz:
            self._shapes: np.ndarray = bz["shapes"]
            self._dist_offsets: np.ndarray = bz["dist_offsets"]
            self._dist_data: np.ndarray = bz["dist_data"]
            self._void_offsets: np.ndarray = bz["void_offsets"]
            self._void_packed: np.ndarray = bz["void_packed"]

    def __len__(self) -> int:
        return len(self.levels)

    def ram_bytes(self) -> int:
        """Exact in-memory byte footprint of donor states + patches + BFS/void arrays."""
        total = sum(len(b) for b in self._donor_states_zlib.values())
        for arr in (
            self._patch_offsets,
            self._patch_ys,
            self._patch_xs,
            self._patch_vals,
            self._shapes,
            self._dist_offsets,
            self._dist_data,
            self._void_offsets,
            self._void_packed,
        ):
            total += int(arr.nbytes)
        return total

    def get_state_bytes(self, proc_id: int) -> bytes:
        """Reconstruct the uncompressed Genesis Plus GX savestate bytes for `proc_id` (<1 ms)."""
        meta = self.levels[proc_id]
        base = zlib.decompress(self._donor_states_zlib[meta["donor_hex_id"]])
        p0 = int(self._patch_offsets[proc_id])
        p1 = int(self._patch_offsets[proc_id + 1])
        return apply_patch_ops(
            base,
            int(meta["wb"]),
            self._patch_ys[p0:p1],
            self._patch_xs[p0:p1],
            self._patch_vals[p0:p1],
        )

    def get_bfs_and_void(self, proc_id: int) -> tuple[np.ndarray, np.ndarray, int, int]:
        """Return `(dist_int32, void_bool, wb, hb)` for `proc_id` (<0.03 ms)."""
        hb = int(self._shapes[proc_id, 0])
        wb = int(self._shapes[proc_id, 1])
        d0 = int(self._dist_offsets[proc_id])
        d1 = int(self._dist_offsets[proc_id + 1])
        dist = self._dist_data[d0:d1].reshape(hb, wb).astype(np.int32)
        v0 = int(self._void_offsets[proc_id])
        v1 = int(self._void_offsets[proc_id + 1])
        void_mask = np.unpackbits(self._void_packed[v0:v1])[: hb * wb].reshape(hb, wb).astype(np.bool_)
        return dist, void_mask, wb, hb

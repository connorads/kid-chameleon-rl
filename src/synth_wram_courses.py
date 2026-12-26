"""From-Scratch Synthetic 68k WRAM Platformer Course Generator for Kid Chameleon.

Unlike local perturbation generators (`src/proc_wram_gen.py`), this module takes clean
wide/tall `split="train"` donor shells, extracts each donor's real visual + collision
tile palette, **completely wipes `Level_Layout` ($FFFFA652) to open air**, and
synthesizes a brand-new platformer course from scratch between spawn (`kid_x, kid_y`)
and exit flag (`flag_x, flag_y`) using a composable 8-primitive Segment Grammar:

1. `flat_gap_run`        - Variable-width bottomless pit gaps (2..5 tiles) + varying lip heights (-2..+3).
2. `stepped_ascent`      - Multi-tier jump-through slope/ledge staircases (`col=4/5`) climbing 4..10 tiles.
3. `crawl_gauntlet`      - 1-tile-tall solid ceilings requiring `DOWN+RIGHT`/`DOWN+LEFT` crawl + short hops.
4. `spike_precision`     - Narrow 2..3-tile landing pads flanked by real `col=7` spikes/hazards.
5. `breakable_fortress`  - Solid fortress walls with breakable/prize doorways (`blk=1..5`) + over-climb ledges.
6. `drop_shaft`          - Safe controlled vertical descents with alternating catch ledges above hazards.
7. `sky_islands`         - Floating island chains over completely open bottomless void.
8. `switchback_climb`    - Zig-zag left-then-right vertical climb forcing bidirectional traversal.

Strict Zero-Leakage & Physical Verification Gate:
- Reads ONLY `split="train"` donor shells from `archives/generalist_bench/manifest.json`.
- Preserves safe spawn platform under `(kid_x, kid_y)` and landing platform under `(flag_x, flag_y)`.
- Passes `compute_gravity_bfs_and_void` with clean finite path (`30 <= start_bfs < 1200`, zero wall-blocks).
- Passes live 8-frame Genesis Plus GX NOOP stability check (`kid_alive`, `in_game`, `hp > 0`).
- Writes the exact `patches.npz` + `bfs_cache.npz` + `manifest.json` schema consumed directly
  by `ProcWramPool` and `GeneralistV3KidEnv` with zero environment changes.
"""
from __future__ import annotations

import argparse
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
    ADDR_LEVEL_WIDTH_BLK,
    read_state,
    u16,
)
from src.platformer_bfs import WALL_COST, compute_gravity_bfs_and_void
from src.proc_wram_gen import (
    TilePalette,
    _extract_palette,
    diff_layouts,
    extract_wram_view,
    read_layout_from_ram,
    write_layout_to_state,
)

# Strict BFS bounds for synthesized courses (strictly below WALL_COST=1500 -> zero wall crossings)
MIN_SYNTH_BFS = 30
MAX_SYNTH_BFS = 1199
assert MAX_SYNTH_BFS < WALL_COST

SEGMENT_PRIMITIVES: tuple[str, ...] = (
    "flat_gap_run",
    "stepped_ascent",
    "crawl_gauntlet",
    "spike_precision",
    "breakable_fortress",
    "drop_shaft",
    "sky_islands",
    "switchback_climb",
)

COURSE_ARCHETYPES: tuple[str, ...] = (
    *SEGMENT_PRIMITIVES,
    "mixed_gauntlet",
)

# Clean wide/tall split="train" donor shells covering diverse palettes, biomes, and aspect ratios.
# Includes all 6 prompt reference shells (0x00, 0x08, 0x0A, 0x0B, 0x36, 0x24) plus additional
# clean wide/tall split="train" direct shells for maximum biome & directional diversity.
DEFAULT_DONOR_HEX_IDS: tuple[str, ...] = (
    "0x00",  # Blue Lake Woods 1        (200x28, horizontal wide, forest)
    "0x08",  # Hills of the Warrior 1   (480x14, ultra-wide sprint)
    "0x0A",  # Wind City                (120x56, loop-back right+drop+left, city)
    "0x0B",  # Sinister Sewers          (140x56, wide+tall, sewers)
    "0x36",  # Hidden Caverns           (120x70, wide+tall, caverns)
    "0x24",  # Wind Castles 1           (120x70, tall vertical climb, castle)
    "0x09",  # Hills of the Warrior 2   (240x28, wide horizontal, hills)
    "0x20",  # Woods of Despair 2       (120x70, wide+tall, dark woods)
    "0x2F",  # Beneath the Twisted Hills(100x70, wide+tall ascending)
    "0x25",  # Wind Castles 2           (120x56, wide+tall descending, castle)
    "0x29",  # Boomerang Bridge         (120x58, leftward ascending!)
    "0x0F",  # Stormwalk Mountain       (100x70, wide+tall descending, mountain)
    "0x1B",  # Skydragon Castle 1       (120x56, wide+tall, sky castle)
    "0x1A",  # The Deadly Skyscrapers   (140x56, wide+tall, skyscrapers)
    "0x2D",  # Hills of Forever         (140x56, wide+tall ascending, hills)
    "0x19",  # Madmaze Mountain         ( 80x84, tall vertical climb, mountain)
)


@dataclass(slots=True)
class SynthDonorShell:
    """Clean `split="train"` donor shell providing palette, dimensions, and spawn/flag anchors."""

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
    donor_start_bfs: int
    base_layout: np.ndarray  # (hb, wb) uint16
    palette: TilePalette


@dataclass(slots=True)
class SynthesizedCourse:
    """A from-scratch synthesized and physically verified 68k WRAM course."""

    proc_id: int
    donor_idx: int
    donor_level_id: int
    donor_hex_id: str
    donor_name: str
    donor_tier: str
    archetype: str
    segments: list[str]
    seed: int
    wb: int
    hb: int
    kid_x: int
    kid_y: int
    flag_x: int
    flag_y: int
    donor_start_bfs: int
    start_bfs: int
    patch_ys: np.ndarray
    patch_xs: np.ndarray
    patch_vals: np.ndarray
    layout_hash: str
    dist: np.ndarray
    void_mask: np.ndarray
    state_bytes: bytes


class CourseCanvas:
    """Mutable `(hb, wb)` wiped tile canvas with spawn/flag protection and helper writers."""

    def __init__(self, donor: SynthDonorShell) -> None:
        self.donor = donor
        self.wb = donor.wb
        self.hb = donor.hb
        self.pal = donor.palette
        self.layout = np.full((self.hb, self.wb), self.pal.air, dtype=np.uint16)
        self.prot = np.zeros((self.hb, self.wb), dtype=np.bool_)

        # Solid outer left/right borders keep Kid inside the playable map.
        if donor.kx > 0 and donor.fx > 0:
            self.layout[:, 0] = self.pal.solid_fill
            self.prot[:, 0] = True
        if donor.kx < self.wb - 1 and donor.fx < self.wb - 1:
            self.layout[:, self.wb - 1] = self.pal.solid_fill
            self.prot[:, self.wb - 1] = True

        self.y_spawn = min(self.hb - 1, donor.ky + 1)
        self.y_flag = min(self.hb - 1, donor.fy + 1)
        self._build_safe_anchors()

    def _build_safe_anchors(self) -> None:
        kx, ky = self.donor.kx, self.donor.ky
        fx, fy = self.donor.fx, self.donor.fy

        # Spawn platform directly under (kid_x, kid_y) with 2-row thickness and open headroom.
        sx0 = max(1, kx - 3)
        sx1 = min(self.wb - 2, kx + 4)
        self._raw_platform(self.y_spawn, sx0, sx1, thickness=2, clear_above=4)
        # Protect Kid's immediate spawn volume & direct footing.
        self.prot[max(0, ky - 3) : min(self.hb, self.y_spawn + 2), max(1, kx - 2) : min(self.wb - 1, kx + 3)] = True

        # Exit flag landing platform directly under (flag_x, flag_y) with open headroom.
        fx0 = max(1, fx - 4)
        fx1 = min(self.wb - 2, fx + 4)
        self._raw_platform(self.y_flag, fx0, fx1, thickness=2, clear_above=4)
        # Protect flag volume & direct footing.
        self.prot[max(0, fy - 3) : min(self.hb, self.y_flag + 2), max(1, fx - 2) : min(self.wb - 1, fx + 3)] = True

    def _raw_platform(self, y: int, x0: int, x1: int, thickness: int = 2, clear_above: int = 3) -> None:
        if x0 > x1:
            x0, x1 = x1, x0
        x0 = max(1, x0)
        x1 = min(self.wb - 2, x1)
        if not (1 <= y < self.hb):
            return
        for x in range(x0, x1 + 1):
            for dy in range(1, clear_above + 1):
                if y - dy >= 0:
                    self.layout[y - dy, x] = self.pal.air
            self.layout[y, x] = self.pal.solid_top
            for dy in range(1, thickness):
                if y + dy < self.hb:
                    self.layout[y + dy, x] = self.pal.solid_fill

    def set_tile(self, y: int, x: int, val: int) -> None:
        if 0 <= y < self.hb and 0 <= x < self.wb and not self.prot[y, x]:
            self.layout[y, x] = val

    def clear_rect(self, y0: int, y1: int, x0: int, x1: int) -> None:
        if y0 > y1:
            y0, y1 = y1, y0
        if x0 > x1:
            x0, x1 = x1, x0
        y0 = max(0, y0)
        y1 = min(self.hb - 1, y1)
        x0 = max(1, x0)
        x1 = min(self.wb - 2, x1)
        for y in range(y0, y1 + 1):
            for x in range(x0, x1 + 1):
                if not self.prot[y, x]:
                    self.layout[y, x] = self.pal.air

    def draw_platform(
        self,
        y: int,
        x0: int,
        x1: int,
        thickness: int = 2,
        clear_above: int = 3,
        fill_to_bottom: bool = False,
        tile_top: int | None = None,
    ) -> None:
        if x0 > x1:
            x0, x1 = x1, x0
        x0 = max(1, x0)
        x1 = min(self.wb - 2, x1)
        if not (2 <= y < self.hb):
            return
        top = self.pal.solid_top if tile_top is None else tile_top
        for x in range(x0, x1 + 1):
            for dy in range(1, clear_above + 1):
                if y - dy >= 0:
                    self.set_tile(y - dy, x, self.pal.air)
            self.set_tile(y, x, top)
            if fill_to_bottom:
                for yy in range(y + 1, self.hb):
                    self.set_tile(yy, x, self.pal.solid_fill)
            else:
                for dy in range(1, thickness):
                    if y + dy < self.hb:
                        self.set_tile(y + dy, x, self.pal.solid_fill)

    def draw_oneway(self, y: int, x0: int, x1: int, direction: int = 1, clear_above: int = 2) -> None:
        if x0 > x1:
            x0, x1 = x1, x0
        x0 = max(1, x0)
        x1 = min(self.wb - 2, x1)
        if not (2 <= y < self.hb):
            return
        tile = self.pal.oneway_left if direction >= 0 else self.pal.oneway_right
        for x in range(x0, x1 + 1):
            for dy in range(1, clear_above + 1):
                if y - dy >= 0:
                    self.set_tile(y - dy, x, self.pal.air)
            self.set_tile(y, x, tile)

    def safe_y_bounds(self) -> tuple[int, int]:
        return 4, max(5, self.hb - 2)


# ---------------------------------------------------------------------------
# 8 Composable Platformer Segment Primitives (direction-agnostic: dir in {+1, -1})
# ---------------------------------------------------------------------------


def _clamp_x(canvas: CourseCanvas, x: int) -> int:
    return max(2, min(canvas.wb - 3, x))


def _seg_flat_gap_run(
    canvas: CourseCanvas,
    cx: int,
    cy: int,
    direction: int,
    max_advance: int,
    y_target: int,
    rng: np.random.Generator,
) -> tuple[int, int, bool]:
    """Primitive 1: Variable-width bottomless pit gaps (2..5 tiles) + varying lip heights (-2..+3)."""
    if max_advance < 9:
        return cx, cy, False
    ymin, ymax = canvas.safe_y_bounds()
    n_gaps = int(rng.integers(2, 5))
    x = cx
    y = cy
    placed = 0
    for _ in range(n_gaps):
        rem = max_advance - abs(x - cx)
        if rem < 7:
            break
        gap_w = int(rng.integers(2, min(6, rem - 3)))  # 2..5 tiles wide
        # Choose lip height delta in [-2..+3] (negative = higher, positive = lower)
        # Bias gently toward y_target while keeping real up/down variety.
        if y > y_target + 4:
            dy = int(rng.integers(-2, 2))
        elif y < y_target - 4:
            dy = int(rng.integers(-1, 4))
        else:
            dy = int(rng.integers(-2, 4))
        # Ensure 5-tile pits never also require a steep upward jump without a mid-stone.
        if gap_w >= 5 and dy < 0:
            dy = 0
        ny = int(np.clip(y + dy, ymin, ymax))

        # Carve pure bottomless void across the gap (jump headroom + all the way to hb-1).
        gx0 = x + direction
        gx1 = x + direction * gap_w
        canvas.clear_rect(max(0, min(y, ny) - 4), canvas.hb - 1, gx0, gx1)

        # Optional 1-tile mid-pit stepping stone on wide 5-tile gaps (~40%).
        if gap_w >= 5 and rng.random() < 0.40:
            mid_x = x + direction * (gap_w // 2 + 1)
            mid_y = int(np.clip((y + ny) // 2, ymin, ymax))
            canvas.draw_platform(mid_y, mid_x, mid_x, thickness=1, clear_above=3)

        # Build landing pad (3..5 tiles wide).
        pad_w = int(rng.integers(3, min(6, max(4, rem - gap_w + 1))))
        px0 = x + direction * (gap_w + 1)
        px1 = px0 + direction * (pad_w - 1)
        if not (2 <= px1 <= canvas.wb - 3):
            break
        canvas.draw_platform(ny, px0, px1, thickness=int(rng.integers(2, 4)), clear_above=4)
        x = px1
        y = ny
        placed += 1

    return x, y, placed > 0


def _seg_stepped_ascent(
    canvas: CourseCanvas,
    cx: int,
    cy: int,
    direction: int,
    max_advance: int,
    y_target: int,
    rng: np.random.Generator,
) -> tuple[int, int, bool]:
    """Primitive 2: Multi-tier jump-through slope/ledge staircase (`col=4/5`) climbing 4..10 tiles."""
    ymin, _ = canvas.safe_y_bounds()
    avail_rise = cy - ymin
    if avail_rise < 4 or max_advance < 8:
        return cx, cy, False

    max_tiers = min(5, avail_rise // 2, max_advance // 3)
    if max_tiers < 2:
        return cx, cy, False
    n_tiers = int(rng.integers(2, max_tiers + 1))  # 2..5 tiers -> 4..10 tiles rise!

    x = cx
    y = cy
    # Solid approach pad under base of staircase
    canvas.draw_platform(y, x, _clamp_x(canvas, x + direction * 2), thickness=2, clear_above=4)
    x = _clamp_x(canvas, x + direction * 2)

    for t in range(n_tiers):
        rise = 2
        ny = max(ymin, y - rise)
        step_dx = int(rng.integers(2, 4))
        ledge_w = int(rng.integers(3, 5))
        lx0 = x + direction * (step_dx - 1)
        lx1 = lx0 + direction * (ledge_w - 1)
        if not (2 <= lx1 <= canvas.wb - 3):
            break
        # Alternate verified jump-through col=4/5 ledges with top solid landing.
        if t < n_tiers - 1:
            use_dir = direction if (t % 2 == 0) else -direction
            canvas.draw_oneway(ny, lx0, lx1, direction=use_dir, clear_above=3)
        else:
            canvas.draw_platform(ny, lx0, lx1, thickness=2, clear_above=4)
        x = lx1
        y = ny

    return x, y, (cy - y) >= 4


def _seg_crawl_gauntlet(
    canvas: CourseCanvas,
    cx: int,
    cy: int,
    direction: int,
    max_advance: int,
    y_target: int,
    rng: np.random.Generator,
) -> tuple[int, int, bool]:
    """Primitive 3: 1-tile-tall solid ceilings requiring DOWN+RIGHT/LEFT crawling + short hops."""
    if max_advance < 10 or cy < 5:
        return cx, cy, False
    ymin, ymax = canvas.safe_y_bounds()
    x = cx
    y = cy
    n_tunnels = 2 if max_advance >= 20 and rng.random() < 0.7 else 1
    placed = 0

    for idx in range(n_tunnels):
        rem = max_advance - abs(x - cx)
        if rem < 8:
            break
        t_len = int(rng.integers(4, min(8, rem - 3)))
        # Standing entry pad (2 tiles)
        ex0 = x + direction
        ex1 = x + direction * 2
        if not (2 <= ex1 <= canvas.wb - 3):
            break
        canvas.draw_platform(y, ex0, ex1, thickness=2, clear_above=4)

        # Crawl corridor: floor at y, 1-tile open air at y-1, 2-tile-thick solid ceiling at y-2..y-3
        tx0 = ex1 + direction
        tx1 = tx0 + direction * (t_len - 1)
        if not (2 <= tx1 <= canvas.wb - 3):
            break
        canvas.draw_platform(y, tx0, tx1, thickness=2, clear_above=1)
        ceil_lo, ceil_hi = (tx0, tx1) if tx0 <= tx1 else (tx1, tx0)
        for xx in range(ceil_lo, ceil_hi + 1):
            canvas.set_tile(y - 1, xx, canvas.pal.air)
            canvas.set_tile(y - 2, xx, canvas.pal.solid_fill)
            if y - 3 >= 1:
                canvas.set_tile(y - 3, xx, canvas.pal.solid_top)
            if y - 4 >= 0:
                canvas.set_tile(y - 4, xx, canvas.pal.air)

        # Standing exit pad (2 tiles)
        ox0 = tx1 + direction
        ox1 = ox0 + direction
        if not (2 <= ox1 <= canvas.wb - 3):
            x = tx1
            placed += 1
            break
        canvas.draw_platform(y, ox0, ox1, thickness=2, clear_above=4)
        x = ox1
        placed += 1

        # Interleave a short hop (2-tile gap or 1-tile spike + step) before second crawl tunnel.
        if idx + 1 < n_tunnels and (max_advance - abs(x - cx)) >= 10:
            hop_w = 2
            hx0 = x + direction
            hx1 = x + direction * hop_w
            ny = int(np.clip(y + int(rng.integers(-1, 2)), max(5, ymin), ymax))
            if rng.random() < 0.5:
                canvas.clear_rect(max(0, min(y, ny) - 4), canvas.hb - 1, hx0, hx1)
            else:
                lo_h, hi_h = (hx0, hx1) if hx0 <= hx1 else (hx1, hx0)
                for xx in range(lo_h, hi_h + 1):
                    canvas.set_tile(y, xx, canvas.pal.hazard)
                    canvas.set_tile(y - 1, xx, canvas.pal.air)
                    canvas.set_tile(y - 2, xx, canvas.pal.air)
                    if y + 1 < canvas.hb:
                        canvas.set_tile(y + 1, xx, canvas.pal.solid_fill)
            x = hx1
            y = ny

    return x, y, placed > 0


def _seg_spike_precision(
    canvas: CourseCanvas,
    cx: int,
    cy: int,
    direction: int,
    max_advance: int,
    y_target: int,
    rng: np.random.Generator,
) -> tuple[int, int, bool]:
    """Primitive 4: Narrow 2..3-tile landing pads flanked by real `col=7` spikes/hazards."""
    if max_advance < 10:
        return cx, cy, False
    ymin, ymax = canvas.safe_y_bounds()
    n_pads = int(rng.integers(2, 5))
    x = cx
    y = cy
    placed = 0

    for _ in range(n_pads):
        rem = max_advance - abs(x - cx)
        if rem < 5:
            break
        spike_w = int(rng.integers(1, 3))  # 1..2 tile col=7 spike bed
        pad_w = int(rng.integers(2, 4))    # narrow 2..3 tile landing pad
        ny = int(np.clip(y + int(rng.integers(-1, 2)), ymin, ymax))

        sx0 = x + direction
        sx1 = x + direction * spike_w
        px0 = sx1 + direction
        px1 = px0 + direction * (pad_w - 1)
        if not (2 <= px1 <= canvas.wb - 3):
            break

        # Draw col=7 spike bed backed by solid fill (so Kid cannot clip under it; must hop over).
        s_lo, s_hi = (sx0, sx1) if sx0 <= sx1 else (sx1, sx0)
        sy = max(y, ny)
        for xx in range(s_lo, s_hi + 1):
            for dy in range(1, 5):
                if sy - dy >= 0:
                    canvas.set_tile(sy - dy, xx, canvas.pal.air)
            canvas.set_tile(sy, xx, canvas.pal.hazard)
            if sy + 1 < canvas.hb:
                canvas.set_tile(sy + 1, xx, canvas.pal.solid_fill)
            if sy - 3 >= 1 and rng.random() < 0.35:
                canvas.set_tile(sy - 3, xx, canvas.pal.prize)

        # Narrow safe solid landing pad
        canvas.draw_platform(ny, px0, px1, thickness=2, clear_above=4)
        x = px1
        y = ny
        placed += 1

    return x, y, placed > 0


def _seg_breakable_fortress(
    canvas: CourseCanvas,
    cx: int,
    cy: int,
    direction: int,
    max_advance: int,
    y_target: int,
    rng: np.random.Generator,
) -> tuple[int, int, bool]:
    """Primitive 5: Solid fortress walls with breakable/prize doorways (`blk=1..5`) + over-climb ledges."""
    if max_advance < 10 or cy < 6:
        return cx, cy, False
    x = cx
    y = cy
    n_walls = 2 if max_advance >= 18 and rng.random() < 0.65 else 1
    placed = 0

    for _ in range(n_walls):
        rem = max_advance - abs(x - cx)
        if rem < 9:
            break
        # Solid courtyard floor of width 9 tiles
        fx0 = x + direction
        fx1 = x + direction * 9
        if not (2 <= fx1 <= canvas.wb - 3):
            break
        canvas.draw_platform(y, fx0, fx1, thickness=2, clear_above=6)

        # Fortress wall at offset +5 (height 4..5 tiles)
        wx = x + direction * 5
        wall_h = min(5, max(3, y - 3))
        door_h = 2 if rng.random() < 0.65 else 3
        for dy in range(1, wall_h + 1):
            if dy <= door_h:
                tile = canvas.pal.prize if (dy == door_h and rng.random() < 0.55) else canvas.pal.breakable
            else:
                tile = canvas.pal.solid_top if dy == wall_h else canvas.pal.solid_fill
            canvas.set_tile(y - dy, wx, tile)
        # Open air above fortress battlement so jumping over is also clean!
        for dx in (-2, -1, 0, 1, 2):
            for dy in range(wall_h + 1, wall_h + 3):
                if y - dy >= 1:
                    canvas.set_tile(y - dy, wx + dx, canvas.pal.air)

        # Approach & exit one-way step ledges on both sides of the fortress wall
        step_y = max(3, y - 2)
        canvas.draw_oneway(step_y, wx - direction * 3, wx - direction * 2, direction=direction, clear_above=2)
        canvas.draw_oneway(step_y, wx + direction * 2, wx + direction * 3, direction=-direction, clear_above=2)
        # Optional prize block canopy inside courtyard
        if y - 3 >= 2:
            canvas.set_tile(y - 3, x + direction * 2, canvas.pal.prize)

        x = fx1
        placed += 1

    return x, y, placed > 0


def _seg_drop_shaft(
    canvas: CourseCanvas,
    cx: int,
    cy: int,
    direction: int,
    max_advance: int,
    y_target: int,
    rng: np.random.Generator,
) -> tuple[int, int, bool]:
    """Primitive 6: Safe controlled vertical descent with alternating catch ledges above hazards."""
    _, ymax = canvas.safe_y_bounds()
    avail_drop = ymax - cy
    if avail_drop < 6 or max_advance < 8:
        return cx, cy, False

    drop_h = int(rng.integers(6, min(17, avail_drop + 1)))
    shaft_w = int(rng.integers(5, 7))  # 5..6 tiles interior width
    nx_inner_start = cx + direction
    nx_inner_end = cx + direction * shaft_w
    nx_exit = nx_inner_end + direction * 2
    if not (2 <= nx_exit <= canvas.wb - 3):
        return cx, cy, False

    ny = cy + drop_h
    sx_lo = min(nx_inner_start, nx_inner_end)
    sx_hi = max(nx_inner_start, nx_inner_end)

    # Clear shaft interior cleanly
    canvas.clear_rect(max(1, cy - 3), ny + 1, sx_lo, sx_hi)

    # Enclose left & right shaft walls (leaving entry opening at top and exit opening at bottom)
    entry_wall_x = cx if direction > 0 else cx
    far_wall_x = nx_inner_end + direction
    for yy in range(cy + 1, ny + 1):
        canvas.set_tile(yy, entry_wall_x, canvas.pal.solid_fill)
    for yy in range(max(1, cy - 2), ny - 3):
        canvas.set_tile(yy, far_wall_x, canvas.pal.solid_fill)

    # Alternating catch ledges every 3..4 rows inside the shaft
    side = 0
    ly = cy + 3
    while ly <= ny - 3:
        if side % 2 == 0:
            lx0, lx1 = sx_lo, min(sx_hi - 2, sx_lo + 2)
        else:
            lx0, lx1 = max(sx_lo + 2, sx_hi - 2), sx_hi
        if lx0 <= lx1:
            canvas.draw_oneway(ly, lx0, lx1, direction=(1 if side % 2 == 0 else -1), clear_above=2)
        ly += int(rng.integers(3, 5))
        side += 1

    # Bottom floor: safe exit pad on far side + 2-tile col=7 hazard pocket on dead-end entry side!
    canvas.draw_platform(ny, sx_lo, sx_hi, thickness=2, clear_above=3)
    if direction > 0:
        haz_xs = (sx_lo, sx_lo + 1)
    else:
        haz_xs = (sx_hi - 1, sx_hi)
    for hx in haz_xs:
        canvas.set_tile(ny, hx, canvas.pal.hazard)
        if ny + 1 < canvas.hb:
            canvas.set_tile(ny + 1, hx, canvas.pal.solid_fill)

    # Clean bottom exit landing pad outside far wall
    canvas.draw_platform(ny, far_wall_x, nx_exit, thickness=2, clear_above=3)
    return nx_exit, ny, True


def _seg_sky_islands(
    canvas: CourseCanvas,
    cx: int,
    cy: int,
    direction: int,
    max_advance: int,
    y_target: int,
    rng: np.random.Generator,
) -> tuple[int, int, bool]:
    """Primitive 7: Floating island chains over open void (sprint-jumps + pit avoidance)."""
    if max_advance < 12:
        return cx, cy, False
    ymin, ymax = canvas.safe_y_bounds()
    n_islands = int(rng.integers(3, 7))
    x = cx
    y = cy
    placed = 0

    for _ in range(n_islands):
        rem = max_advance - abs(x - cx)
        if rem < 5:
            break
        gap_w = int(rng.integers(2, min(6, rem - 2)))  # 2..5 tiles over open void
        isl_w = int(rng.integers(2, min(5, max(3, rem - gap_w + 1))))  # 2..4 tile floating island
        if gap_w >= 4:
            dy = int(rng.integers(0, 3)) if y < ymax - 2 else int(rng.integers(-1, 2))
        else:
            dy = int(rng.integers(-2, 3))
        ny = int(np.clip(y + dy, ymin, ymax))

        gx0 = x + direction
        gx1 = x + direction * gap_w
        ix0 = gx1 + direction
        ix1 = ix0 + direction * (isl_w - 1)
        if not (2 <= ix1 <= canvas.wb - 3):
            break

        # Wipe void completely underneath both gap AND floating island!
        canvas.clear_rect(max(0, min(y, ny) - 4), canvas.hb - 1, gx0, ix1)
        # Thin 1-or-2-tile floating island suspended over open void
        canvas.draw_platform(ny, ix0, ix1, thickness=int(rng.integers(1, 3)), clear_above=4)
        x = ix1
        y = ny
        placed += 1

    return x, y, placed >= 2


def _seg_switchback_climb(
    canvas: CourseCanvas,
    cx: int,
    cy: int,
    direction: int,
    max_advance: int,
    y_target: int,
    rng: np.random.Generator,
) -> tuple[int, int, bool]:
    """Primitive 8: Zig-zag left-then-right vertical climb forcing bidirectional traversal."""
    ymin, _ = canvas.safe_y_bounds()
    avail_rise = cy - ymin
    if avail_rise < 8 or canvas.wb < 24:
        return cx, cy, False

    leg_rise = 4
    max_legs = min(4, avail_rise // leg_rise)
    if max_legs < 2:
        return cx, cy, False
    n_legs = int(rng.integers(2, max_legs + 1))

    # Choose horizontal span for the switchback chamber safely inside canvas bounds
    span_w = int(rng.integers(8, min(14, max(9, max_advance))))
    if direction > 0:
        x_left = max(3, cx - 1)
        x_right = min(canvas.wb - 4, x_left + span_w)
    else:
        x_right = min(canvas.wb - 4, cx + 1)
        x_left = max(3, x_right - span_w)
    if x_right - x_left < 7:
        return cx, cy, False

    # Clear the switchback chamber interior so earlier geometry never blocks headroom
    top_y = cy - n_legs * leg_rise
    canvas.clear_rect(max(1, top_y - 3), cy - 1, x_left, x_right)
    # Connect entry cursor onto the bottom floor of the chamber
    canvas.draw_platform(cy, min(cx, x_left), max(cx, x_right), thickness=2, clear_above=3)

    cur_dir = direction
    cur_y = cy
    cur_x = x_right if cur_dir > 0 else x_left

    for leg in range(n_legs):
        next_y = max(ymin, cur_y - leg_rise)
        mid_y = cur_y - 2

        # Turnaround jump-through step at the end of the current leg
        if cur_dir > 0:
            canvas.draw_oneway(mid_y, x_right - 2, x_right, direction=1, clear_above=2)
            # Upper return deck running LEFTWARD (x_right - 2 -> x_left)
            canvas.draw_platform(next_y, x_left, x_right - 3, thickness=1, clear_above=3)
            # Optional mini spike or breakable block on the leftward return deck!
            mid_x = (x_left + x_right - 3) // 2
            if x_right - x_left >= 9 and rng.random() < 0.55:
                if rng.random() < 0.5:
                    canvas.set_tile(next_y, mid_x, canvas.pal.hazard)
                    if next_y + 1 < canvas.hb:
                        canvas.set_tile(next_y + 1, mid_x, canvas.pal.solid_fill)
                else:
                    canvas.set_tile(next_y - 1, mid_x, canvas.pal.breakable)
                    canvas.set_tile(next_y - 2, mid_x, canvas.pal.prize)
            cur_x = x_left
        else:
            canvas.draw_oneway(mid_y, x_left, x_left + 2, direction=-1, clear_above=2)
            # Upper return deck running RIGHTWARD (x_left + 3 -> x_right)
            canvas.draw_platform(next_y, x_left + 3, x_right, thickness=1, clear_above=3)
            mid_x = (x_left + 3 + x_right) // 2
            if x_right - x_left >= 9 and rng.random() < 0.55:
                if rng.random() < 0.5:
                    canvas.set_tile(next_y, mid_x, canvas.pal.hazard)
                    if next_y + 1 < canvas.hb:
                        canvas.set_tile(next_y + 1, mid_x, canvas.pal.solid_fill)
                else:
                    canvas.set_tile(next_y - 1, mid_x, canvas.pal.breakable)
                    canvas.set_tile(next_y - 2, mid_x, canvas.pal.prize)
            cur_x = x_right

        cur_y = next_y
        cur_dir = -cur_dir

    # Exit ledge extending cleanly in the requested outer `direction`
    exit_x = x_right if direction > 0 else x_left
    canvas.draw_platform(cur_y, min(cur_x, exit_x), max(cur_x, exit_x), thickness=2, clear_above=3)
    return exit_x, cur_y, True


SEGMENT_FUNCS = {
    "flat_gap_run": _seg_flat_gap_run,
    "stepped_ascent": _seg_stepped_ascent,
    "crawl_gauntlet": _seg_crawl_gauntlet,
    "spike_precision": _seg_spike_precision,
    "breakable_fortress": _seg_breakable_fortress,
    "drop_shaft": _seg_drop_shaft,
    "sky_islands": _seg_sky_islands,
    "switchback_climb": _seg_switchback_climb,
}


# ---------------------------------------------------------------------------
# Course Router & Connector (supports horizontal, vertical climb, and loop-back)
# ---------------------------------------------------------------------------


def _connect_to_target(
    canvas: CourseCanvas,
    cx: int,
    cy: int,
    tx: int,
    ty: int,
) -> tuple[int, int]:
    """Build a guaranteed physically traversable bridge/staircase from `(cx, cy)` to `(tx, ty)`."""
    x = cx
    y = cy
    ymin, ymax = canvas.safe_y_bounds()
    ty = int(np.clip(ty, ymin - 1, canvas.hb - 1))

    # Guard against infinite loops
    for _ in range(canvas.wb + canvas.hb + 32):
        dx = tx - x
        dy = ty - y
        if abs(dx) <= 2 and abs(dy) <= 1:
            canvas.draw_platform(ty, min(x, tx), max(x, tx), thickness=2, clear_above=3)
            return tx, ty

        step_dir = 1 if dx >= 0 else -1

        # If we need to climb significantly (y > ty + 2)
        if y > ty + 2:
            ny = max(ty, y - 2)
            # If horizontally close to target, zig-zag safely within local bounds
            if abs(dx) <= 4:
                alt_dir = 1 if x < canvas.wb - 8 else -1
                lx0 = x + alt_dir
                lx1 = _clamp_x(canvas, lx0 + alt_dir * 3)
                canvas.draw_oneway(ny, lx0, lx1, direction=alt_dir, clear_above=3)
                x = lx1
                y = ny
            else:
                nx = _clamp_x(canvas, x + step_dir * 3)
                canvas.draw_oneway(ny, x + step_dir, nx, direction=step_dir, clear_above=3)
                x = nx
                y = ny
        # If we need to drop significantly (y < ty - 3)
        elif y < ty - 3:
            ny = min(ty, y + 3)
            nx = _clamp_x(canvas, x + step_dir * min(3, max(1, abs(dx))))
            canvas.draw_platform(ny, min(x, nx), max(x, nx), thickness=1, clear_above=4)
            x = nx
            y = ny
        else:
            # Nearly level: bridge smoothly in steps of up to 4 tiles
            ny = y + int(np.sign(ty - y)) if y != ty else y
            nx = tx if abs(dx) <= 4 else _clamp_x(canvas, x + step_dir * 4)
            canvas.draw_platform(ny, min(x, nx), max(x, nx), thickness=2, clear_above=3)
            x = nx
            y = ny

    canvas.draw_platform(ty, min(x, tx), max(x, tx), thickness=2, clear_above=3)
    return tx, ty


def _choose_candidate_order(
    archetype: str,
    cur_y: int,
    target_y: int,
    hb: int,
    rng: np.random.Generator,
) -> list[str]:
    """Return weighted priority order of segment primitives given theme & local elevation."""
    weights: dict[str, float] = {p: 1.0 for p in SEGMENT_PRIMITIVES}
    if archetype in weights:
        weights[archetype] = 5.5

    # Elevation-aware bias so climbs/drops happen naturally where room exists
    if hb < 22:
        weights["drop_shaft"] *= 0.1
        weights["switchback_climb"] *= 0.1
        weights["stepped_ascent"] *= 0.5
    else:
        if cur_y < 10:
            weights["stepped_ascent"] *= 0.2
            weights["switchback_climb"] *= 0.2
            weights["drop_shaft"] *= 2.5
        if cur_y > hb - 10:
            weights["drop_shaft"] *= 0.2
            weights["stepped_ascent"] *= 2.2
            weights["switchback_climb"] *= 2.2
        if cur_y > target_y + 8:
            weights["stepped_ascent"] *= 1.8
            weights["switchback_climb"] *= 2.0
        elif cur_y < target_y - 8:
            weights["drop_shaft"] *= 2.0

    names = list(SEGMENT_PRIMITIVES)
    probs = np.array([weights[n] for n in names], dtype=np.float64)
    probs /= probs.sum()
    return rng.choice(names, size=len(names), replace=False, p=probs).tolist()


def _synthesize_leg(
    canvas: CourseCanvas,
    cx: int,
    cy: int,
    tx: int,
    ty: int,
    archetype: str,
    rng: np.random.Generator,
    used_segments: list[str],
    force_signature: bool = True,
) -> tuple[int, int]:
    """Synthesize a multi-segment horizontal leg from `(cx, cy)` toward `(tx, ty)`."""
    direction = 1 if tx >= cx else -1
    x, y = cx, cy
    sig_placed = (archetype == "mixed_gauntlet") or (not force_signature)

    max_segs = max(4, min(14, abs(tx - cx) // 12 + 3))
    for seg_i in range(max_segs):
        rem = direction * (tx - x)
        if rem <= 8:
            break
        budget = min(rem - 5, int(rng.integers(14, 30)))
        if budget < 8:
            break

        order = _choose_candidate_order(archetype, y, ty, canvas.hb, rng)
        if not sig_placed and archetype in SEGMENT_FUNCS and seg_i in (0, 1):
            order = [archetype] + [n for n in order if n != archetype]

        progressed = False
        for seg_name in order:
            nx, ny, ok = SEGMENT_FUNCS[seg_name](canvas, x, y, direction, budget, ty, rng)
            if ok:
                used_segments.append(seg_name)
                if seg_name == archetype:
                    sig_placed = True
                # Add a 2-tile rest/transition connector tile so consecutive segments never collide
                pad_end = _clamp_x(canvas, nx + direction * 2)
                if direction * (tx - pad_end) >= 3:
                    canvas.draw_platform(ny, nx, pad_end, thickness=2, clear_above=4)
                    nx = pad_end
                x, y = nx, ny
                progressed = True
                break
        if not progressed:
            step = min(rem - 4, 8)
            nx = _clamp_x(canvas, x + direction * step)
            canvas.draw_platform(y, x, nx, thickness=2, clear_above=4)
            x = nx

    return _connect_to_target(canvas, x, y, tx, ty)


def synthesize_course_layout(
    donor: SynthDonorShell,
    archetype: str,
    rng: np.random.Generator,
) -> tuple[np.ndarray, list[str]]:
    """Wipe `donor` to open air and synthesize a complete from-scratch platformer course."""
    canvas = CourseCanvas(donor)
    used_segments: list[str] = []

    kx, fx = donor.kx, donor.fx
    y_spawn, y_flag = canvas.y_spawn, canvas.y_flag
    dx_total = fx - kx
    dy_total = y_flag - y_spawn

    # Start cursor at the leading edge of the spawn platform
    init_dir = 1 if dx_total >= 0 else -1
    cx = _clamp_x(canvas, kx + init_dir * 3)
    cy = y_spawn

    # Case 1: Loop-back / Same-X stages (e.g. 0x0A Wind City: kid=(2,39) -> flag=(3,50))
    if abs(dx_total) < 20 and abs(dy_total) < 24:
        out_dir = 1 if kx < canvas.wb // 2 else -1
        turn_dist = int(rng.integers(max(30, canvas.wb // 3), min(canvas.wb - 14, int(canvas.wb * 0.78))))
        turn_x = _clamp_x(canvas, kx + out_dir * turn_dist)
        ymin, ymax = canvas.safe_y_bounds()
        y_mid = int(np.clip(y_spawn + int(rng.integers(-10, 6)), ymin + 4, ymax - 8))
        cx = _clamp_x(canvas, kx + out_dir * 3)
        # Outbound leg
        cx, cy = _synthesize_leg(canvas, cx, cy, turn_x, y_mid, archetype, rng, used_segments, force_signature=True)
        # Vertical transition (drop_shaft or switchback_climb) at the turnaround!
        if cy < y_flag - 6:
            nx, ny, ok = _seg_drop_shaft(canvas, cx, cy, -out_dir, 14, y_flag, rng)
            if ok:
                used_segments.append("drop_shaft")
                cx, cy = nx, ny
            else:
                cx, cy = _connect_to_target(canvas, cx, cy, cx, y_flag)
        elif cy > y_flag + 8:
            nx, ny, ok = _seg_switchback_climb(canvas, cx, cy, -out_dir, 14, y_flag, rng)
            if ok:
                used_segments.append("switchback_climb")
                cx, cy = nx, ny
            else:
                cx, cy = _connect_to_target(canvas, cx, cy, cx, y_flag)
        # Return leg in the OPPOSITE horizontal direction back to the exit flag!
        target_fx = _clamp_x(canvas, fx + out_dir * 3)
        cx, cy = _synthesize_leg(
            canvas, cx, cy, target_fx, y_flag, archetype, rng, used_segments, force_signature=False
        )
        _connect_to_target(canvas, cx, cy, fx, y_flag)

    # Case 2: Tall vertical climb stages (e.g. 0x24 Wind Castles 1, 0x19 Madmaze Mountain)
    elif dy_total <= -26:
        # Build 2 to 4 sweeping horizontal tiers climbing upward in alternating L/R directions
        n_tiers = 3 if abs(dy_total) >= 44 else 2
        tier_ys = np.linspace(y_spawn, y_flag, n_tiers + 1).astype(int).tolist()
        cur_dir = 1 if kx < canvas.wb // 2 else -1
        cx = _clamp_x(canvas, kx + cur_dir * 3)
        for ti in range(n_tiers):
            next_ty = int(tier_ys[ti + 1])
            if ti == n_tiers - 1:
                leg_tx = _clamp_x(canvas, fx - cur_dir * 3)
            else:
                lo_edge = max(8, int(canvas.wb * 0.14))
                hi_edge = min(canvas.wb - 9, int(canvas.wb * 0.86))
                leg_tx = int(rng.integers(max(cx + 18, canvas.wb // 2), hi_edge + 1)) if cur_dir > 0 else int(
                    rng.integers(lo_edge, min(cx - 18, canvas.wb // 2) + 1)
                )
                leg_tx = _clamp_x(canvas, leg_tx)
            # Horizontal traversal leg with signature primitives
            cx, cy = _synthesize_leg(
                canvas, cx, cy, leg_tx, max(next_ty + 4, cy - 6), archetype, rng, used_segments, force_signature=(ti == 0)
            )
            # Climb up to next tier using switchback_climb or stepped_ascent
            if cy > next_ty + 3:
                if (archetype == "switchback_climb" or rng.random() < 0.65) and (cy - next_ty) >= 8:
                    nx, ny, ok = _seg_switchback_climb(canvas, cx, cy, cur_dir, 14, next_ty, rng)
                    if ok:
                        used_segments.append("switchback_climb")
                        cx, cy = nx, ny
                if cy > next_ty + 3:
                    cx, cy = _connect_to_target(canvas, cx, cy, cx, next_ty)
            cur_dir = -cur_dir
        _connect_to_target(canvas, cx, cy, fx, y_flag)

    # Case 3: Standard wide / wide+tall horizontal courses (left->right OR right->left like 0x29)
    else:
        # On tall wide stages (hb >= 52 and |dx| >= 60), occasionally inject an S-curve upper/lower detour!
        use_s_curve = (
            canvas.hb >= 52
            and abs(dx_total) >= 60
            and archetype in ("switchback_climb", "drop_shaft", "mixed_gauntlet")
            and rng.random() < 0.45
        )
        if use_s_curve:
            mid_x = int(kx + dx_total * float(rng.uniform(0.42, 0.58)))
            ymin, ymax = canvas.safe_y_bounds()
            mid_y = int(np.clip((y_spawn + y_flag) // 2 + int(rng.integers(-12, 13)), ymin + 6, ymax - 8))
            cx, cy = _synthesize_leg(canvas, cx, cy, mid_x, mid_y, archetype, rng, used_segments, force_signature=True)
            # Explicit vertical pivot at midpoint
            if archetype == "drop_shaft" and ymax - cy >= 8:
                nx, ny, ok = _seg_drop_shaft(canvas, cx, cy, init_dir, 14, y_flag, rng)
                if ok:
                    used_segments.append("drop_shaft")
                    cx, cy = nx, ny
            elif archetype == "switchback_climb" and cy - ymin >= 10:
                nx, ny, ok = _seg_switchback_climb(canvas, cx, cy, init_dir, 14, ymin + 4, rng)
                if ok:
                    used_segments.append("switchback_climb")
                    cx, cy = nx, ny
            target_fx = _clamp_x(canvas, fx - init_dir * 3)
            cx, cy = _synthesize_leg(
                canvas, cx, cy, target_fx, y_flag, archetype, rng, used_segments, force_signature=False
            )
            _connect_to_target(canvas, cx, cy, fx, y_flag)
        else:
            target_fx = _clamp_x(canvas, fx - init_dir * 3)
            cx, cy = _synthesize_leg(
                canvas, cx, cy, target_fx, y_flag, archetype, rng, used_segments, force_signature=True
            )
            _connect_to_target(canvas, cx, cy, fx, y_flag)

    # Re-stamp clean spawn and flag pads on top so nothing accidentally blocks spawn or exit flag!
    canvas._build_safe_anchors()
    return canvas.layout, used_segments


# ---------------------------------------------------------------------------
# Main Synthetic Course Generator & Pool Builder
# ---------------------------------------------------------------------------


class SyntheticCourseGenerator:
    """From-scratch synthetic 68k WRAM course generator (strictly `split="train"` donor shells)."""

    def __init__(
        self,
        bench_dir: str | Path = "archives/generalist_bench",
        donor_hex_ids: tuple[str, ...] = DEFAULT_DONOR_HEX_IDS,
        seed: int = 2026,
    ) -> None:
        self.bench_dir = Path(bench_dir)
        self.donor_hex_ids = donor_hex_ids
        self.seed = int(seed)
        self.rng = np.random.default_rng(self.seed)
        self.donors: list[SynthDonorShell] = self._load_train_donors()
        if not self.donors:
            raise RuntimeError(f"No train donor shells loaded from {self.bench_dir}")

    def _load_train_donors(self) -> list[SynthDonorShell]:
        manifest_path = self.bench_dir / "manifest.json"
        manifest = json.loads(manifest_path.read_text())
        # ZERO LEAKAGE: strictly read ONLY manifest["train"] and never open any unseen_* file!
        wanted = set(self.donor_hex_ids)
        donors: list[SynthDonorShell] = []
        for item in manifest["train"]:
            state_file = str(item["state_file"])
            if state_file.startswith("unseen_") or "unseen" in state_file:
                raise AssertionError(f"ZERO LEAKAGE VIOLATION: refused to open {state_file}")
            hid = str(item["hex_id"])
            if wanted and hid not in wanted:
                continue
            raw = zlib.decompress((self.bench_dir / state_file).read_bytes())
            ram = extract_wram_view(raw)
            st = read_state(ram)
            wb = u16(ram, ADDR_LEVEL_WIDTH_BLK)
            hb = u16(ram, ADDR_LEVEL_HEIGHT_BLK)
            layout = read_layout_from_ram(ram, wb, hb)
            palette = _extract_palette(layout)
            kx = min(wb - 1, max(0, st.kid_x // 16))
            ky = min(hb - 1, max(0, st.kid_y // 16))
            fx = min(wb - 1, max(0, st.flag_x // 16))
            fy = min(hb - 1, max(0, st.flag_y // 16))
            donors.append(
                SynthDonorShell(
                    level_id=int(item["level_id"]),
                    hex_id=hid,
                    name=str(item["name"]),
                    tier=str(item.get("tier", "easy")),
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
                    donor_start_bfs=int(item.get("start_bfs", 0)),
                    base_layout=layout,
                    palette=palette,
                )
            )
        # Keep deterministic ordering matching DEFAULT_DONOR_HEX_IDS
        order_map = {h: i for i, h in enumerate(self.donor_hex_ids)}
        donors.sort(key=lambda d: order_map.get(d.hex_id, 999))
        return donors

    def synthesize_one(
        self,
        archetype: str,
        donor_idx: int | None = None,
        seed: int | None = None,
        env: Any | None = None,
        proc_id: int = 0,
        min_changed_tiles: int = 200,
        verify_emu_frames: int = 8,
    ) -> SynthesizedCourse | None:
        """Synthesize and strictly verify one from-scratch 68k WRAM platformer course."""
        if archetype not in COURSE_ARCHETYPES:
            raise ValueError(f"Unknown archetype {archetype!r}; expected one of {COURSE_ARCHETYPES}")

        lvl_seed = int(self.rng.integers(0, 2**31 - 1)) if seed is None else int(seed)
        lvl_rng = np.random.default_rng(lvl_seed)

        if donor_idx is None:
            donor_idx = int(lvl_rng.integers(0, len(self.donors)))
        donor = self.donors[donor_idx]

        new_layout, segments = synthesize_course_layout(donor, archetype, lvl_rng)
        if not segments:
            return None
        # For focused primitive archetypes, enforce that the signature primitive actually materialized!
        if archetype in SEGMENT_PRIMITIVES and archetype not in segments:
            return None

        ys, xs, vals = diff_layouts(donor.base_layout, new_layout)
        if len(vals) < min_changed_tiles:
            return None

        patched_state = write_layout_to_state(donor.state_bytes, new_layout)
        ram = extract_wram_view(patched_state)
        st0 = read_state(ram)

        # Gate 1: Gravity-aware platformer BFS (30 <= start_bfs < 1200 -> zero wall crossings!)
        bfs_res = compute_gravity_bfs_and_void(ram, st0)
        if bfs_res is None:
            return None
        dist, void_mask, wb, hb = bfs_res
        kx = min(wb - 1, max(0, st0.kid_x // 16))
        ky = min(hb - 1, max(0, st0.kid_y // 16))
        start_bfs = int(dist[ky, kx])
        if not (MIN_SYNTH_BFS <= start_bfs <= MAX_SYNTH_BFS):
            return None

        # Gate 2: Live 8-frame Genesis Plus GX NOOP stability verification
        if env is not None and verify_emu_frames > 0:
            noop = np.zeros(12, dtype=np.int8)
            try:
                env.em.set_state(patched_state)
                for _ in range(verify_emu_frames):
                    env.step(noop)
                st_after = read_state(env.get_ram())
            except Exception:
                return None
            if not (st_after.kid_alive and st_after.in_game and st_after.hp > 0):
                return None
            if st_after.level_id != donor.level_id:
                return None
            if st_after.kid_y - st0.kid_y > 24:
                return None

        h = hashlib.blake2b(digest_size=12)
        h.update(donor.hex_id.encode("ascii"))
        h.update(new_layout.tobytes())
        layout_hash = h.hexdigest()

        return SynthesizedCourse(
            proc_id=proc_id,
            donor_idx=donor_idx,
            donor_level_id=donor.level_id,
            donor_hex_id=donor.hex_id,
            donor_name=donor.name,
            donor_tier=donor.tier,
            archetype=archetype,
            segments=segments,
            seed=lvl_seed,
            wb=wb,
            hb=hb,
            kid_x=st0.kid_x,
            kid_y=st0.kid_y,
            flag_x=st0.flag_x,
            flag_y=st0.flag_y,
            donor_start_bfs=donor.donor_start_bfs,
            start_bfs=start_bfs,
            patch_ys=ys,
            patch_xs=xs,
            patch_vals=vals,
            layout_hash=layout_hash,
            dist=dist,
            void_mask=void_mask,
            state_bytes=patched_state,
        )

    def _eligible_donor_indices(self, archetype: str) -> list[int]:
        """Return donor indices compatible with `archetype` (e.g. tall enough for vertical shafts)."""
        if archetype in ("drop_shaft", "switchback_climb"):
            elig = [i for i, d in enumerate(self.donors) if d.hb >= 24]
            if elig:
                return elig
        return list(range(len(self.donors)))

    def generate_pool(
        self,
        n_levels: int = 1000,
        out_dir: str | Path = "archives/synth_wram_pool",
        verify_emu_frames: int = 8,
        max_attempt_factor: int = 12,
        verbose: bool = True,
    ) -> dict[str, Any]:
        """Generate, strictly verify, and pack a pool of `n_levels` from-scratch WRAM courses.

        Saves the exact `patches.npz` + `bfs_cache.npz` + `manifest.json` schema loaded directly
        by `ProcWramPool` and `GeneralistV3KidEnv(split="train", proc_pool_dir=out_dir)`.
        """
        t0 = time.perf_counter()
        out_path = Path(out_dir)
        out_path.mkdir(parents=True, exist_ok=True)

        env = retro.make("KidChameleon-Genesis-v0", state="BlueLakeWoods1", render_mode=None)
        env.reset()

        # Allocate 10% per each of the 8 focused grammar archetypes + 20% mixed_gauntlet
        per_prim = int(n_levels * 0.10)
        targets: dict[str, int] = {p: per_prim for p in SEGMENT_PRIMITIVES}
        targets["mixed_gauntlet"] = n_levels - sum(targets.values())

        accepted: list[SynthesizedCourse] = []
        seen_hashes: set[str] = set()
        attempts_by_arch: dict[str, int] = {a: 0 for a in COURSE_ARCHETYPES}
        accepted_by_arch: dict[str, int] = {a: 0 for a in COURSE_ARCHETYPES}
        segment_counts: Counter[str] = Counter()
        donor_counts: Counter[str] = Counter()

        try:
            for arch in COURSE_ARCHETYPES:
                target_n = targets[arch]
                max_attempts = max(target_n * max_attempt_factor, 200)
                elig = self._eligible_donor_indices(arch)
                cursor = 0
                while accepted_by_arch[arch] < target_n and attempts_by_arch[arch] < max_attempts:
                    attempts_by_arch[arch] += 1
                    donor_idx = elig[cursor % len(elig)]
                    cursor += 1
                    lvl_seed = int(self.rng.integers(0, 2**31 - 1))
                    lvl = self.synthesize_one(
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
                    segment_counts.update(lvl.segments)
                    donor_counts[lvl.donor_hex_id] += 1
                if verbose:
                    att = attempts_by_arch[arch]
                    acc = accepted_by_arch[arch]
                    rate = (100.0 * acc / att) if att > 0 else 0.0
                    print(
                        f"  [{arch:20s}] {acc:3d}/{target_n:3d} verified ({att:4d} attempts, {rate:5.1f}% pass)",
                        flush=True,
                    )
        finally:
            env.close()

        if len(accepted) < n_levels:
            raise RuntimeError(
                f"Only generated {len(accepted)}/{n_levels} verified synthetic courses "
                f"(counts={accepted_by_arch}, attempts={attempts_by_arch})"
            )

        # Pack `patches.npz` (exact ProcWramPool schema)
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

        # Pack `bfs_cache.npz` (exact ProcWramPool schema)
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
        patched_vals = [int(len(lvl.patch_vals)) for lvl in accepted]

        meta_levels = [
            {
                "proc_id": lvl.proc_id,
                "donor_level_id": lvl.donor_level_id,
                "donor_hex_id": lvl.donor_hex_id,
                "donor_name": lvl.donor_name,
                "donor_tier": lvl.donor_tier,
                "archetype": lvl.archetype,
                "segments": lvl.segments,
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
            "generator": "synth_wram_courses_v1",
            "source_bench_dir": str(self.bench_dir),
            "source_split": "train",
            "n_donors": len(self.donors),
            "donor_hex_ids": [d.hex_id for d in self.donors],
            "donor_counts": dict(sorted(donor_counts.items())),
            "seed": self.seed,
            "n_levels": len(accepted),
            "total_attempts": total_attempts,
            "pass_rate": round(len(accepted) / max(1, total_attempts), 4),
            "elapsed_sec": round(elapsed, 3),
            "levels_per_sec": round(len(accepted) / max(1e-6, elapsed), 2),
            "archetype_counts": accepted_by_arch,
            "archetype_attempts": attempts_by_arch,
            "segment_counts": {p: int(segment_counts.get(p, 0)) for p in SEGMENT_PRIMITIVES},
            "bfs_stats": {
                "min": int(min(bfs_vals)),
                "p25": int(np.percentile(bfs_vals, 25)),
                "median": int(np.median(bfs_vals)),
                "p75": int(np.percentile(bfs_vals, 75)),
                "max": int(max(bfs_vals)),
                "mean": round(float(np.mean(bfs_vals)), 1),
            },
            "patched_tiles_stats": {
                "min": int(min(patched_vals)),
                "median": int(np.median(patched_vals)),
                "max": int(max(patched_vals)),
                "mean": round(float(np.mean(patched_vals)), 1),
            },
            "levels": meta_levels,
        }
        (out_path / "manifest.json").write_text(json.dumps(summary, indent=2) + "\n")
        return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate from-scratch synthetic 68k WRAM platformer courses.")
    ap.add_argument("--bench-dir", default="archives/generalist_bench")
    ap.add_argument("--out-dir", default="archives/synth_wram_pool")
    ap.add_argument("--n-levels", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--verify-frames", type=int, default=8)
    args = ap.parse_args()

    gen = SyntheticCourseGenerator(bench_dir=args.bench_dir, seed=args.seed)
    print(
        f"[synth_wram_courses] Loaded {len(gen.donors)} split='train' donor shells; "
        f"synthesizing {args.n_levels} from-scratch courses -> {args.out_dir}",
        flush=True,
    )
    summary = gen.generate_pool(
        n_levels=args.n_levels,
        out_dir=args.out_dir,
        verify_emu_frames=args.verify_frames,
        verbose=True,
    )
    print(
        f"[synth_wram_courses] Done: {summary['n_levels']} verified courses in {summary['elapsed_sec']}s "
        f"(pass_rate={summary['pass_rate']*100:.1f}%, bfs={summary['bfs_stats']}, "
        f"segments={summary['segment_counts']})",
        flush=True,
    )


if __name__ == "__main__":
    main()

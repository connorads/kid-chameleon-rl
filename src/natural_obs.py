"""Pure local 68k WRAM observation extractor (455 floats) and 16-action table for natural generalist play.

Zero stage-ID memorisation and zero oracle BFS features in the observation:
- 36 player, helmet (0..9), movement, surface, sub-tile, and flag-bearing floats
- 11x11 x 3 local Level_Layout ($FFFFA652) tile crop centered on Kid:
    ch0: solid terrain / block
    ch1: interactive prize [P] / breakable rock block (blk 1..5)
    ch2: hazard/lava/spike (+1.0) or telepad (-1.0)
- 8 nearest active GfxObjects x 7 floats:
    (odx/200, ody/200, ovx/8, ovy/8, is_enemy, is_pickup_or_helmet, is_active)
Total observation dimension = 36 + 363 + 56 = 455 float32 values.
"""
from __future__ import annotations

import math
import numpy as np

from src.actions import ACTION_NAMES
from src.kc_ram import (
    ADDR_FIRST_GFX_OBJ,
    ADDR_KID_GFX_OBJ,
    ADDR_KID_INVULN,
    ADDR_LEVEL_HEIGHT_BLK,
    ADDR_LEVEL_LAYOUT,
    ADDR_LEVEL_WIDTH_BLK,
    GFX_OBJ_MAX,
    KidState,
    s16,
    u8,
    u16,
    u32,
)

ADDR_BLOCK_UNDER_KID = 0xFA0A  # word: 0=normal, 1=rubber, 2=ice

GRID_R = 5
GRID_SIZE = 2 * GRID_R + 1  # 11x11
MAX_OBJECTS = 8
EGO_DIM = 36
NATURAL_OBS_DIM = EGO_DIM + GRID_SIZE * GRID_SIZE * 3 + MAX_OBJECTS * 7  # 455

# 16 natural Mega Drive actions covering platforming, crawling, all 10 helmet specials, and Iron Knight wall climbing
NATURAL_ACTION_INDICES: tuple[int, ...] = (
    0,   # 0: NOOP
    3,   # 1: RIGHT+A (Run / Berzerker dash right)
    4,   # 2: LEFT+A (Run / Berzerker dash left)
    5,   # 3: B (Jump / Skycutter flip / Cyclone lift)
    8,   # 4: RIGHT+A+B (Run-Jump Right)
    9,   # 5: LEFT+A+B (Run-Jump Left)
    10,  # 6: DOWN (Crouch / Telepad / Slope)
    11,  # 7: DOWN+RIGHT (Crawl Right)
    12,  # 8: DOWN+LEFT (Crawl Left)
    13,  # 9: DOWN+B (Duck-Jump / Red Stealth down-slash)
    15,  # 10: RIGHT+C (Right + Helmet Special: axe/sword/laser/cannon/spin)
    16,  # 11: LEFT+C (Left + Helmet Special)
    23,  # 12: UP+RIGHT (Wall cling / Cyclone climb right)
    22,  # 13: UP+LEFT (Wall cling / Cyclone climb left)
    27,  # 14: UP+RIGHT+C (Iron Knight wall-climb right + upward special)
    26,  # 15: UP+LEFT+C (Iron Knight wall-climb left + upward special)
)
NUM_NATURAL_ACTIONS = len(NATURAL_ACTION_INDICES)
NATURAL_ACTION_NAMES: tuple[str, ...] = tuple(ACTION_NAMES[i] for i in NATURAL_ACTION_INDICES)


def compute_local_flow_dir(
    bfs_field: tuple[np.ndarray, int, int] | None,
    kid_x: int,
    kid_y: int,
    fallback_dx: float,
    fallback_dy: float,
) -> tuple[float, float]:
    """Compute unit local corridor compass (flow_dx, flow_dy) from live 68k WRAM BFS field."""
    if bfs_field is None:
        d = math.hypot(fallback_dx, fallback_dy) + 1e-6
        return fallback_dx / d, fallback_dy / d
    dist, w_blk, h_blk = bfs_field
    kx = min(w_blk - 1, max(0, kid_x // 16))
    ky = min(h_blk - 1, max(0, kid_y // 16))
    cur_d = int(dist[ky, kx])
    best_d = cur_d
    best_dx = 0.0
    best_dy = 0.0
    # Scan 9x9 local window around Kid for steepest descent along open corridors
    y0 = max(0, ky - 4)
    y1 = min(h_blk - 1, ky + 4)
    x0 = max(0, kx - 4)
    x1 = min(w_blk - 1, kx + 4)
    for ny in range(y0, y1 + 1):
        for nx in range(x0, x1 + 1):
            nd = int(dist[ny, nx])
            if nd < best_d:
                best_d = nd
                best_dx = float(nx - kx)
                best_dy = float(ny - ky)
    if best_d < cur_d:
        mag = math.hypot(best_dx, best_dy) + 1e-6
        return best_dx / mag, best_dy / mag
    d = math.hypot(fallback_dx, fallback_dy) + 1e-6
    return fallback_dx / d, fallback_dy / d


def extract_natural_obs(
    ram: np.ndarray,
    st: KidState,
    bfs_field: tuple[np.ndarray, int, int] | None = None,
) -> np.ndarray:
    """Extract 455 pure local WRAM float32 features with zero stage-ID hacks."""
    out = np.zeros(NATURAL_OBS_DIM, dtype=np.float32)

    # 0..9: Helmet one-hot (all 10 forms: 0=Kid .. 9=Micromax)
    if 0 <= st.helmet < 10:
        out[st.helmet] = 1.0

    # 10..17: Player kinematics & movement flags
    out[10] = np.clip(st.kid_vx / 8.0, -2.0, 2.0)
    out[11] = np.clip(st.kid_vy / 10.0, -2.0, 2.0)
    out[12] = min(st.movement, 6) / 6.0
    out[13] = 1.0 if st.movement == 1 else 0.0                  # crawling
    out[14] = 1.0 if st.movement == 3 else 0.0                  # airborne
    out[15] = 1.0 if st.movement == 4 else 0.0                  # wall climbing (Iron Knight / Micromax)
    out[16] = 1.0 if st.movement in (5, 6) else 0.0             # slope
    out[17] = 1.0 if u8(ram, ADDR_KID_INVULN) != 0 else 0.0     # post-hit invulnerability

    # 18..19: Sub-tile phase (0..1)
    out[18] = (st.kid_x & 15) / 16.0
    out[19] = (st.kid_y & 15) / 16.0

    # 20..21: Surface underfoot (rubber bounce / slippery ice)
    under = u16(ram, ADDR_BLOCK_UNDER_KID)
    out[20] = 1.0 if under == 1 else 0.0
    out[21] = 1.0 if under == 2 else 0.0

    # 22..29: Exit-flag bearing + live WRAM Level_Layout local corridor compass (flow_dx, flow_dy)
    tgt_x = st.flag_x if st.flag_x > 0 else max(st.level_w_px - 48, 320)
    tgt_y = st.flag_y if st.flag_y > 0 else st.kid_y
    dx = float(tgt_x - st.kid_x)
    dy = float(tgt_y - st.kid_y)
    flow_dx, flow_dy = compute_local_flow_dir(bfs_field, st.kid_x, st.kid_y, dx, dy)
    out[22] = np.clip(dx / 400.0, -2.0, 2.0)
    out[23] = np.clip(dy / 200.0, -2.0, 2.0)
    out[24] = np.clip(dx / 48.0, -2.0, 2.0)
    out[25] = np.clip(dy / 48.0, -2.0, 2.0)
    out[26] = flow_dx
    out[27] = flow_dy
    out[28] = np.clip(st.kid_x / max(st.level_w_px, 320), 0.0, 1.2)
    out[29] = np.clip(st.kid_y / max(st.level_h_px, 224), 0.0, 1.2)

    # 30..35: Health, lives, telepad progress, helmet active, diamonds, enemy count
    out[30] = min(st.hp, 5) / 5.0
    out[31] = min(st.lives, 5) / 5.0
    out[32] = (90.0 - st.telepad_timer) / 90.0 if (0 < st.telepad_timer < 90) else 0.0
    out[33] = 1.0 if st.helmet > 0 else 0.0
    out[34] = min(st.diamonds, 50) / 50.0
    out[35] = min(st.num_enemies, 10) / 10.0

    # 36..398: Vectorised 11x11x3 local tile grid from Level_Layout ($FFFFA652)
    w_blk = u16(ram, ADDR_LEVEL_WIDTH_BLK)
    h_blk = u16(ram, ADDR_LEVEL_HEIGHT_BLK)
    if 1 <= w_blk <= 512 and 1 <= h_blk <= 200:
        kbx = st.kid_x // 16
        kby = st.kid_y // 16
        grid = out[EGO_DIM : EGO_DIM + GRID_SIZE * GRID_SIZE * 3].reshape(GRID_SIZE, GRID_SIZE, 3)
        ys = np.arange(kby - GRID_R, kby + GRID_R + 1)
        xs = np.arange(kbx - GRID_R, kbx + GRID_R + 1)
        y_top = ys < 0
        y_bot = ys >= h_blk
        x_oob = (xs < 0) | (xs >= w_blk)
        grid[y_top, :, 0] = 1.0
        grid[y_bot, :, 2] = 1.0
        grid[:, x_oob, 0] = 1.0
        vy = np.where((~y_top) & (~y_bot))[0]
        vx = np.where(~x_oob)[0]
        if len(vy) > 0 and len(vx) > 0:
            ty = ys[vy][:, None]
            tx = xs[vx][None, :]
            offs = (ADDR_LEVEL_LAYOUT + 2 * (ty * w_blk + tx)) & 0xFFFF
            cells = ram[offs].astype(np.uint16) | (ram[(offs + 1) & 0xFFFF].astype(np.uint16) << 8)
            col = (cells >> 12) & 0x7
            blk = (cells >> 8) & 0xF
            # Verified 68k Level_Layout collision codes:
            # col==0: air, col==2: one-way ledge, col==4/5: walkable slopes, col==6: solid terrain, col==7: hurt/hazard
            solid = (col == 6) | ((blk >= 1) & (blk <= 11) & (blk != 6))
            interactive = ((blk >= 1) & (blk <= 5)).astype(np.float32)
            slopes = ((col == 4) | (col == 5)).astype(np.float32) * 0.5
            one_way = (col == 2).astype(np.float32) * 0.25
            hazard = (col == 7).astype(np.float32)
            telepad = (blk == 12).astype(np.float32)
            sub = grid[np.ix_(vy, vx)]
            sub[:, :, 0] = solid.astype(np.float32)
            sub[:, :, 1] = np.clip(interactive + slopes + one_way, 0.0, 1.0)
            sub[:, :, 2] = hazard - telepad
            grid[np.ix_(vy, vx)] = sub

    # 399..454: Nearest 8 active GfxObjects (cleanly distinguishing enemies vs helmet/diamond pickups!)
    kid_ptr = u32(ram, ADDR_KID_GFX_OBJ)
    objs: list[tuple[float, float, float, float, float, float, float]] = []
    ptr = u32(ram, ADDR_FIRST_GFX_OBJ)
    seen = 0
    while 0xFFFF2448 <= ptr <= 0xFFFF3B20 and seen < GFX_OBJ_MAX:
        seen += 1
        if ptr != kid_ptr:
            meta = u16(ram, ptr + 0x3A)
            oid = meta & 0xFF
            if oid != 0xA0:  # exclude flagpole (already in bearing)
                ox = s16(ram, ptr + 0x1A)
                oy = s16(ram, ptr + 0x1E)
                odx = float(ox - st.kid_x)
                ody = float(oy - st.kid_y)
                dist2 = odx * odx + ody * ody
                is_pickup = (oid == 0x01) or (0x64 <= oid <= 0x9C)
                is_enemy = (0x02 <= oid <= 0x24) or (oid == 0x00 and meta != 0)
                if dist2 < 360.0 * 360.0 and (is_pickup or is_enemy):
                    ovx = float(s16(ram, ptr + 0x26))
                    ovy = float(s16(ram, ptr + 0x2A))
                    objs.append((dist2, odx, ody, ovx, ovy, 1.0 if is_enemy else 0.0, 1.0 if is_pickup else 0.0))
        nxt = u32(ram, ptr)
        if nxt == ptr or nxt == 0:
            break
        ptr = nxt

    objs.sort(key=lambda t: t[0])
    e_off = EGO_DIM + GRID_SIZE * GRID_SIZE * 3
    for i, (_, odx, ody, ovx, ovy, is_enemy, is_pickup) in enumerate(objs[:MAX_OBJECTS]):
        base = e_off + i * 7
        out[base + 0] = np.clip(odx / 200.0, -2.0, 2.0)
        out[base + 1] = np.clip(ody / 200.0, -2.0, 2.0)
        out[base + 2] = np.clip(ovx / 8.0, -2.0, 2.0)
        out[base + 3] = np.clip(ovy / 8.0, -2.0, 2.0)
        out[base + 4] = is_enemy
        out[base + 5] = is_pickup
        out[base + 6] = 1.0

    return out

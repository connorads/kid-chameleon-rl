"""Ego-centric structured observation extractor from 68k WRAM (stock stable-retro).

Zero pixel CNN overhead, 100% real Genesis Plus GX hardware execution:
- 28 player + target + boss kinematics floats
- 11x11 x 3 local Level_Layout ($FFFFA652) tile crop centered on Kid:
    ch0: solid terrain / block
    ch1: prize / special / destructible block
    ch2: hazard / lava / slope
- 8 nearest active GfxObject enemies/boss/projectiles x 6 floats:
    (dx/200, dy/200, vx/8, vy/8, is_boss, is_active)
Total flat observation dimension = 28 + 363 + 48 = 439 float32 values.
"""
from __future__ import annotations

import numpy as np

from src.kc_ram import (
    ADDR_FIRST_GFX_OBJ,
    ADDR_KID_GFX_OBJ,
    ADDR_KID_INVULN,
    ADDR_LEVEL_HEIGHT_BLK,
    ADDR_LEVEL_LAYOUT,
    ADDR_LEVEL_WIDTH_BLK,
    BOSS_LEVELS,
    GFX_OBJ_MAX,
    LEVEL_BLW2,
    LEVEL_PLETHORA,
    KidState,
    read_heady_pos,
    s16,
    u8,
    u16,
    u32,
)

GRID_R = 5
GRID_SIZE = 2 * GRID_R + 1  # 11x11
MAX_ENEMIES = 8
STRUCT_OBS_DIM = 28 + GRID_SIZE * GRID_SIZE * 3 + MAX_ENEMIES * 6  # 439

# Compact 10-action space for clean, low-entropy PPO control (covers BLW1, BLW2 warp, Heady Metal, and normal play!)
PPO_ACTION_INDICES = (
    0,   # 0: NOOP
    3,   # 1: RIGHT+A (Run Right)
    4,   # 2: LEFT+A (Run Left)
    5,   # 3: B (Jump)
    8,   # 4: RIGHT+A+B (Run-Jump Right)
    9,   # 5: LEFT+A+B (Run-Jump Left)
    10,  # 6: DOWN (Crouch)
    11,  # 7: DOWN+RIGHT (Crawl Right)
    12,  # 8: DOWN+LEFT (Crawl Left)
    13,  # 9: DOWN+B (Crawl+Jump -> triggers BLW2 Plethora warp!)
    15,  # 10: RIGHT+C (Right + Special)
    16,  # 11: LEFT+C (Left + Special)
)
NUM_PPO_ACTIONS = len(PPO_ACTION_INDICES)


def extract_struct_obs(ram: np.ndarray, st: KidState, mode: str = "any_percent") -> np.ndarray:
    """Fast (<0.05ms) extraction of 439 ego-centric float32 features from 68k WRAM."""
    out = np.zeros(STRUCT_OBS_DIM, dtype=np.float32)

    # Determine current subgoal target coordinates for directional bearing
    if st.level_id == LEVEL_PLETHORA:
        hx, hy, death_timer = read_heady_pos(ram)
        if st.boss_hp > 0:
            if st.boss_hp == 37 and hy < 150:
                # Lure Heady Metal down from ceiling into middle arena first
                tgt_x, tgt_y = 180, 290
            else:
                # Target just above Heady Metal's head to stomp!
                tgt_x, tgt_y = hx, max(24, hy - 44)
        else:
            tgt_x, tgt_y = (st.flag_x if st.flag_x > 0 else 48), (st.flag_y if st.flag_y > 0 else 384)
    elif mode == "any_percent" and st.level_id == LEVEL_BLW2:
        # Exact two-tier BLW2 topology: start ledge -> lower cave -> telepad (2512, 575) -> upper sky -> (2515, 95)
        if st.kid_x < 400 and st.kid_y < 420:
            tgt_x, tgt_y = 362, 475
        elif st.kid_y >= 420:
            tgt_x, tgt_y = 2512, 575
        elif st.kid_x < 2032 or st.kid_y > 145:
            tgt_x, tgt_y = 2032, 160
        else:
            tgt_x, tgt_y = 2515, 95
    else:
        tgt_x = st.flag_x if st.flag_x > 0 else max(st.level_w_px - 48, 320)
        tgt_y = st.flag_y if st.flag_y > 0 else st.kid_y

    # 0..9: Helmet one-hot
    if 0 <= st.helmet < 10:
        out[st.helmet] = 1.0
    # 10..15: Player kinematics
    out[10] = np.clip(st.kid_vx / 8.0, -2.0, 2.0)
    out[11] = np.clip(st.kid_vy / 10.0, -2.0, 2.0)
    out[12] = min(st.movement, 6) / 6.0
    out[13] = 1.0 if st.movement == 1 else 0.0  # crawling flag
    out[14] = 1.0 if st.movement == 3 else 0.0  # airborne flag
    out[15] = 1.0 if u8(ram, ADDR_KID_INVULN) != 0 else 0.0
    # 16..21: Bearing to target (both coarse and fine!)
    dx = tgt_x - st.kid_x
    dy = tgt_y - st.kid_y
    out[16] = np.clip(dx / 400.0, -2.0, 2.0)
    out[17] = np.clip(dy / 200.0, -2.0, 2.0)
    out[18] = np.clip(dx / 32.0, -2.0, 2.0)   # fine alignment (critical for warp block & boss head!)
    out[19] = np.clip(dy / 32.0, -2.0, 2.0)
    out[20] = np.clip(st.kid_x / max(st.level_w_px, 320), 0.0, 1.2)
    out[21] = np.clip(st.kid_y / max(st.level_h_px, 224), 0.0, 1.2)
    # 22..27: Health / stage / boss context
    out[22] = min(st.hp, 5) / 5.0
    out[23] = min(st.lives, 5) / 5.0
    out[24] = 1.0 if st.level_id == LEVEL_BLW2 else 0.0
    out[25] = 1.0 if st.level_id == LEVEL_PLETHORA else 0.0
    out[26] = st.boss_hp / 37.0 if st.level_id == LEVEL_PLETHORA else (min(st.boss_hp, 100) / 100.0)
    if st.level_id == LEVEL_PLETHORA:
        out[27] = 1.0 if st.boss_hp == 0 else 0.0
    else:
        out[27] = (90 - st.telepad_timer) / 90.0 if (0 < st.telepad_timer < 90) else 0.0

    # Vectorised 11x11x3 local tile grid from Level_Layout ($FFFFA652)
    w_blk = u16(ram, ADDR_LEVEL_WIDTH_BLK)
    h_blk = u16(ram, ADDR_LEVEL_HEIGHT_BLK)
    if 1 <= w_blk <= 300 and 1 <= h_blk <= 128:
        kbx = st.kid_x // 16
        kby = st.kid_y // 16
        grid = out[28 : 28 + GRID_SIZE * GRID_SIZE * 3].reshape(GRID_SIZE, GRID_SIZE, 3)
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
            solid = (col != 0) | ((blk >= 1) & (blk <= 9) & (blk != 6))
            prize = (blk >= 1) & (blk <= 5)
            hazard = (blk == 6) | (col >= 5)
            sub = grid[np.ix_(vy, vx)]
            sub[:, :, 0] = solid.astype(np.float32)
            sub[:, :, 1] = prize.astype(np.float32)
            sub[:, :, 2] = hazard.astype(np.float32)
            grid[np.ix_(vy, vx)] = sub

    # Nearest 8 active GfxObject enemies / boss / hazards
    kid_ptr = u32(ram, ADDR_KID_GFX_OBJ)
    hm_ptr = u32(ram, 0xFB72) if st.level_id == LEVEL_PLETHORA else 0
    objs: list[tuple[float, float, float, float, float, float]] = []
    ptr = u32(ram, ADDR_FIRST_GFX_OBJ)
    seen = 0
    while 0xFFFF2448 <= ptr <= 0xFFFF3B20 and seen < GFX_OBJ_MAX:
        seen += 1
        if ptr != kid_ptr:
            meta = u16(ram, ptr + 0x3A)
            oid = meta & 0x7F
            ox = s16(ram, ptr + 0x1A)
            oy = s16(ram, ptr + 0x1E)
            odx = ox - st.kid_x
            ody = oy - st.kid_y
            dist2 = odx * odx + ody * ody
            if (dist2 < 360 * 360 and oid != 0) or ptr == hm_ptr:
                ovx = s16(ram, ptr + 0x26)
                ovy = s16(ram, ptr + 0x2A)
                is_boss = 1.0 if (ptr == hm_ptr or oid in (0x20, 0x22, 0x23, 0x24)) else 0.0
                objs.append((dist2 - (1e9 if ptr == hm_ptr else 0.0), odx, ody, ovx, ovy, is_boss))
        nxt = u32(ram, ptr)
        if nxt == ptr or nxt == 0:
            break
        ptr = nxt

    objs.sort(key=lambda t: t[0])
    e_off = 28 + GRID_SIZE * GRID_SIZE * 3
    for i, (_, odx, ody, ovx, ovy, is_boss) in enumerate(objs[:MAX_ENEMIES]):
        base = e_off + i * 6
        out[base + 0] = np.clip(odx / 200.0, -2.0, 2.0)
        out[base + 1] = np.clip(ody / 200.0, -2.0, 2.0)
        out[base + 2] = np.clip(ovx / 8.0, -2.0, 2.0)
        out[base + 3] = np.clip(ovy / 8.0, -2.0, 2.0)
        out[base + 4] = is_boss
        out[base + 5] = 1.0

    return out

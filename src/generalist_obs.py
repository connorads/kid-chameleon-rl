"""Full-screen 19x13x5 spatial + 94-float ego observation for the Kid Chameleon ConvNet-GRU Generalist.

Zero stage-ID memorisation. Covers 304x208 px around Kid (virtually the full 320x224 Mega Drive
screen) so the 2D ConvNet sees ledges, pits, breakable blocks, enemies, and local gravity-aware
corridor topology with full 2D translation invariance across unseen levels.

Layout (flat float32 vector of length 1329 for fast multiprocessing/IPC):
- grid: [0 : 1235] -> reshaped to (5, 13, 19) channel-first:
    ch0: unbreakable solid wall (1.0) or breakable/interactive block (0.5)
    ch1: walkable slope (1.0) or one-way drop-through ledge (0.5)
    ch2: prize [P] / helmet block (+1.0), bounce/ice/special (+0.5), telepad (-1.0)
    ch3: hazards & live actors raster: hazard/lava/void (+1.0), active enemy (+0.75), pickup (-0.75)
    ch4: local gravity-aware BFS progress map: clip((dist[kid] - dist[tile]) / 16.0, -1, 1)
         (+1 = physically jumpable path toward exit flag; -1 = dead end / wrong way)
- ego: [1235 : 1329] -> 94 floats:
    0..9:   helmet one-hot (0..9)
    10..17: kinematics (vx, vy, movement, crawl, air, climb, slope, invuln)
    18..21: sub-tile phase (x&15, y&15) + underfoot surface (rubber, ice)
    22..29: exit-flag bearing (coarse/fine) + local gravity-BFS compass (flow_dx, flow_dy) + norm pos
    30..37: hp, lives, telepad_timer, has_helmet, diamonds, num_enemies, murder_wall_flag, murder_wall_dx
    38..93: 8 nearest active GfxObjects x 7 floats (dx/200, dy/200, vx/8, vy/8, is_enemy, is_pickup, is_active)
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
    GFX_OBJ_MAX,
    KidState,
    s16,
    u8,
    u16,
    u32,
)
from src.actions import ACTION_NAMES
from src.natural_obs import ADDR_BLOCK_UNDER_KID
from src.platformer_bfs import local_flow_dir

ADDR_MURDERWALL_FLAG = 0xFAC1
ADDR_MURDERWALL_X = 0xF898  # approximate camera left edge when murder wall active

GRID_H = 13   # 208 px vertical (full 224 px Mega Drive viewport!)
GRID_W = 19   # 304 px horizontal (full 320 px Mega Drive viewport!)
GRID_RH = GRID_H // 2  # 6
GRID_RW = GRID_W // 2  # 9
GRID_C = 5
GRID_FLAT = GRID_C * GRID_H * GRID_W  # 5 * 13 * 19 = 1235

MAX_OBJECTS = 8
EGO_BASE = 38
EGO_DIM = EGO_BASE + MAX_OBJECTS * 7  # 38 + 56 = 94
GEN_OBS_DIM = GRID_FLAT + EGO_DIM     # 1329

# Crisp, zero-bloat 10-action platformer space (eliminates NOOP/DOWN+B stalling traps while
# preserving full run, run-jump, vertical jump, crouch/crawl, and all 10 helmet specials!)
GEN_ACTION_INDICES: tuple[int, ...] = (
    3,   # 0: RIGHT+A (Run / Berzerker dash right)
    4,   # 1: LEFT+A (Run / Berzerker dash left)
    8,   # 2: RIGHT+A+B (Run-Jump Right)
    9,   # 3: LEFT+A+B (Run-Jump Left)
    5,   # 4: B (Vertical Jump / Skycutter flip / Cyclone lift)
    10,  # 5: DOWN (Crouch / Drop / Telepad)
    11,  # 6: DOWN+RIGHT (Crawl Right)
    12,  # 7: DOWN+LEFT (Crawl Left)
    15,  # 8: RIGHT+C (Right + Helmet Special / Iron Knight climb right)
    16,  # 9: LEFT+C (Left + Helmet Special / Iron Knight climb left)
)
GEN_ACTION_NAMES: tuple[str, ...] = tuple(ACTION_NAMES[i] for i in GEN_ACTION_INDICES)
NUM_GEN_ACTIONS = len(GEN_ACTION_INDICES)


def extract_generalist_obs(
    ram: np.ndarray,
    st: KidState,
    bfs_field: tuple[np.ndarray, int, int] | None = None,
    include_flow_ch: bool = True,
    void_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Fast (<0.08 ms) extraction of (5, 13, 19) spatial tensor + 94 ego floats."""
    out = np.zeros(GEN_OBS_DIM, dtype=np.float32)
    grid = out[:GRID_FLAT].reshape(GRID_C, GRID_H, GRID_W)
    ego = out[GRID_FLAT:]

    # --- Ego 0..37 ---
    if 0 <= st.helmet < 10:
        ego[st.helmet] = 1.0
    ego[10] = np.clip(st.kid_vx / 8.0, -2.0, 2.0)
    ego[11] = np.clip(st.kid_vy / 10.0, -2.0, 2.0)
    ego[12] = min(st.movement, 6) / 6.0
    ego[13] = 1.0 if st.movement == 1 else 0.0
    ego[14] = 1.0 if st.movement == 3 else 0.0
    ego[15] = 1.0 if st.movement == 4 else 0.0
    ego[16] = 1.0 if st.movement in (5, 6) else 0.0
    ego[17] = 1.0 if u8(ram, ADDR_KID_INVULN) != 0 else 0.0
    ego[18] = (st.kid_x & 15) / 16.0
    ego[19] = (st.kid_y & 15) / 16.0

    under = u16(ram, ADDR_BLOCK_UNDER_KID)
    ego[20] = 1.0 if under == 1 else 0.0
    ego[21] = 1.0 if under == 2 else 0.0

    tgt_x = st.flag_x if (0 < st.flag_x < st.level_w_px) else max(st.level_w_px - 48, 320)
    tgt_y = st.flag_y if (0 < st.flag_y < st.level_h_px) else st.kid_y
    dx = float(tgt_x - st.kid_x)
    dy = float(tgt_y - st.kid_y)
    fdx, fdy = local_flow_dir(bfs_field, st.kid_x, st.kid_y, dx, dy)
    ego[22] = np.clip(dx / 400.0, -2.0, 2.0)
    ego[23] = np.clip(dy / 200.0, -2.0, 2.0)
    ego[24] = np.clip(dx / 48.0, -2.0, 2.0)
    ego[25] = np.clip(dy / 48.0, -2.0, 2.0)
    ego[26] = fdx
    ego[27] = fdy
    # Zero absolute (kid_x/W, kid_y/H) coordinates so the network CANNOT memorise training
    # stage layouts and must generalise purely from 2D local geometry + flow!
    ego[28] = 0.0
    ego[29] = 0.0

    ego[30] = min(st.hp, 5) / 5.0
    ego[31] = min(st.lives, 5) / 5.0
    ego[32] = (90.0 - st.telepad_timer) / 90.0 if (0 < st.telepad_timer < 90) else 0.0
    ego[33] = 1.0 if st.helmet > 0 else 0.0
    ego[34] = min(st.diamonds, 50) / 50.0
    ego[35] = min(st.num_enemies, 10) / 10.0
    mw_active = u8(ram, ADDR_MURDERWALL_FLAG) != 0
    ego[36] = 1.0 if mw_active else 0.0
    ego[37] = np.clip((st.kid_x - st.cam_x) / 160.0, 0.0, 2.0) if mw_active else 0.0

    # --- Spatial 19x13x5 tile grid ---
    wb = u16(ram, ADDR_LEVEL_WIDTH_BLK)
    hb = u16(ram, ADDR_LEVEL_HEIGHT_BLK)
    kbx = st.kid_x // 16
    kby = st.kid_y // 16

    if 1 <= wb <= 512 and 1 <= hb <= 250:
        ys = np.arange(kby - GRID_RH, kby + GRID_RH + 1)
        xs = np.arange(kbx - GRID_RW, kbx + GRID_RW + 1)
        y_top = ys < 0
        y_bot = ys >= hb
        x_oob = (xs < 0) | (xs >= wb)

        grid[0, y_top, :] = 1.0
        grid[3, y_bot, :] = 1.0
        grid[0, :, x_oob] = 1.0

        vy = np.where((~y_top) & (~y_bot))[0]
        vx = np.where(~x_oob)[0]
        if len(vy) > 0 and len(vx) > 0:
            ty = ys[vy][:, None]
            tx = xs[vx][None, :]
            offs = (ADDR_LEVEL_LAYOUT + 2 * (ty * wb + tx)) & 0xFFFF
            cells = ram[offs].astype(np.uint16) | (ram[(offs + 1) & 0xFFFF].astype(np.uint16) << 8)
            col = (cells >> 12) & 0x7
            blk = (cells >> 8) & 0xF

            wall = ((col == 6) & (blk == 0)).astype(np.float32)
            soft = ((blk >= 1) & (blk <= 11) & (blk != 6)).astype(np.float32)
            slope = ((col == 4) | (col == 5)).astype(np.float32)
            oneway = (col == 2).astype(np.float32)
            prize = ((blk >= 1) & (blk <= 5)).astype(np.float32)
            special_blk = ((blk >= 7) & (blk <= 11)).astype(np.float32)
            telepad = (blk == 12).astype(np.float32)
            hazard = ((col == 7) | (blk == 6)).astype(np.float32)

            iy = vy[:, None]
            ix = vx[None, :]
            grid[0, iy, ix] = np.clip(wall + 0.5 * soft, 0.0, 1.0)
            grid[1, iy, ix] = np.clip(slope + 0.5 * oneway, 0.0, 1.0)
            grid[2, iy, ix] = np.clip(prize + 0.5 * special_blk - telepad, -1.0, 1.0)
            if void_mask is not None and void_mask.shape == (hb, wb):
                # Paint bottomless-pit air columns (0.55) clearly below enemy (0.75) & spike/lava (1.0)
                grid[3, iy, ix] = np.maximum(hazard, void_mask[ty, tx].astype(np.float32) * 0.55)
            else:
                grid[3, iy, ix] = hazard

            if include_flow_ch and bfs_field is not None:
                dist, dw, dh = bfs_field
                if dw == wb and dh == hb:
                    ckx = min(wb - 1, max(0, kbx))
                    cky = min(hb - 1, max(0, kby))
                    cur_d = float(dist[cky, ckx])
                    sub_d = dist[ty, tx].astype(np.float32)
                    # +1 = closer to exit flag along jumpable path; -1 = farther / wall
                    grid[4, iy, ix] = np.clip((cur_d - sub_d) / 16.0, -1.0, 1.0)

        # Paint murder wall threat on left edge of grid if active
        if mw_active:
            mw_gx = (st.cam_x // 16) - (kbx - GRID_RW)
            if 0 <= mw_gx < GRID_W:
                grid[3, :, : mw_gx + 1] = 1.0

    # --- Nearest 8 active GfxObjects + rasterise cleanly onto ch3! ---
    # Verified 68k GfxObject oid ranges:
    #   0xA0: Exit flag! (NEVER mark as enemy - beacon -1.0!)
    #   0x60..0x7F, 0x40..0x44: Pickups / diamonds / helmets (-0.75)
    #   0x01..0x3F (excluding (0,0) HUD anchors): Hostile enemies & projectiles (+0.75)
    kid_ptr = u32(ram, ADDR_KID_GFX_OBJ)
    objs: list[tuple[float, float, float, float, float, float, float]] = []
    ptr = u32(ram, ADDR_FIRST_GFX_OBJ)
    seen = 0
    while 0xFFFF2448 <= ptr <= 0xFFFF3B20 and seen < GFX_OBJ_MAX:
        seen += 1
        if ptr != kid_ptr:
            meta = u16(ram, ptr + 0x3A)
            oid = meta & 0xFF
            ox = s16(ram, ptr + 0x1A)
            oy = s16(ram, ptr + 0x1E)
            if (oid != 0 or meta != 0) and not (ox == 0 and oy == 0):
                odx = float(ox - st.kid_x)
                ody = float(oy - st.kid_y)
                dist2 = odx * odx + ody * ody
                if dist2 < 360.0 * 360.0:
                    ovx = float(s16(ram, ptr + 0x26))
                    ovy = float(s16(ram, ptr + 0x2A))
                    is_flag = oid == 0xA0
                    is_pickup = 1.0 if (is_flag or 0x60 <= oid <= 0x7F or 0x40 <= oid <= 0x44) else 0.0
                    is_enemy = 1.0 if (0x01 <= oid <= 0x3F) else 0.0
                    if is_enemy > 0.5 or is_pickup > 0.5:
                        objs.append((dist2, odx, ody, ovx, ovy, is_enemy, is_pickup))
                        gx = int(round(odx / 16.0)) + GRID_RW
                        gy = int(round(ody / 16.0)) + GRID_RH
                        if 0 <= gx < GRID_W and 0 <= gy < GRID_H:
                            if is_enemy > 0.5:
                                grid[3, gy, gx] = max(float(grid[3, gy, gx]), 0.75)
                            elif is_flag:
                                grid[3, gy, gx] = -1.0
                            elif is_pickup > 0.5 and grid[3, gy, gx] <= 0.0:
                                grid[3, gy, gx] = -0.75
        nxt = u32(ram, ptr)
        if nxt == ptr or nxt == 0:
            break
        ptr = nxt

    objs.sort(key=lambda t: t[0])
    for i, (_, odx, ody, ovx, ovy, is_enemy, is_pickup) in enumerate(objs[:MAX_OBJECTS]):
        b = EGO_BASE + i * 7
        ego[b + 0] = np.clip(odx / 200.0, -2.0, 2.0)
        ego[b + 1] = np.clip(ody / 200.0, -2.0, 2.0)
        ego[b + 2] = np.clip(ovx / 8.0, -2.0, 2.0)
        ego[b + 3] = np.clip(ovy / 8.0, -2.0, 2.0)
        ego[b + 4] = is_enemy
        ego[b + 5] = is_pickup
        ego[b + 6] = 1.0

    return out

"""Generalist v3 observation representation, 14-action space, exact horizontal mirror, and layout CRC.

Upgrades over v2 (`src/generalist_obs.py`):
1. 6-channel `(6, 13, 19)` spatial tensor (`GRID_V3_FLAT = 1482`):
     ch0: solid wall (`1.0`) or breakable/soft block (`0.5`)
     ch1: walkable slope (`1.0`) or one-way drop-through ledge (`0.5`)
     ch2: prize/helmet block (`+1.0`), special/bounce/ice block (`+0.5`), telepad (`-1.0`)
     ch3: hazards & hostile actors: lava/spike/murder-wall (`+1.0`), hostile enemy or enemy
          projectile (`+0.75`), bottomless-pit column void (`+0.55`), pickup (`-0.75`), exit flag (`-1.0`)
     ch4: local gravity-aware BFS progress gradient `clip((cur_d - sub_d) / 16.0, -1, 1)`
     ch5: dynamic platforms, moving lifts/elevators (`Platform_RAM` at `$FFFFEDBA`), moving clouds,
          projectiles (`GfxObject` class 1/3 + `ShooterObject_RAM` at `$FFFFE9FA`), and interactive
          non-enemy/non-pickup dynamic sprites (`+1.0` solid/platform/interactive, `+0.5` projectile/cloud)
2. 14-action balanced platformer space (`GEN_V3_ACTION_INDICES`):
     Restores controlled walking (`RIGHT`, `LEFT`) and non-sprint jumps (`RIGHT+B`, `LEFT+B`)
     while excluding NOOP/warp traps.
3. Enriched 134-float ego vector (`EGO_V3_DIM = 134`):
     0..37:   v2 base ego (with absolute `kid_x/W, kid_y/H` at 28..29 strictly zeroed)
     38..51:  `prev_action` 14-dim one-hot
     52..53:  `prev_b_held`, `prev_c_held` (exact jump/special release state)
     54..133: nearest 10 active dynamic objects x 8 floats
              `(dx/200, dy/200, vx/8, vy/8, is_enemy, is_pickup, is_platform_or_other, is_active)`
4. Exact Left<->Right horizontal mirror augmentation (`mirror_v3_batch`) supporting NumPy and PyTorch
   for both 2D `(B, 1616)` and 3D `(B, T, 1616)` batches.
5. Microsecond `layout_crc(ram)` tile-change detector for lazy gravity-BFS recomputation.

Verified 68k WRAM entity structures (from live train-stage probes & disassembly):
- `GfxObject_RAM` (`$FFFF2448`, stride `$4C`, head `$FFFFF858`):
    `slot_class = u16(ram, ptr + 0x08)`:
      0 = Kid / Kid spawn anchor (`0x00000201`, ignored)
      1 = Kid projectiles (`$FFFFF866`: axe, laser, cannonball)
      2 = Enemies & bosses (`$FFFFF86A`: `oid = meta & 0x7F` in `0x00..0x24`, including
          `0x00` FireDemon `meta=0x4000`, `0x01` Diamond `meta=0x4001`, `0x0E` Stormy Cloud)
      3 = Enemy projectiles (`$FFFFF86E`: arrows, lightning, fireballs, tank shells, drips)
      4 = Pickups, exit flag & visual effects (`$FFFFF872`):
          `oid == 0xA0` exit flag; `0x64..0x9C` diamond, all 9 helmets, ankh, clock, continue;
          `oid == 0x00` visual noise / flag cloth / weather particles (ignored)
- `Platform_RAM` (`$FFFFEDBA`, stride `$22`, max 18, head `u16` at `$FFFFFA8E`):
    All moving horizontal/vertical platforms, elevators, and soft/trap platforms live here.
- `ShooterObject_RAM` (`$FFFFE9FA`, stride `$0C`, max 39, head `u16` at `$FFFFF8CA`):
    All shooter-block wall bullets live here.
"""
from __future__ import annotations

import zlib
from typing import overload

import numpy as np
import torch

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
from src.natural_obs import ADDR_BLOCK_UNDER_KID
from src.platformer_bfs import local_flow_dir

# --- 68k WRAM addresses for dynamic world objects ---
ADDR_MURDERWALL_FLAG = 0xFAC1
ADDR_MURDERWALL_REVERSED = 0xFAC2

ADDR_PLATFORM_RAM = 0xEDBA      # $FFFFEDBA, 18 slots x $22 bytes
PLATFORM_RAM_END = 0xEFFC
PLATFORM_MAX = 18
ADDR_FIRST_PLATFORM = 0xFA8E    # word pointer into Platform_RAM
ADDR_NUM_PLATFORMS = 0xFA92     # word
ADDR_PLATFORM_STANDING_ON = 0xFA94  # word

ADDR_SHOOTER_RAM = 0xE9FA       # $FFFFE9FA, 39 slots x $0C bytes
SHOOTER_RAM_END = 0xEBC2
SHOOTER_MAX = 39
ADDR_FIRST_SHOOTER = 0xF8CA     # word pointer into ShooterObject_RAM

# ShooterObject_RAM direction -> (vx, vy) in px/frame
_SHOOTER_DIR_VEL: tuple[tuple[float, float], ...] = (
    (0.0, -4.0),   # 0: Up
    (4.0, 0.0),    # 1: Right
    (0.0, 4.0),    # 2: Down
    (-4.0, 0.0),   # 3: Left
)

# --- Spatial tensor dimensions ---
GRID_V3_C = 6
GRID_V3_H = 13
GRID_V3_W = 19
GRID_V3_RH = GRID_V3_H // 2     # 6
GRID_V3_RW = GRID_V3_W // 2     # 9
GRID_V3_FLAT = GRID_V3_C * GRID_V3_H * GRID_V3_W  # 6 * 13 * 19 = 1482

# --- 14-action balanced platformer space ---
GEN_V3_ACTION_INDICES: tuple[int, ...] = (
    1,   # 0: RIGHT (controlled walk right)
    2,   # 1: LEFT (controlled walk left)
    3,   # 2: RIGHT+A (sprint / dash right)
    4,   # 3: LEFT+A (sprint / dash left)
    6,   # 4: RIGHT+B (controlled jump right)
    7,   # 5: LEFT+B (controlled jump left)
    8,   # 6: RIGHT+A+B (sprint-jump right)
    9,   # 7: LEFT+A+B (sprint-jump left)
    5,   # 8: B (vertical jump / Skycutter flip / Cyclone lift)
    10,  # 9: DOWN (crouch / drop / telepad)
    11,  # 10: DOWN+RIGHT (crawl right)
    12,  # 11: DOWN+LEFT (crawl left)
    15,  # 12: RIGHT+C (right + helmet special / climb)
    16,  # 13: LEFT+C (left + helmet special / climb)
)
GEN_V3_ACTION_NAMES: tuple[str, ...] = tuple(ACTION_NAMES[i] for i in GEN_V3_ACTION_INDICES)
NUM_GEN_V3_ACTIONS = len(GEN_V3_ACTION_INDICES)  # 14

# Exact Left <-> Right involution map over the 14 actions:
# 0:R<->1:L | 2:R+A<->3:L+A | 4:R+B<->5:L+B | 6:R+A+B<->7:L+A+B | 8:B | 9:D | 10:D+R<->11:D+L | 12:R+C<->13:L+C
MIRROR_V3_ACTION_MAP = np.array([1, 0, 3, 2, 5, 4, 7, 6, 8, 9, 11, 10, 13, 12], dtype=np.int64)
_MIRROR_V3_ACTION_LIST: tuple[int, ...] = tuple(int(x) for x in MIRROR_V3_ACTION_MAP)

# --- Enriched Ego vector layout ---
EGO_V3_BASE = 38
EGO_V3_PREV_ACT_OFFSET = EGO_V3_BASE                          # 38..51 (14 floats)
EGO_V3_PREV_B_IDX = EGO_V3_PREV_ACT_OFFSET + NUM_GEN_V3_ACTIONS  # 52
EGO_V3_PREV_C_IDX = EGO_V3_PREV_B_IDX + 1                        # 53
EGO_V3_OBJ_OFFSET = EGO_V3_PREV_C_IDX + 1                        # 54
MAX_V3_OBJECTS = 10
OBJ_V3_FEAT_DIM = 8
EGO_V3_DIM = EGO_V3_OBJ_OFFSET + MAX_V3_OBJECTS * OBJ_V3_FEAT_DIM  # 54 + 80 = 134
GEN_V3_OBS_DIM = GRID_V3_FLAT + EGO_V3_DIM                         # 1482 + 134 = 1616

# Precomputed ego indices for fast vectorized mirror negation
_NEG_EGO_INDICES: tuple[int, ...] = (
    10,  # kid_vx
    22,  # flag dx / 400
    24,  # flag dx / 48
    26,  # flow_dx
    *[EGO_V3_OBJ_OFFSET + i * OBJ_V3_FEAT_DIM + 0 for i in range(MAX_V3_OBJECTS)],  # odx
    *[EGO_V3_OBJ_OFFSET + i * OBJ_V3_FEAT_DIM + 2 for i in range(MAX_V3_OBJECTS)],  # ovx
)


def layout_crc(ram: np.ndarray) -> int:
    """Fast (~1.6 us) CRC32 of active 68k Level_Layout ($FFFFA652) to detect smashed/changed tiles.

    Environments can cache this integer and recompute gravity-aware BFS only when a breakable,
    vanishing, or prize block actually changes in WRAM.
    """
    wb = u16(ram, ADDR_LEVEL_WIDTH_BLK)
    hb = u16(ram, ADDR_LEVEL_HEIGHT_BLK)
    if not (1 <= wb <= 512 and 1 <= hb <= 250):
        return 0
    nbytes = 2 * wb * hb
    end = ADDR_LEVEL_LAYOUT + nbytes
    if end <= ram.shape[0]:
        view = memoryview(ram)[ADDR_LEVEL_LAYOUT:end]
        return zlib.crc32(view, (wb << 16) ^ hb) & 0xFFFFFFFF
    # Defensive wrap-around path (never hit on valid Mega Drive stages)
    idx = (ADDR_LEVEL_LAYOUT + np.arange(nbytes, dtype=np.int32)) & 0xFFFF
    return zlib.crc32(ram[idx].tobytes(), (wb << 16) ^ hb) & 0xFFFFFFFF


def extract_generalist_v3_obs(
    ram: np.ndarray,
    st: KidState,
    bfs_field: tuple[np.ndarray, int, int] | None = None,
    include_flow_ch: bool = True,
    void_mask: np.ndarray | None = None,
    prev_action: int | None = None,
    prev_b_held: bool = False,
    prev_c_held: bool = False,
) -> np.ndarray:
    """Fast extraction of `(6, 13, 19)` spatial tensor + 134 ego floats (`GEN_V3_OBS_DIM = 1616`)."""
    out = np.zeros(GEN_V3_OBS_DIM, dtype=np.float32)
    grid = out[:GRID_V3_FLAT].reshape(GRID_V3_C, GRID_V3_H, GRID_V3_W)
    ego = out[GRID_V3_FLAT:]

    # --- Ego 0..37 (v2 base layout; absolute coords 28..29 remain strictly zeroed) ---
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
    # Zero absolute (kid_x/W, kid_y/H) coordinates to prevent stage memorisation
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

    # --- Ego 38..53: Previous action one-hot (14) + jump/special button release state ---
    if prev_action is not None and 0 <= prev_action < NUM_GEN_V3_ACTIONS:
        ego[EGO_V3_PREV_ACT_OFFSET + prev_action] = 1.0
    ego[EGO_V3_PREV_B_IDX] = 1.0 if prev_b_held else 0.0
    ego[EGO_V3_PREV_C_IDX] = 1.0 if prev_c_held else 0.0

    # --- Spatial 19x13x6 tile grid (ch0..ch4 from Level_Layout + BFS) ---
    wb = u16(ram, ADDR_LEVEL_WIDTH_BLK)
    hb = u16(ram, ADDR_LEVEL_HEIGHT_BLK)
    kbx = st.kid_x // 16
    kby = st.kid_y // 16
    x_origin_blk = kbx - GRID_V3_RW
    y_origin_blk = kby - GRID_V3_RH

    if 1 <= wb <= 512 and 1 <= hb <= 250:
        ys = np.arange(y_origin_blk, y_origin_blk + GRID_V3_H)
        xs = np.arange(x_origin_blk, x_origin_blk + GRID_V3_W)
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
                    grid[4, iy, ix] = np.clip((cur_d - sub_d) / 16.0, -1.0, 1.0)

        # Paint murder wall threat edge on ch3 if active
        if mw_active:
            mw_rev = u8(ram, ADDR_MURDERWALL_REVERSED) != 0
            if not mw_rev:
                mw_gx = (st.cam_x // 16) - x_origin_blk
                if 0 <= mw_gx < GRID_V3_W:
                    grid[3, :, : mw_gx + 1] = 1.0
            else:
                mw_gx = ((st.cam_x + 320) // 16) - x_origin_blk
                if 0 <= mw_gx < GRID_V3_W:
                    grid[3, :, mw_gx:] = 1.0

    # --- Dynamic objects collected for ch3, ch5, and nearest-10 ego slots ---
    # Each entry: (dist2, odx, ody, ovx, ovy, is_enemy, is_pickup, is_platform_or_other)
    objs: list[tuple[float, float, float, float, float, float, float, float]] = []
    max_dist2 = 360.0 * 360.0

    # 1. Platform_RAM ($FFFFEDBA): moving horizontal/vertical platforms, lifts, soft/trap platforms
    plat_ptr = u16(ram, ADDR_FIRST_PLATFORM)
    seen_plats = 0
    while ADDR_PLATFORM_RAM <= plat_ptr <= PLATFORM_RAM_END and seen_plats < PLATFORM_MAX:
        seen_plats += 1
        px = s16(ram, plat_ptr + 0x02)
        py = s16(ram, plat_ptr + 0x06)
        pw = u16(ram, plat_ptr + 0x1A)
        ph = u16(ram, plat_ptr + 0x1C)
        # Clamp width/height defensively in case of uninitialized slot
        pw_c = min(pw, 255)
        ph_c = min(ph, 255)
        cx = float(px) + 0.5 * float(pw_c)
        cy = float(py) + 0.5 * float(ph_c)
        odx = cx - float(st.kid_x)
        ody = cy - float(st.kid_y)
        dist2 = odx * odx + ody * ody
        if dist2 < max_dist2:
            pvx = float(s16(ram, plat_ptr + 0x0A))
            pvy = float(s16(ram, plat_ptr + 0x0E))
            objs.append((dist2, odx, ody, pvx, pvy, 0.0, 0.0, 1.0))

        # Rasterise full tile footprint of platform onto ch5 = +1.0
        gx0 = max(0, (px // 16) - x_origin_blk)
        gx1 = min(GRID_V3_W - 1, ((px + pw_c) // 16) - x_origin_blk)
        gy0 = max(0, (py // 16) - y_origin_blk)
        gy1 = min(GRID_V3_H - 1, ((py + ph_c) // 16) - y_origin_blk)
        if gx0 <= gx1 and gy0 <= gy1:
            grid[5, gy0 : gy1 + 1, gx0 : gx1 + 1] = 1.0

        nxt_plat = u16(ram, plat_ptr)
        if nxt_plat == plat_ptr or nxt_plat == 0:
            break
        plat_ptr = nxt_plat

    # 2. GfxObject_RAM ($FFFF2448): enemies, bosses, clouds, pickups, exit flag, projectiles
    kid_ptr = u32(ram, ADDR_KID_GFX_OBJ)
    ptr = u32(ram, ADDR_FIRST_GFX_OBJ)
    seen = 0
    while 0xFFFF2448 <= ptr <= 0xFFFF3B20 and seen < GFX_OBJ_MAX:
        seen += 1
        if ptr != kid_ptr:
            slot_class = u16(ram, ptr + 0x08)
            meta = u16(ram, ptr + 0x3A)
            oid = meta & 0xFF
            ox = s16(ram, ptr + 0x1A)
            oy = s16(ram, ptr + 0x1E)
            # Filter HUD/background/spawn anchors and non-interactive meta==0 effects
            if not (ox == 0 and oy == 0) and slot_class != 0 and not (slot_class == 4 and oid == 0):
                odx = float(ox - st.kid_x)
                ody = float(oy - st.kid_y)
                dist2 = odx * odx + ody * ody
                if dist2 < max_dist2:
                    ovx = float(s16(ram, ptr + 0x26))
                    ovy = float(s16(ram, ptr + 0x2A))

                    is_flag = oid == 0xA0
                    is_pickup = (
                        is_flag
                        or (slot_class == 4 and (0x60 <= oid <= 0x9F or 0x40 <= oid <= 0x44))
                    )
                    is_enemy_proj = slot_class == 3
                    is_kid_proj = slot_class == 1
                    is_enemy = (slot_class == 2) or is_enemy_proj

                    is_platform_or_other = (not is_enemy) and (not is_pickup)
                    if is_enemy or is_pickup or is_platform_or_other:
                        objs.append(
                            (
                                dist2,
                                odx,
                                ody,
                                ovx,
                                ovy,
                                1.0 if is_enemy else 0.0,
                                1.0 if is_pickup else 0.0,
                                1.0 if is_platform_or_other else 0.0,
                            )
                        )
                        gx = (ox // 16) - x_origin_blk
                        gy = (oy // 16) - y_origin_blk
                        if 0 <= gx < GRID_V3_W and 0 <= gy < GRID_V3_H:
                            if is_flag:
                                grid[3, gy, gx] = -1.0
                            elif is_pickup:
                                if grid[3, gy, gx] <= 0.0:
                                    grid[3, gy, gx] = -0.75
                            elif is_enemy_proj:
                                grid[3, gy, gx] = max(float(grid[3, gy, gx]), 0.75)
                                grid[5, gy, gx] = max(float(grid[5, gy, gx]), 0.5)
                            elif is_enemy:
                                grid[3, gy, gx] = max(float(grid[3, gy, gx]), 0.75)
                                # Stormy Cloud (0x0E) & airborne cloud sprites also register on ch5
                                if (oid & 0x7F) == 0x0E:
                                    grid[5, gy, gx] = max(float(grid[5, gy, gx]), 0.5)
                            elif is_kid_proj:
                                grid[5, gy, gx] = max(float(grid[5, gy, gx]), 0.5)
                            else:
                                # Other interactive non-enemy/non-pickup GfxObject
                                grid[5, gy, gx] = 1.0
        nxt = u32(ram, ptr)
        if nxt == ptr or nxt == 0:
            break
        ptr = nxt

    # 3. ShooterObject_RAM ($FFFFE9FA): active shooter-block wall bullets
    sh_ptr = u16(ram, ADDR_FIRST_SHOOTER)
    seen_sh = 0
    while ADDR_SHOOTER_RAM <= sh_ptr <= SHOOTER_RAM_END and seen_sh < SHOOTER_MAX:
        seen_sh += 1
        sx = s16(ram, sh_ptr + 0x02)
        sy = s16(ram, sh_ptr + 0x04)
        odx = float(sx - st.kid_x)
        ody = float(sy - st.kid_y)
        dist2 = odx * odx + ody * ody
        if dist2 < max_dist2:
            sdir = u16(ram, sh_ptr + 0x06)
            svx, svy = _SHOOTER_DIR_VEL[sdir] if sdir < 4 else (0.0, 0.0)
            objs.append((dist2, odx, ody, svx, svy, 1.0, 0.0, 0.0))
            gx = (sx // 16) - x_origin_blk
            gy = (sy // 16) - y_origin_blk
            if 0 <= gx < GRID_V3_W and 0 <= gy < GRID_V3_H:
                grid[3, gy, gx] = max(float(grid[3, gy, gx]), 0.75)
                grid[5, gy, gx] = max(float(grid[5, gy, gx]), 0.5)
        nxt_sh = u16(ram, sh_ptr + 0x0A)
        if nxt_sh == sh_ptr or nxt_sh == 0:
            break
        sh_ptr = nxt_sh

    # Pack nearest 10 dynamic objects into ego[54..133]
    objs.sort(key=lambda t: t[0])
    for i, (_, odx, ody, ovx, ovy, is_enemy, is_pickup, is_plat_other) in enumerate(objs[:MAX_V3_OBJECTS]):
        b = EGO_V3_OBJ_OFFSET + i * OBJ_V3_FEAT_DIM
        ego[b + 0] = np.clip(odx / 200.0, -2.0, 2.0)
        ego[b + 1] = np.clip(ody / 200.0, -2.0, 2.0)
        ego[b + 2] = np.clip(ovx / 8.0, -2.0, 2.0)
        ego[b + 3] = np.clip(ovy / 8.0, -2.0, 2.0)
        ego[b + 4] = is_enemy
        ego[b + 5] = is_pickup
        ego[b + 6] = is_plat_other
        ego[b + 7] = 1.0

    return out


@overload
def mirror_v3_batch(
    obs: torch.Tensor,
    actions: torch.Tensor | None = None,
    skip_murder_wall: bool = True,
) -> tuple[torch.Tensor, torch.Tensor | None]: ...


@overload
def mirror_v3_batch(
    obs: np.ndarray,
    actions: np.ndarray | None = None,
    skip_murder_wall: bool = True,
) -> tuple[np.ndarray, np.ndarray | None]: ...


def mirror_v3_batch(
    obs: torch.Tensor | np.ndarray,
    actions: torch.Tensor | np.ndarray | None = None,
    skip_murder_wall: bool = True,
) -> tuple[torch.Tensor | np.ndarray, torch.Tensor | np.ndarray | None]:
    """Exact Left<->Right horizontal mirror augmentation for v3 observations and actions.

    Accepts either `torch.Tensor` or `np.ndarray` of shape `(B, 1616)` or `(B, T, 1616)`
    and matching `actions` of shape `(B,)` or `(B, T)` (or `None`).
    Satisfies exact involution: `mirror(mirror(obs, act)) == (obs, act)` to `< 1e-6`.
    When `skip_murder_wall=True`, samples with Murder Wall active (`ego[..., 36] >= 0.5`)
    are left untouched (also an exact involution).
    """
    if isinstance(obs, torch.Tensor):
        return _mirror_v3_torch(obs, actions, skip_murder_wall=skip_murder_wall)
    return _mirror_v3_numpy(obs, actions, skip_murder_wall=skip_murder_wall)


def _mirror_v3_torch(
    obs: torch.Tensor,
    actions: torch.Tensor | np.ndarray | None,
    skip_murder_wall: bool,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    orig_shape = obs.shape
    if obs.ndim not in (2, 3) or orig_shape[-1] != GEN_V3_OBS_DIM:
        raise ValueError(f"Expected obs shape (B, {GEN_V3_OBS_DIM}) or (B, T, {GEN_V3_OBS_DIM}), got {orig_shape}")

    obs_flat = obs.reshape(-1, GEN_V3_OBS_DIM).clone()
    act_t: torch.Tensor | None = None
    act_flat: torch.Tensor | None = None
    if actions is not None:
        act_t = actions.clone() if isinstance(actions, torch.Tensor) else torch.as_tensor(actions, device=obs.device)
        act_flat = act_t.reshape(-1).clone()

    if skip_murder_wall:
        mask = obs_flat[:, GRID_V3_FLAT + 36] < 0.5
        if not bool(mask.any().item()):
            return obs_flat.reshape(orig_shape), (act_flat.reshape(act_t.shape) if (act_flat is not None and act_t is not None) else None)
        idx = torch.nonzero(mask, as_tuple=True)[0]
    else:
        idx = None

    if idx is None:
        g = obs_flat[:, :GRID_V3_FLAT].reshape(-1, GRID_V3_C, GRID_V3_H, GRID_V3_W)
        obs_flat[:, :GRID_V3_FLAT] = torch.flip(g, dims=[-1]).reshape(-1, GRID_V3_FLAT)

        e = obs_flat[:, GRID_V3_FLAT:]
        neg_idx = torch.tensor(_NEG_EGO_INDICES, dtype=torch.long, device=obs.device)
        e[:, neg_idx] = -e[:, neg_idx]
        e[:, 18] = 1.0 - e[:, 18]
        perm = torch.tensor(_MIRROR_V3_ACTION_LIST, dtype=torch.long, device=obs.device)
        e[:, EGO_V3_PREV_ACT_OFFSET : EGO_V3_PREV_ACT_OFFSET + NUM_GEN_V3_ACTIONS] = e[
            :, EGO_V3_PREV_ACT_OFFSET : EGO_V3_PREV_ACT_OFFSET + NUM_GEN_V3_ACTIONS
        ][:, perm]

        if act_flat is not None:
            act_flat = perm[act_flat.long()].to(act_flat.dtype)
    else:
        g = obs_flat[idx, :GRID_V3_FLAT].reshape(-1, GRID_V3_C, GRID_V3_H, GRID_V3_W)
        obs_flat[idx, :GRID_V3_FLAT] = torch.flip(g, dims=[-1]).reshape(-1, GRID_V3_FLAT)

        e = obs_flat[idx, GRID_V3_FLAT:]
        neg_idx = torch.tensor(_NEG_EGO_INDICES, dtype=torch.long, device=obs.device)
        e[:, neg_idx] = -e[:, neg_idx]
        e[:, 18] = 1.0 - e[:, 18]
        perm = torch.tensor(_MIRROR_V3_ACTION_LIST, dtype=torch.long, device=obs.device)
        e[:, EGO_V3_PREV_ACT_OFFSET : EGO_V3_PREV_ACT_OFFSET + NUM_GEN_V3_ACTIONS] = e[
            :, EGO_V3_PREV_ACT_OFFSET : EGO_V3_PREV_ACT_OFFSET + NUM_GEN_V3_ACTIONS
        ][:, perm]
        obs_flat[idx, GRID_V3_FLAT:] = e

        if act_flat is not None:
            act_flat[idx] = perm[act_flat[idx].long()].to(act_flat.dtype)

    out_obs = obs_flat.reshape(orig_shape)
    out_act = act_flat.reshape(act_t.shape) if (act_flat is not None and act_t is not None) else None
    return out_obs, out_act


def _mirror_v3_numpy(
    obs: np.ndarray,
    actions: np.ndarray | torch.Tensor | None,
    skip_murder_wall: bool,
) -> tuple[np.ndarray, np.ndarray | None]:
    orig_shape = obs.shape
    if obs.ndim not in (2, 3) or orig_shape[-1] != GEN_V3_OBS_DIM:
        raise ValueError(f"Expected obs shape (B, {GEN_V3_OBS_DIM}) or (B, T, {GEN_V3_OBS_DIM}), got {orig_shape}")

    obs_flat = obs.reshape(-1, GEN_V3_OBS_DIM).copy()
    act_arr: np.ndarray | None = None
    act_flat: np.ndarray | None = None
    if actions is not None:
        act_arr = actions.detach().cpu().numpy() if isinstance(actions, torch.Tensor) else np.asarray(actions)
        act_flat = act_arr.reshape(-1).copy()

    if skip_murder_wall:
        can_flip = obs_flat[:, GRID_V3_FLAT + 36] < 0.5
        if not np.any(can_flip):
            return obs_flat.reshape(orig_shape), (act_flat.reshape(act_arr.shape) if (act_flat is not None and act_arr is not None) else None)
        idx = np.where(can_flip)[0]
    else:
        idx = None

    neg_idx = np.asarray(_NEG_EGO_INDICES, dtype=np.intp)
    if idx is None:
        g = obs_flat[:, :GRID_V3_FLAT].reshape(-1, GRID_V3_C, GRID_V3_H, GRID_V3_W)
        obs_flat[:, :GRID_V3_FLAT] = g[:, :, :, ::-1].reshape(-1, GRID_V3_FLAT)

        e = obs_flat[:, GRID_V3_FLAT:]
        e[:, neg_idx] = -e[:, neg_idx]
        e[:, 18] = 1.0 - e[:, 18]
        e[:, EGO_V3_PREV_ACT_OFFSET : EGO_V3_PREV_ACT_OFFSET + NUM_GEN_V3_ACTIONS] = e[
            :, EGO_V3_PREV_ACT_OFFSET : EGO_V3_PREV_ACT_OFFSET + NUM_GEN_V3_ACTIONS
        ][:, MIRROR_V3_ACTION_MAP]

        if act_flat is not None:
            act_flat = MIRROR_V3_ACTION_MAP[act_flat].astype(act_flat.dtype, copy=False)
    else:
        g = obs_flat[idx, :GRID_V3_FLAT].reshape(-1, GRID_V3_C, GRID_V3_H, GRID_V3_W)
        obs_flat[idx, :GRID_V3_FLAT] = g[:, :, :, ::-1].reshape(-1, GRID_V3_FLAT)

        e = obs_flat[idx, GRID_V3_FLAT:]
        e[:, neg_idx] = -e[:, neg_idx]
        e[:, 18] = 1.0 - e[:, 18]
        e[:, EGO_V3_PREV_ACT_OFFSET : EGO_V3_PREV_ACT_OFFSET + NUM_GEN_V3_ACTIONS] = e[
            :, EGO_V3_PREV_ACT_OFFSET : EGO_V3_PREV_ACT_OFFSET + NUM_GEN_V3_ACTIONS
        ][:, MIRROR_V3_ACTION_MAP]
        obs_flat[idx, GRID_V3_FLAT:] = e

        if act_flat is not None:
            act_flat[idx] = MIRROR_V3_ACTION_MAP[act_flat[idx]].astype(act_flat.dtype, copy=False)

    out_obs = obs_flat.reshape(orig_shape)
    out_act = act_flat.reshape(act_arr.shape) if (act_flat is not None and act_arr is not None) else None
    return out_obs, out_act

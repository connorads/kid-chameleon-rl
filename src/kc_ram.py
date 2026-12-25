"""68k WRAM helpers for Kid Chameleon (Genesis Plus GX / stable-retro).

Genesis Plus GX stores 68k Work RAM ($FFFF0000-$FFFFFFFF) byte-swapped per
16-bit word in `env.get_ram()`.
- u16(addr): little-endian within the 2-byte word at `addr & 0xFFFF`
- u32(addr): high word at `addr`, low word at `addr + 2` (each word LE)
- u8(addr):  at `(addr & 0xFFFF) ^ 1`
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np

# Key 68k WRAM addresses from sonicretro/kid-chameleon-disasm/variables.asm
ADDR_GFX_OBJ_RAM = 0x2448       # $FFFF2448, 0x4C bytes per slot (0x4D slots)
GFX_OBJ_STRIDE = 0x4C
GFX_OBJ_MAX = 0x4D

ADDR_LEVEL_LAYOUT = 0xA652      # $FFFFA652, 16 bits per block cell
ADDR_FRAME_COUNTER = 0xF808     # word
ADDR_CAMERA_X = 0xF81C          # long 16.16
ADDR_CAMERA_Y = 0xF820          # long 16.16
ADDR_FIRST_GFX_OBJ = 0xF858     # long
ADDR_NUM_GFX_OBJS = 0xF85C      # word
ADDR_KID_GFX_OBJ = 0xF85E       # long pointer into GfxObject_RAM
ADDR_LEVEL_WIDTH_PX = 0xF89A    # word
ADDR_LEVEL_WIDTH_BLK = 0xF89E   # word
ADDR_LEVEL_HEIGHT_PX = 0xF8A0   # word
ADDR_LEVEL_HEIGHT_BLK = 0xF8A4  # word
ADDR_NUM_ENEMIES = 0xFA06       # word
ADDR_KID_INVULN = 0xFA2B        # byte
ADDR_KID_X_LAST = 0xFA2C        # word
ADDR_KID_Y_LAST = 0xFA2E        # word
ADDR_CHAR_MOVEMENT = 0xFA56     # word (0=stand,1=crawl,2=walk,3=jump,4=climb,6=slope)
ADDR_JUST_DAMAGED = 0xFA73      # byte
ADDR_TELEPAD_TIMER = 0xFA70     # word
ADDR_GAME_MODE = 0xFBCA         # word (0x08=TitleCard, 0x0C=InGame, 0x30=EndSequence)
ADDR_TIME_SEC_LO = 0xFC1E       # word
ADDR_TIME_SEC_HI = 0xFC20       # word
ADDR_TIME_MIN = 0xFC22          # word
ADDR_FLAG_X = 0xFC2E            # word
ADDR_FLAG_Y = 0xFC30            # word
ADDR_LIVES = 0xFC3E             # word
ADDR_HP = 0xFC40                # word
ADDR_DIAMONDS = 0xFC42          # word
ADDR_LEVEL_ID = 0xFC44          # word
ADDR_HELMET = 0xFC46            # word (0..9)
ADDR_SCORE = 0xFC4C             # long

GAME_MODE_TITLECARD = 0x08
GAME_MODE_INGAME = 0x0C
GAME_MODE_ENDSEQUENCE = 0x30

LEVEL_BLW1 = 0x00
LEVEL_BLW2 = 0x01
LEVEL_FINAL_MARATHON = 0x32
LEVEL_PLETHORA = 0x33
BOSS_LEVELS = (0x10, 0x1E, 0x2A, 0x33)


def u16(ram: np.ndarray, addr: int) -> int:
    o = addr & 0xFFFF
    return int(ram[o]) | (int(ram[o + 1]) << 8)


def s16(ram: np.ndarray, addr: int) -> int:
    v = u16(ram, addr)
    return v - 65536 if v >= 32768 else v


def u32(ram: np.ndarray, addr: int) -> int:
    return (u16(ram, addr) << 16) | u16(ram, addr + 2)


def u8(ram: np.ndarray, addr: int) -> int:
    return int(ram[(addr & 0xFFFF) ^ 1])


@dataclass(slots=True)
class KidState:
    game_mode: int
    level_id: int
    helmet: int
    lives: int
    hp: int
    diamonds: int
    score: int
    kid_x: int
    kid_y: int
    kid_vx: int
    kid_vy: int
    cam_x: int
    cam_y: int
    flag_x: int
    flag_y: int
    level_w_px: int
    level_h_px: int
    movement: int
    telepad_timer: int
    num_enemies: int
    boss_hp: int
    time_seconds: int
    frame_counter: int
    kid_alive: bool
    kid_meta: int

    @property
    def is_ending(self) -> bool:
        return self.game_mode == GAME_MODE_ENDSEQUENCE

    @property
    def in_game(self) -> bool:
        return self.game_mode == GAME_MODE_INGAME

    @property
    def is_level_clear(self) -> bool:
        return self.kid_alive and self.kid_meta == 0xA0


def read_boss_hp(ram: np.ndarray, level_id: int) -> int:
    """Return remaining boss HP on boss levels.

    Plethora (Heady Metal, 0x33): main GfxObject pointer lives at $FFFFFB72,
    hit counter at +$3E counts 0 -> 37 ($25), then death wobble countdown at +$40.
    Other bosses (0x10, 0x1E, 0x2A): sum current_hp (+$44) across boss GfxObjects.
    """
    if level_id not in BOSS_LEVELS:
        return 0
    if level_id == LEVEL_PLETHORA:
        hm_ptr = u32(ram, 0xFB72)
        if 0xFFFF2448 <= hm_ptr <= 0xFFFF3B20:
            hits = u16(ram, hm_ptr + 0x3E)
            if hits < 37:
                return 37 - hits
            return 0
        return 37
    ptr = u32(ram, ADDR_FIRST_GFX_OBJ)
    total = 0
    seen = 0
    while 0xFFFF2448 <= ptr <= 0xFFFF3B20 and seen < GFX_OBJ_MAX:
        seen += 1
        meta = u16(ram, ptr + 0x3A)
        obj_id = meta & 0x7F
        hp = u16(ram, ptr + 0x44)
        # Boss object IDs (hex): 0x20=Heady Metal, 0x22=Shishkaboss, 0x23=Boomerang, 0x24=Bagel
        if obj_id in (0x20, 0x22, 0x23, 0x24) and 0 < hp < 500:
            total += hp
        nxt = u32(ram, ptr)
        if nxt == ptr or nxt == 0:
            break
        ptr = nxt
    return total


def read_heady_pos(ram: np.ndarray) -> tuple[int, int, int]:
    """Return signed (x, y) and death_timer for Heady Metal main object at $FFFFFB72."""
    hm_ptr = u32(ram, 0xFB72)
    if 0xFFFF2448 <= hm_ptr <= 0xFFFF3B20:
        return s16(ram, hm_ptr + 0x1A), s16(ram, hm_ptr + 0x1E), u16(ram, hm_ptr + 0x40)
    return 256, 128, 450


def read_state(ram: np.ndarray) -> KidState:
    game_mode = u16(ram, ADDR_GAME_MODE)
    level_id = u16(ram, ADDR_LEVEL_ID)
    kid_ptr = u32(ram, ADDR_KID_GFX_OBJ)
    kid_alive = 0xFFFF2448 <= kid_ptr <= 0xFFFF3B20
    if kid_alive:
        kid_x = u16(ram, kid_ptr + 0x1A)
        kid_y = u16(ram, kid_ptr + 0x1E)
        kid_vx = s16(ram, kid_ptr + 0x26)
        kid_vy = s16(ram, kid_ptr + 0x2A)
        kid_meta = u16(ram, kid_ptr + 0x3A)
    else:
        kid_x = u16(ram, ADDR_KID_X_LAST)
        kid_y = u16(ram, ADDR_KID_Y_LAST)
        kid_vx = 0
        kid_vy = 0
        kid_meta = 0

    t_min = u16(ram, ADDR_TIME_MIN)
    t_sec = u16(ram, ADDR_TIME_SEC_HI) * 10 + u16(ram, ADDR_TIME_SEC_LO)
    return KidState(
        game_mode=game_mode,
        level_id=level_id,
        helmet=u16(ram, ADDR_HELMET),
        lives=u16(ram, ADDR_LIVES),
        hp=u16(ram, ADDR_HP),
        diamonds=u16(ram, ADDR_DIAMONDS),
        score=u32(ram, ADDR_SCORE),
        kid_x=kid_x,
        kid_y=kid_y,
        kid_vx=kid_vx,
        kid_vy=kid_vy,
        cam_x=u16(ram, ADDR_CAMERA_X),
        cam_y=u16(ram, ADDR_CAMERA_Y),
        flag_x=u16(ram, ADDR_FLAG_X),
        flag_y=u16(ram, ADDR_FLAG_Y),
        level_w_px=u16(ram, ADDR_LEVEL_WIDTH_PX),
        level_h_px=u16(ram, ADDR_LEVEL_HEIGHT_PX),
        movement=u16(ram, ADDR_CHAR_MOVEMENT),
        telepad_timer=u16(ram, ADDR_TELEPAD_TIMER),
        num_enemies=u16(ram, ADDR_NUM_ENEMIES),
        boss_hp=read_boss_hp(ram, level_id),
        time_seconds=t_min * 60 + t_sec,
        frame_counter=u16(ram, ADDR_FRAME_COUNTER),
        kid_alive=kid_alive,
        kid_meta=kid_meta,
    )

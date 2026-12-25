"""Build a verified multi-stage savestate pool (16 training + 6 strictly unseen held-out stages).

Uses the 68k WRAM Scoreboard->TitleCard level loader (`Current_LevelID` $FFFFFC44 and
`Player_1_LevelID` $FFFFFC5A) on stock `KidChameleon-Genesis-v0` so every stage starts
cleanly on frame 1 of gameplay with authentic ROM level geometry, enemies, and blocks.
Also verifies native `Kid_Transform` (`$FFFFFBD0` / `$FFFFFBCF`) across all 10 helmets.
"""
from __future__ import annotations

import heapq
import json
import zlib
from pathlib import Path

import numpy as np
import stable_retro as retro

from src.actions import ACTION_START, ACTION_TABLE
from src.kc_ram import (
    ADDR_LEVEL_HEIGHT_BLK,
    ADDR_LEVEL_LAYOUT,
    ADDR_LEVEL_WIDTH_BLK,
    KidState,
    read_state,
    u8,
    u16,
)

WRAM_OFFSET_IN_STATE = 16
ADDR_CURRENT_LEVEL_ID = 0xFC44
ADDR_PLAYER1_LEVEL_ID = 0xFC5A
ADDR_HELMET_AVAIL = 0xFBD0
ADDR_CHECK_HELMET = 0xFBCF
ADDR_MURDERWALL_FLAG = 0xFAC1

HELMET_NAMES: dict[int, str] = {
    0: "The Kid",
    1: "Skycutter",
    2: "Cyclone",
    3: "Red Stealth",
    4: "Eyeclops",
    5: "Juggernaut",
    6: "Iron Knight",
    7: "Berzerker",
    8: "Maniaxe",
    9: "Micromax",
}

TRAIN_STAGES: list[tuple[int, str, str]] = [
    (0x00, "Blue Lake Woods 1", "forest"),
    (0x01, "Blue Lake Woods 2", "forest"),
    (0x05, "Under Skull Mountain 2", "cave"),
    (0x07, "Isle of the Lion Lord", "island"),
    (0x09, "Hills of the Warrior 2", "hills"),
    (0x0A, "Wind City", "city"),
    (0x0B, "Sinister Sewers", "cave"),
    (0x0F, "Stormwalk Mountain", "mountain"),
    (0x14, "Devil's March 2", "swamp"),
    (0x19, "Madmaze Mountain", "mountain"),
    (0x1A, "The Deadly Skyscrapers", "city"),
    (0x1B, "Skydragon Castle 1", "sky"),
    (0x1F, "Woods of Despair 1", "forest"),
    (0x23, "Lion's Den", "island"),
    (0x25, "Wind Castles 2", "sky"),
    (0x2F, "Beneath the Twisted Hills", "hills"),
]

UNSEEN_STAGES: list[tuple[int, str, str]] = [
    (0x06, "Under Skull Mountain 3", "cave"),
    (0x0D, "The Crystal Crags 2", "ice"),
    (0x11, "The Whispering Woods 1", "forest"),
    (0x1C, "Skydragon Castle 2", "sky"),
    (0x20, "Woods of Despair 2", "forest"),
    (0x28, "The Nightmare Peaks 1", "mountain"),
]


def patch_wram_u16(blob: bytearray, addr: int, val: int, wram_off: int = WRAM_OFFSET_IN_STATE) -> None:
    o = wram_off + (addr & 0xFFFF)
    blob[o] = val & 0xFF
    blob[o + 1] = (val >> 8) & 0xFF


def patch_wram_u8(blob: bytearray, addr: int, val: int, wram_off: int = WRAM_OFFSET_IN_STATE) -> None:
    o = wram_off + ((addr & 0xFFFF) ^ 1)
    blob[o] = val & 0xFF


def compute_bfs_field(ram: np.ndarray, st: KidState) -> tuple[np.ndarray, int, int] | None:
    """Compute Dijkstra shortest-path distance grid (in tile units) to the exit flag."""
    if st.flag_x <= 0 or st.flag_y <= 0:
        return None
    w_blk = u16(ram, ADDR_LEVEL_WIDTH_BLK)
    h_blk = u16(ram, ADDR_LEVEL_HEIGHT_BLK)
    if not (1 <= w_blk <= 512 and 1 <= h_blk <= 200):
        return None

    ys = np.arange(h_blk)[:, None]
    xs = np.arange(w_blk)[None, :]
    offs = (ADDR_LEVEL_LAYOUT + 2 * (ys * w_blk + xs)) & 0xFFFF
    cells = ram[offs].astype(np.uint16) | (ram[(offs + 1) & 0xFFFF].astype(np.uint16) << 8)
    col = (cells >> 12) & 0x7
    blk = (cells >> 8) & 0xF

    # True solid terrain (col==6, blk==0) = 2000; true hazard (col==7) = 500;
    # interactive/breakable/special blocks (blk 1..11) = 4; open air & slopes = 1.
    cost = np.ones((h_blk, w_blk), dtype=np.int16)
    cost[(col == 6) & (blk == 0)] = 2000
    cost[col == 7] = 500
    cost[(blk != 0) & (blk != 12)] = 4

    fx = min(w_blk - 1, max(0, st.flag_x // 16))
    fy = min(h_blk - 1, max(0, st.flag_y // 16))
    dist = np.full((h_blk, w_blk), 1_000_000, dtype=np.int32)
    dist[fy, fx] = 0
    pq: list[tuple[int, int, int]] = [(0, fy, fx)]
    # Seed telepads (blk == 12) at distance 600 so multi-room stages route cleanly to telepads first
    tp_ys, tp_xs = np.where(blk == 12)
    for ty, tx in zip(tp_ys.tolist(), tp_xs.tolist()):
        if dist[ty, tx] > 600:
            dist[ty, tx] = 600
            heapq.heappush(pq, (600, ty, tx))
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
    return dist, w_blk, h_blk


def main() -> None:
    out_dir = Path("archives/multistage_pool")
    out_dir.mkdir(parents=True, exist_ok=True)

    env = retro.make("KidChameleon-Genesis-v0", state="BlueLakeWoods1", render_mode=None)
    env.reset()
    noop = np.zeros(12, dtype=np.int8)
    start_btn = ACTION_TABLE[ACTION_START]

    # Verify WRAM offset in state blob once
    for _ in range(200):
        env.step(noop)
        st0 = read_state(env.get_ram())
        if st0.in_game and st0.kid_alive and st0.kid_x > 0:
            break
    # Settle Kid cleanly on ground
    for _ in range(15):
        env.step(noop)
    blw1_state = env.em.get_state()
    ram0 = env.get_ram()
    assert blw1_state[WRAM_OFFSET_IN_STATE : WRAM_OFFSET_IN_STATE + 64] == ram0[:64].tobytes(), (
        "Unexpected WRAM offset in Genesis Plus GX savestate"
    )

    # Replay BLW1 clear trace to grab exact Scoreboard -> TitleCard snapshot
    trace = json.load(open("archives/main_route_tp/stage_01/level_0x01_trace.json"))["trace"]
    env.reset()
    for a_idx, cnt in trace:
        btn = ACTION_TABLE[a_idx]
        for _ in range(cnt):
            env.step(btn)
            if read_state(env.get_ram()).level_id == 1:
                break
        if read_state(env.get_ram()).level_id == 1:
            break
    snap_trans = env.em.get_state()

    manifest: dict[str, list[dict]] = {"train": [], "unseen": []}
    for split, stages in (("train", TRAIN_STAGES), ("unseen", UNSEEN_STAGES)):
        print(f"\n=== Building {split.upper()} split ({len(stages)} stages) ===")
        for lid, name, biome in stages:
            if lid == 0x00:
                env.em.set_state(blw1_state)
            else:
                b = bytearray(snap_trans)
                patch_wram_u16(b, ADDR_CURRENT_LEVEL_ID, lid)
                patch_wram_u16(b, ADDR_PLAYER1_LEVEL_ID, lid)
                env.em.set_state(bytes(b))
                ok = False
                for f in range(500):
                    env.step(start_btn if (f % 20 == 10) else noop)
                    s = read_state(env.get_ram())
                    if s.in_game and s.kid_alive and s.kid_x > 0:
                        ok = True
                        break
                if not ok:
                    raise RuntimeError(f"Failed to load stage 0x{lid:02X} ({name})")
                # Settle 15 frames on spawn ledge so Kid stands cleanly before snapshot
                for _ in range(15):
                    env.step(noop)

            state_bytes = env.em.get_state()
            ram = env.get_ram()
            st = read_state(ram)
            assert st.in_game and st.kid_alive and st.level_id == lid, (
                f"Stage 0x{lid:02X} invalid after settle: {st}"
            )
            bfs_res = compute_bfs_field(ram, st)
            assert bfs_res is not None, f"Stage 0x{lid:02X} missing valid flag/BFS"
            dist, w_blk, h_blk = bfs_res
            kx = min(w_blk - 1, max(0, st.kid_x // 16))
            ky = min(h_blk - 1, max(0, st.kid_y // 16))
            start_bfs = int(dist[ky, kx])
            murder_wall = bool(u8(ram, ADDR_MURDERWALL_FLAG) != 0)

            fname = f"{split}_0x{lid:02X}.state.zlib"
            (out_dir / fname).write_bytes(zlib.compress(state_bytes, level=3))

            entry = {
                "level_id": lid,
                "hex_id": f"0x{lid:02X}",
                "name": name,
                "biome": biome,
                "state_file": fname,
                "width_px": st.level_w_px,
                "height_px": st.level_h_px,
                "kid_x": st.kid_x,
                "kid_y": st.kid_y,
                "flag_x": st.flag_x,
                "flag_y": st.flag_y,
                "start_bfs": start_bfs,
                "murder_wall": murder_wall,
            }
            manifest[split].append(entry)
            print(
                f"  0x{lid:02X} {name:24s} [{biome:8s}] {st.level_w_px:4d}x{st.level_h_px:<4d} "
                f"kid=({st.kid_x:4d},{st.kid_y:4d}) flag=({st.flag_x:4d},{st.flag_y:4d}) bfs={start_bfs:4d}"
            )

    # Verify clean helmet transform on 3 diverse stages (forest, mountain, desert)
    print("\n=== Verifying Kid_Transform (helmets 1..9) on sample stages ===")
    for test_entry in (manifest["train"][0], manifest["train"][2], manifest["unseen"][0]):
        raw = zlib.decompress((out_dir / test_entry["state_file"]).read_bytes())
        ok_helmets = []
        for h in range(1, 10):
            b = bytearray(raw)
            patch_wram_u16(b, ADDR_HELMET_AVAIL, h)
            patch_wram_u8(b, ADDR_CHECK_HELMET, 0xFF)
            env.em.set_state(bytes(b))
            for _ in range(36):
                env.step(noop)
            s = read_state(env.get_ram())
            if s.helmet == h and s.kid_alive and s.in_game:
                ok_helmets.append(h)
        print(f"  {test_entry['hex_id']} {test_entry['name']:24s}: {len(ok_helmets)}/9 helmets OK ({ok_helmets})")

    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    env.close()
    print(f"\nSaved {len(manifest['train'])} train + {len(manifest['unseen'])} unseen stages to {out_dir}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Build the locked 52-stage stratified Kid Chameleon Generalist Benchmark.

Scans all main-campaign ROM stages (0x00..0x47, excluding bosses and no-flag telepad-only
rooms), verifies authentic frame-1 gameplay states + gravity-aware platformer BFS, and
creates a strictly stratified split:
- 36 Training Stages (ordered by difficulty tier for progressive curriculum learning)
- 16 Strictly Held-Out Unseen Test Stages (stratified across direct/vertical/hard/gated)

Outputs:
  archives/generalist_bench/manifest.json
  archives/generalist_bench/{train,unseen}_0xXX.state.zlib
"""
from __future__ import annotations

import json
import zlib
from pathlib import Path

import numpy as np
import stable_retro as retro

from scripts.build_multistage_pool import (
    ADDR_CURRENT_LEVEL_ID,
    ADDR_MURDERWALL_FLAG,
    ADDR_PLAYER1_LEVEL_ID,
    patch_wram_u16,
)
from src.actions import ACTION_START, ACTION_TABLE
from src.kc_ram import BOSS_LEVELS, read_state, u8
from src.platformer_bfs import compute_gravity_bfs

# Known Kid Chameleon stage names for clean reporting (falls back to Stage 0xXX)
STAGE_NAMES: dict[int, str] = {
    0x00: "Blue Lake Woods 1",
    0x01: "Blue Lake Woods 2",
    0x02: "Highwater Pass 1",
    0x03: "Highwater Pass 2",
    0x04: "Under Skull Mountain 1",
    0x05: "Under Skull Mountain 2",
    0x06: "Under Skull Mountain 3",
    0x07: "Isle of the Lion Lord",
    0x08: "Hills of the Warrior 1",
    0x09: "Hills of the Warrior 2",
    0x0A: "Wind City",
    0x0B: "Sinister Sewers",
    0x0C: "The Crystal Crags 1",
    0x0D: "The Crystal Crags 2",
    0x0E: "Dragonspike Mountain",
    0x0F: "Stormwalk Mountain",
    0x11: "The Whispering Woods 1",
    0x12: "The Whispering Woods 2",
    0x13: "Devil's March 1",
    0x14: "Devil's March 2",
    0x15: "Knight's Peak",
    0x16: "Boomerang Boss Approaches",
    0x17: "The Hills Have Eyes",
    0x18: "Below the Icecaps",
    0x19: "Madmaze Mountain",
    0x1A: "The Deadly Skyscrapers",
    0x1B: "Skydragon Castle 1",
    0x1C: "Skydragon Castle 2",
    0x1D: "Scorpion Swamp",
    0x1F: "Woods of Despair 1",
    0x20: "Woods of Despair 2",
    0x21: "Bloody Swamp",
    0x22: "The Forbidden Tombs 1",
    0x23: "Lion's Den",
    0x24: "Wind Castles 1",
    0x25: "Wind Castles 2",
    0x26: "Ice God's Vengeance",
    0x27: "The Nightmare Peaks 2",
    0x28: "The Nightmare Peaks 1",
    0x29: "Boomerang Bridge",
    0x2D: "Hills of Forever",
    0x2F: "Beneath the Twisted Hills",
    0x31: "Murder Wall Express",
    0x32: "The Final Marathon",
    0x34: "Tower of Doom",
    0x36: "Hidden Caverns",
    0x38: "Canyon Ascent",
    0x39: "Skyward Maze",
    0x3B: "Cloud Keep",
    0x3D: "Twin Valleys",
    0x43: "Secret Vault",
    0x44: "Twilight Ridge",
}


def main() -> None:
    out_dir = Path("archives/generalist_bench")
    out_dir.mkdir(parents=True, exist_ok=True)

    env = retro.make("KidChameleon-Genesis-v0", state="BlueLakeWoods1", render_mode=None)
    env.reset()
    noop = np.zeros(12, dtype=np.int8)
    start_btn = ACTION_TABLE[ACTION_START]

    for _ in range(200):
        env.step(noop)
        s0 = read_state(env.get_ram())
        if s0.in_game and s0.kid_alive and s0.kid_x > 0:
            break
    for _ in range(15):
        env.step(noop)
    blw1_state = env.em.get_state()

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

    entries: list[tuple[dict, bytes]] = []
    dup_sigs: set[tuple[int, ...]] = set()

    for lid in range(0x00, 0x48):
        if lid in BOSS_LEVELS:
            continue
        if lid == 0:
            env.em.set_state(blw1_state)
        else:
            b = bytearray(snap_trans)
            patch_wram_u16(b, ADDR_CURRENT_LEVEL_ID, lid)
            patch_wram_u16(b, ADDR_PLAYER1_LEVEL_ID, lid)
            env.em.set_state(bytes(b))
            ok = False
            for f in range(420):
                env.step(start_btn if (f % 20 == 10) else noop)
                s = read_state(env.get_ram())
                if s.in_game and s.kid_alive and s.kid_x > 0 and s.level_id == lid:
                    ok = True
                    break
            if not ok:
                continue
            for _ in range(15):
                env.step(noop)

        ram = env.get_ram()
        st = read_state(ram)
        if not (st.in_game and st.kid_alive and st.level_id == lid):
            continue
        if not (0 < st.flag_x < st.level_w_px and 0 < st.flag_y < st.level_h_px):
            continue
        sig = (st.level_w_px, st.level_h_px, st.kid_x, st.kid_y, st.flag_x, st.flag_y)
        if sig in dup_sigs:
            continue
        dup_sigs.add(sig)

        bfs_res = compute_gravity_bfs(ram, st)
        if bfs_res is None:
            continue
        dist, wb, hb = bfs_res
        kx = min(wb - 1, max(0, st.kid_x // 16))
        ky = min(hb - 1, max(0, st.kid_y // 16))
        start_bfs = int(dist[ky, kx])
        mw = bool(u8(ram, ADDR_MURDERWALL_FLAG) != 0)

        # Tier classification based strictly on level physics & length
        if start_bfs >= 1400:
            tier = "gated"
        elif mw or start_bfs >= 450 or st.level_h_px >= 1344:
            tier = "hard"
        elif start_bfs <= 260 and st.level_h_px <= 1120:
            tier = "easy"
        else:
            tier = "medium"

        # Exclude degenerate trivial 6-tile test anomaly if flag is right on spawn (<25 tiles)
        if start_bfs < 25:
            print(f"  Skipping degenerate spawn-adjacent flag stage 0x{lid:02X} (bfs={start_bfs})")
            continue

        entry = {
            "level_id": lid,
            "hex_id": f"0x{lid:02X}",
            "name": STAGE_NAMES.get(lid, f"Stage 0x{lid:02X}"),
            "tier": tier,
            "width_px": int(st.level_w_px),
            "height_px": int(st.level_h_px),
            "kid_x": int(st.kid_x),
            "kid_y": int(st.kid_y),
            "flag_x": int(st.flag_x),
            "flag_y": int(st.flag_y),
            "start_bfs": start_bfs,
            "murder_wall": mw,
        }
        entries.append((entry, env.em.get_state()))

    env.close()

    # Deterministic stratified split: hold out ~30% (16 stages) evenly across every tier!
    # Keep 0x00 (Blue Lake Woods 1) in train so sequential campaign starts cleanly on Level 1.
    train_items: list[tuple[dict, bytes]] = []
    unseen_items: list[tuple[dict, bytes]] = []
    for tier_name in ("easy", "medium", "hard", "gated"):
        group = sorted([e for e in entries if e[0]["tier"] == tier_name], key=lambda x: x[0]["start_bfs"])
        # Hold out every 3rd item (index 2, 5, 8...) so unseen spans the exact difficulty spectrum
        for idx, item in enumerate(group):
            if item[0]["level_id"] != 0x00 and (idx % 3 == 2):
                unseen_items.append(item)
            else:
                train_items.append(item)

    # Sort train by (direct first, then start_bfs) for clean curriculum progression
    tier_order = {"easy": 0, "medium": 1, "hard": 2, "gated": 3}
    train_items.sort(key=lambda x: (tier_order[x[0]["tier"]], x[0]["start_bfs"]))
    unseen_items.sort(key=lambda x: (tier_order[x[0]["tier"]], x[0]["start_bfs"]))

    manifest: dict[str, list[dict]] = {"train": [], "unseen": []}
    for split, items in (("train", train_items), ("unseen", unseen_items)):
        for entry, raw_state in items:
            fname = f"{split}_0x{entry['level_id']:02X}.state.zlib"
            (out_dir / fname).write_bytes(zlib.compress(raw_state, level=3))
            entry["state_file"] = fname
            manifest[split].append(entry)

    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")

    for split in ("train", "unseen"):
        by_tier = {}
        for e in manifest[split]:
            by_tier[e["tier"]] = by_tier.get(e["tier"], 0) + 1
        print(f"\n=== {split.upper()} ({len(manifest[split])} stages) tiers={by_tier} ===")
        for e in manifest[split]:
            print(
                f"  {e['hex_id']} {e['name']:26s} [{e['tier']:6s}] "
                f"{e['width_px']:4d}x{e['height_px']:<4d} bfs={e['start_bfs']:4d} mw={int(e['murder_wall'])}"
            )


if __name__ == "__main__":
    main()

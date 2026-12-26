"""End-to-end verification of the live 68k WRAM Procedural Level Generator.

Proves:
1. Real 68k collision physics respond directly to `ADDR_LEVEL_LAYOUT` WRAM patches:
   - Solid wall in front of Kid blocks horizontal `x` movement.
   - Carved open-air pit underneath Kid causes Kid to fall (`kid_y` increases).
   - 1-tile-high solid ceiling blocks standing run while allowing `DOWN+RIGHT` crawl.
   - Jump-through ledge (`col=4`/`col=5`) allows jumping up from below and landing on top.
   - Breakable/prize block mutates in WRAM on headbutt.
   - Hazard tile (`col=7`) deals real HP damage on contact.
2. Generates and verifies >=500 distinct, gravity-BFS-solvable, emulator-verified
   procedural WRAM levels across all 5 archetypes using ONLY `split="train"` donors.
3. Benchmarks pool reload speed (<2s), RAM footprint (<15 MB), and exact BFS cache parity.
"""
from __future__ import annotations

import json
import time
from collections import Counter
from pathlib import Path

import numpy as np
import stable_retro as retro

from src.actions import ACTION_NAMES, ACTION_TABLE
from src.kc_ram import ADDR_LEVEL_LAYOUT, ADDR_LEVEL_WIDTH_BLK, read_state, u16
from src.platformer_bfs import compute_gravity_bfs_and_void
from src.proc_wram_gen import (
    ARCHETYPES,
    MAX_VALID_BFS,
    MIN_VALID_BFS,
    WRAM_OFFSET_IN_STATE,
    WRAM_SIZE,
    ProcWramPool,
    ProceduralWramGenerator,
    extract_wram_view,
    write_layout_to_state,
)

PROBE_STAGE_IDS = ("0x00", "0x0B", "0x29", "0x36", "0x0A", "0x05", "0x08", "0x1A")


def verify_live_physics(gen: ProceduralWramGenerator) -> dict[str, bool]:
    """Verify real 68k collision physics for walls, pits, crawl tunnels, ledges, blocks, hazards."""
    print("=== 1. LIVE 68K WRAM COLLISION PHYSICS VERIFICATION ===")
    env = retro.make("KidChameleon-Genesis-v0", state="BlueLakeWoods1", render_mode=None)
    env.reset()

    noop_btn = ACTION_TABLE[ACTION_NAMES.index("NOOP")]
    right_btn = ACTION_TABLE[ACTION_NAMES.index("RIGHT+A")]
    left_btn = ACTION_TABLE[ACTION_NAMES.index("LEFT+A")]
    crawl_btn = ACTION_TABLE[ACTION_NAMES.index("DOWN+RIGHT")]
    jump_btn = ACTION_TABLE[ACTION_NAMES.index("B")]

    donor_map = {d.hex_id: d for d in gen.donors}
    wall_passes = 0
    pit_passes = 0
    wram_exact_passes = 0

    try:
        # Multi-stage wall + pit + exact 64KB WRAM offset check
        for hid in PROBE_STAGE_IDS:
            donor = donor_map[hid]
            env.em.set_state(donor.state_bytes)
            live_ram = env.get_ram()
            buf_ram = extract_wram_view(donor.state_bytes)
            assert buf_ram.tobytes() == live_ram.tobytes(), f"64KB WRAM mismatch on {hid}"
            wram_exact_passes += 1

            st0 = read_state(live_ram)
            kx, ky = donor.kx, donor.ky
            pal = donor.palette

            # Run toward the open side of the stage (e.g. 0x05 spawns 3 tiles from right edge!)
            dir_sign = 1 if (kx < donor.wb - 8) else -1
            run_btn = right_btn if dir_sign == 1 else left_btn

            # Baseline run (50 frames)
            for _ in range(50):
                env.step(run_btn)
            st_base = read_state(env.get_ram())
            base_dist = dir_sign * (st_base.kid_x - st0.kid_x)

            # Solid wall placed 2 tiles directly in front of Kid
            lay_wall = donor.base_layout.copy()
            wx = min(donor.wb - 1, max(0, kx + 2 * dir_sign))
            for dy in (-2, -1, 0, 1):
                wy = ky + dy
                if 0 <= wy < donor.hb:
                    lay_wall[wy, wx] = pal.solid_fill
            env.em.set_state(write_layout_to_state(donor.state_bytes, lay_wall))
            for _ in range(50):
                env.step(run_btn)
            st_wall = read_state(env.get_ram())
            wall_dist = dir_sign * (st_wall.kid_x - st0.kid_x)

            # Carve open-air pit under Kid
            lay_pit = donor.base_layout.copy()
            for dx in (-1, 0, 1):
                px = kx + dx
                if 0 <= px < donor.wb:
                    for dy in range(0, 7):
                        py = ky + dy
                        if 0 <= py < donor.hb:
                            lay_pit[py, px] = pal.air
            env.em.set_state(write_layout_to_state(donor.state_bytes, lay_pit))
            for _ in range(20):
                env.step(noop_btn)
            st_pit = read_state(env.get_ram())
            pit_dy = st_pit.kid_y - st0.kid_y

            w_ok = wall_dist < base_dist - 16
            p_ok = pit_dy >= 32
            wall_passes += int(w_ok)
            pit_passes += int(p_ok)
            dir_lbl = "R" if dir_sign == 1 else "L"
            print(
                f"  {hid} {donor.name[:22]:22s} [{dir_lbl}]: wall_dx={wall_dist:+4d} < base_dx={base_dist:+4d} "
                f"({'PASS' if w_ok else 'FAIL'}) | pit_dy={pit_dy:+4d} ({'PASS' if p_ok else 'FAIL'})"
            )

        # Detailed tile-type physics verification on Blue Lake Woods 1 (0x00)
        d0 = donor_map["0x00"]
        kx, ky, wb, hb = d0.kx, d0.ky, d0.wb, d0.hb
        pal = d0.palette

        # A. Crawl tunnel (1-tile-high clearance at ky, solid ceiling at ky-1)
        lay_crawl = d0.base_layout.copy()
        for x in range(kx + 2, kx + 10):
            lay_crawl[ky + 1, x] = pal.solid_top
            lay_crawl[ky, x] = pal.air
            lay_crawl[ky - 1, x] = pal.solid_fill
            lay_crawl[ky - 2, x] = pal.solid_top
        s_crawl_bytes = write_layout_to_state(d0.state_bytes, lay_crawl)

        env.em.set_state(s_crawl_bytes)
        for _ in range(80):
            env.step(right_btn)
        st_stand = read_state(env.get_ram())

        env.em.set_state(s_crawl_bytes)
        for _ in range(80):
            env.step(crawl_btn)
        st_crawl = read_state(env.get_ram())
        crawl_ok = (st_stand.kid_x - d0.kid_x <= 32) and (st_crawl.kid_x - d0.kid_x >= 55) and (st_crawl.movement == 1)
        print(
            f"  Crawl tunnel (1-tile): stand_dx=+{st_stand.kid_x - d0.kid_x} (blocked) vs "
            f"crawl_dx=+{st_crawl.kid_x - d0.kid_x} mov={st_crawl.movement} ({'PASS' if crawl_ok else 'FAIL'})"
        )

        # B. Jump-through ledge (col=4/5): jump up from below & land on top
        lay_ow = d0.base_layout.copy()
        for x in range(kx - 1, kx + 4):
            lay_ow[ky - 2, x] = pal.oneway_left
        env.em.set_state(write_layout_to_state(d0.state_bytes, lay_ow))
        min_y = d0.kid_y
        for f in range(55):
            env.step(jump_btn if f < 22 else noop_btn)
            min_y = min(min_y, read_state(env.get_ram()).kid_y)
        st_ow = read_state(env.get_ram())
        oneway_ok = (min_y < (ky - 2) * 16) and (st_ow.kid_y < d0.kid_y - 20)
        print(
            f"  Jump-through ledge (0x{pal.oneway_left:04X}): start_y={d0.kid_y} min_y={min_y} "
            f"landed_y={st_ow.kid_y} ({'PASS' if oneway_ok else 'FAIL'})"
        )

        # C. Breakable/prize block headbutt mutation
        lay_brk = d0.base_layout.copy()
        lay_brk[ky - 2, kx] = pal.prize
        env.em.set_state(write_layout_to_state(d0.state_bytes, lay_brk))
        for f in range(30):
            env.step(jump_btn if f < 18 else noop_btn)
        cell_after = u16(env.get_ram(), ADDR_LEVEL_LAYOUT + 2 * ((ky - 2) * wb + kx))
        breakable_ok = cell_after != pal.prize
        print(
            f"  Breakable/prize block: before=0x{pal.prize:04X} after=0x{cell_after:04X} "
            f"({'PASS' if breakable_ok else 'FAIL'})"
        )

        # D. Hazard tile contact damage (col=7)
        lay_haz = d0.base_layout.copy()
        lay_haz[ky, kx + 2] = pal.hazard
        lay_haz[ky + 1, kx + 2] = pal.solid_top
        env.em.set_state(write_layout_to_state(d0.state_bytes, lay_haz))
        st_h0 = read_state(env.get_ram())
        damaged = False
        for _ in range(40):
            env.step(right_btn)
            s = read_state(env.get_ram())
            if s.hp < st_h0.hp or not s.kid_alive:
                damaged = True
                break
        print(
            f"  Hazard spike (0x{pal.hazard:04X}): hp {st_h0.hp}->{s.hp} damaged={damaged} "
            f"({'PASS' if damaged else 'FAIL'})"
        )
    finally:
        env.close()

    results = {
        "wram_exact_64kb": wram_exact_passes == len(PROBE_STAGE_IDS),
        "solid_wall_blocks_x": wall_passes == len(PROBE_STAGE_IDS),
        "carved_pit_increases_y": pit_passes == len(PROBE_STAGE_IDS),
        "crawl_tunnel_requires_crawl": crawl_ok,
        "oneway_ledge_jump_through": oneway_ok,
        "breakable_block_mutates": breakable_ok,
        "hazard_deals_damage": damaged,
    }
    assert all(results.values()), f"Physics verification failed: {results}"
    print("  ALL 7/7 LIVE 68K PHYSICS CHECKS PASSED!\n")
    return results


def verify_pool_reload(pool_dir: Path) -> dict[str, float | int | bool]:
    """Verify fast reload (<2s), low RAM (<15 MB), exact BFS parity, and live spot-checks."""
    print("=== 3. COMPACT POOL RELOAD, RAM FOOTPRINT & SPOT-CHECK ===")
    t0 = time.perf_counter()
    pool = ProcWramPool(pool_dir)
    load_sec = time.perf_counter() - t0
    ram_mb = pool.ram_bytes() / (1024.0 * 1024.0)
    disk_bytes = sum(f.stat().st_size for f in pool_dir.iterdir() if f.is_file())
    disk_mb = disk_bytes / (1024.0 * 1024.0)

    # Zero-leakage audit on saved pool manifest
    bench_manifest = json.loads(Path("archives/generalist_bench/manifest.json").read_text())
    train_hex_set = {m["hex_id"] for m in bench_manifest["train"]}
    unseen_hex_set = {m["hex_id"] for m in bench_manifest["unseen"]}
    used_hex = {m["donor_hex_id"] for m in pool.levels}
    assert used_hex.issubset(train_hex_set), "Non-train donor found in pool!"
    assert used_hex.isdisjoint(unseen_hex_set), "LEAKAGE: unseen donor found in pool!"

    # Uniqueness audit
    hashes = {m["layout_hash"] for m in pool.levels}
    assert len(hashes) == len(pool.levels), f"Duplicate levels detected: {len(hashes)}/{len(pool.levels)}"

    # Spot-check 25 reconstructed levels (5 per archetype) in live Genesis Plus GX + exact BFS parity
    env = retro.make("KidChameleon-Genesis-v0", state="BlueLakeWoods1", render_mode=None)
    env.reset()
    noop = np.zeros(12, dtype=np.int8)
    spot_ids: list[int] = []
    for arch in ARCHETYPES:
        arch_ids = [m["proc_id"] for m in pool.levels if m["archetype"] == arch]
        spot_ids.extend(arch_ids[:5])

    t_recon = time.perf_counter()
    try:
        for pid in spot_ids:
            meta = pool.levels[pid]
            state_bytes = pool.get_state_bytes(pid)
            cached_dist, cached_void, c_wb, c_hb = pool.get_bfs_and_void(pid)

            ram = extract_wram_view(state_bytes)
            st0 = read_state(ram)
            live_bfs = compute_gravity_bfs_and_void(ram, st0)
            assert live_bfs is not None
            dist, vmask, wb, hb = live_bfs
            assert (wb, hb) == (c_wb, c_hb)
            assert np.array_equal(np.minimum(dist, 65535), cached_dist), f"BFS mismatch on proc_id={pid}"
            assert np.array_equal(vmask, cached_void), f"Void mask mismatch on proc_id={pid}"

            kx = min(wb - 1, max(0, st0.kid_x // 16))
            ky = min(hb - 1, max(0, st0.kid_y // 16))
            sbfs = int(dist[ky, kx])
            assert MIN_VALID_BFS <= sbfs <= MAX_VALID_BFS, f"Invalid BFS {sbfs} on proc_id={pid}"
            assert sbfs == meta["start_bfs"]

            env.em.set_state(state_bytes)
            for _ in range(8):
                env.step(noop)
            st_after = read_state(env.get_ram())
            assert st_after.kid_alive and st_after.in_game and st_after.level_id == meta["donor_level_id"]
    finally:
        env.close()
    spot_sec = time.perf_counter() - t_recon

    print(f"  Pool size:      {len(pool)} distinct verified levels ({len(used_hex)} train donors, 0 unseen)")
    print(f"  Load time:      {load_sec:.3f} s  (target < 2.0 s)")
    print(f"  RAM footprint:  {ram_mb:.2f} MB (target < 15.0 MB)")
    print(f"  Disk footprint: {disk_mb:.2f} MB ({pool_dir})")
    print(f"  Spot-check:     {len(spot_ids)}/{len(spot_ids)} exact BFS parity + 8f live emu OK ({spot_sec:.2f} s)")

    assert load_sec < 2.0, f"Pool load too slow: {load_sec:.3f}s"
    assert ram_mb < 15.0, f"Pool RAM too large: {ram_mb:.2f} MB"
    return {
        "n_levels": len(pool),
        "n_unique_hashes": len(hashes),
        "load_sec": round(load_sec, 4),
        "ram_mb": round(ram_mb, 2),
        "disk_mb": round(disk_mb, 2),
        "spot_checked": len(spot_ids),
        "zero_leakage_verified": True,
    }


def main() -> None:
    pool_dir = Path("archives/proc_wram_pool")
    gen = ProceduralWramGenerator(bench_dir="archives/generalist_bench", seed=42)
    print(f"Loaded {len(gen.donors)} train-split direct donors (tiers={gen.tiers}).\n")

    physics_res = verify_live_physics(gen)

    print("=== 2. GENERATING & VERIFYING 500 PROCEDURAL WRAM LEVELS ===")
    summary = gen.generate_pool(
        n_levels=500,
        out_dir=pool_dir,
        verify_emu_frames=8,
        verbose=True,
    )
    patched_counts = [m["n_patched_tiles"] for m in summary["levels"]]
    donor_counts = Counter(m["donor_hex_id"] for m in summary["levels"])
    print(
        f"\n  Generated {summary['n_levels']} verified levels in {summary['elapsed_sec']:.2f}s "
        f"({summary['levels_per_sec']:.1f} lvls/s, overall pass rate {summary['pass_rate'] * 100:.1f}%)"
    )
    print(f"  Archetype counts: {summary['archetype_counts']}")
    print(f"  BFS distribution: {summary['bfs_stats']}")
    print(
        f"  Patched tiles:    min={min(patched_counts)} median={int(np.median(patched_counts))} "
        f"max={max(patched_counts)} | unique train donors used={len(donor_counts)}/{len(gen.donors)}\n"
    )

    reload_res = verify_pool_reload(pool_dir)
    print("\n=== VERIFICATION COMPLETE ===")
    print(
        json.dumps(
            {
                "physics_verified": all(physics_res.values()),
                "n_levels_generated": summary["n_levels"],
                "pool_dir": str(pool_dir),
                "archetype_counts": summary["archetype_counts"],
                "bfs_stats": summary["bfs_stats"],
                "reload_stats": reload_res,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()

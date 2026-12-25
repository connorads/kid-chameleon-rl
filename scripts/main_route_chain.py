"""Level-by-level chained Go-Explore solver for Kid Chameleon's No-Warp Main Route.

Instead of letting one giant archive bloat across 20-30 stages, each stage gets
a fresh focused archive seeded from the exact continuous bit-exact trace that
entered that stage, stopping as soon as Kid spawns in the next unvisited stage
(or reaches Game_Mode == 0x30 EndSequence).
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from src.go_explore import run_go_explore
from src.kc_ram import BOSS_LEVELS, GAME_MODE_ENDSEQUENCE, LEVEL_PLETHORA


def run_main_route_chain(
    out_dir: Path,
    max_stages: int = 35,
    sec_per_normal_stage: float = 120.0,
    sec_per_boss_stage: float = 240.0,
    workers: int = 8,
    seed_trace: Path | None = None,
) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "progress.jsonl"

    cur_trace = seed_trace
    visited_levels: list[int] = []
    t_all = time.perf_counter()

    for stage_idx in range(1, max_stages + 1):
        stage_dir = out_dir / f"stage_{stage_idx:02d}"
        # Determine starting level of current seed trace
        cur_lvl = 0x00
        if cur_trace is not None and cur_trace.exists():
            cur_lvl = int(json.loads(cur_trace.read_text())["meta"].get("level_id", 0))
        if cur_lvl not in visited_levels:
            visited_levels.append(cur_lvl)

        is_boss = cur_lvl in BOSS_LEVELS
        budget = sec_per_boss_stage if is_boss else sec_per_normal_stage
        print(
            f"\n[MainRoute] Stage #{stage_idx} starting lvl=0x{cur_lvl:02X} "
            f"(boss={is_boss}, budget={budget:.0f}s, visited={len(visited_levels)})",
            flush=True,
        )

        # In main_route mode we stop as soon as we reach ANY level != cur_lvl (or EndSequence)
        summary = run_go_explore(
            start_state="BlueLakeWoods1",
            mode="main_route",
            workers=workers,
            max_seconds=budget,
            bursts_per_task=8,
            burst_frames=240,
            out_dir=stage_dir,
            stop_on_level=None,
            stop_on_ending=True,
            seed_trace_path=cur_trace,
            stop_on_any_new_level=True,
        )

        # Check if we advanced to a new unvisited level or beat the game!
        ending = summary["best_meta"]["game_mode"] == GAME_MODE_ENDSEQUENCE
        reached_lvls = [int(x, 16) for x in summary["levels_reached"]]
        new_lvls = [l for l in reached_lvls if l not in visited_levels]

        rec = {
            "stage_idx": stage_idx,
            "start_level": f"0x{cur_lvl:02X}",
            "reached_levels": summary["levels_reached"],
            "new_levels": [f"0x{l:02X}" for l in new_lvls],
            "ending": ending,
            "frames": summary["best_meta"]["frames"],
            "elapsed_sec": round(summary["elapsed_sec"], 1),
            "total_elapsed_sec": round(time.perf_counter() - t_all, 1),
        }
        with log_path.open("a") as f:
            f.write(json.dumps(rec) + "\n")
        print(f"[MainRoute] Stage #{stage_idx} result: {json.dumps(rec)}", flush=True)

        if ending:
            print("[MainRoute] FULL NO-WARP GAME COMPLETE (EndSequence)!!", flush=True)
            break

        if not new_lvls:
            print(f"[MainRoute] Could not exit lvl 0x{cur_lvl:02X} within {budget:.0f}s; stopping chain.", flush=True)
            break

        # Pick the highest-progress newly reached level (avoiding Elsewhere dead-ends if a main level was also found)
        main_new = [l for l in new_lvls if l < 0x49]
        next_lvl = main_new[-1] if main_new else new_lvls[-1]
        next_trace = stage_dir / f"level_0x{next_lvl:02X}_trace.json"
        if not next_trace.exists():
            next_trace = stage_dir / "best_trace.json"
        cur_trace = next_trace

    return {
        "visited_levels": [f"0x{l:02X}" for l in visited_levels],
        "last_trace": str(cur_trace) if cur_trace else None,
        "total_elapsed_sec": time.perf_counter() - t_all,
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out-dir", default="archives/main_route")
    p.add_argument("--max-stages", type=int, default=35)
    p.add_argument("--sec-per-stage", type=float, default=120.0)
    p.add_argument("--sec-per-boss", type=float, default=240.0)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--seed-trace", default=None)
    args = p.parse_args()
    res = run_main_route_chain(
        out_dir=Path(args.out_dir),
        max_stages=args.max_stages,
        sec_per_normal_stage=args.sec_per_stage,
        sec_per_boss_stage=args.sec_per_boss,
        workers=args.workers,
        seed_trace=Path(args.seed_trace) if args.seed_trace else None,
    )
    print("[MainRoute] Summary:", json.dumps(res, indent=2), flush=True)


if __name__ == "__main__":
    main()

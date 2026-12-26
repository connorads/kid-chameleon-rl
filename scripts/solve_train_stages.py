#!/usr/bin/env python3
"""Zero-human-demo Go-Explore Algorithmic Search Teacher (STRICTLY on the 35 TRAINING stages!).

NEVER touches the 16 strictly held-out unseen test stages.
Uses Genesis Plus GX savestate branching + gravity-aware platformer BFS + optional
neural policy proposals (`gen_conv_r5/best.pt`) to find clean, deathless, verified
TRUE-EXIT-FLAG (`is_level_clear == True`) action sequences across the 35 training stages
and multiple helmets (0..9).

Saves exact replayable action traces + verified `(obs, action)` training episodes into:
  archives/expert_iter_r1/dataset.npz
  archives/expert_iter_r1/summary.json
"""
from __future__ import annotations

import argparse
import heapq
import json
import multiprocessing as mp
import time
import zlib
from pathlib import Path
from typing import Any

import numpy as np
import torch

from src.generalist_env import GeneralistKidEnv
from src.generalist_model import GeneralistConvGRU
from src.generalist_obs import GEN_OBS_DIM, NUM_GEN_ACTIONS
from src.kc_ram import read_state
from src.platformer_bfs import local_flow_dir

_PRIOR_SD: dict[str, torch.Tensor] | None = None
_BENCH_DIR = "archives/generalist_bench"


def _init_solver(sd: dict[str, torch.Tensor] | None, bench_dir: str) -> None:
    global _PRIOR_SD, _BENCH_DIR
    torch.set_num_threads(1)
    _PRIOR_SD = sd
    _BENCH_DIR = bench_dir


def _propose_macro(
    rng: np.random.Generator,
    fdx: float,
    fdy: float,
    helmet: int,
    near_enemy: bool,
    force_explore: bool,
) -> tuple[int, int]:
    """Propose a physically coherent platformer action + hold duration (in 4-frame steps).

    Action indices (10-action Generalist space):
      0: RIGHT+A, 1: LEFT+A, 2: RIGHT+A+B, 3: LEFT+A+B, 4: B,
      5: DOWN, 6: DOWN+RIGHT, 7: DOWN+LEFT, 8: RIGHT+C, 9: LEFT+C
    """
    r = rng.random()
    if force_explore or r < 0.28:
        # Broad exploratory burst (climbs, crawls, reversals, vertical jumps, helmet specials)
        a = int(rng.choice([0, 1, 2, 3, 4, 5, 6, 7, 8, 9], p=[0.14, 0.14, 0.22, 0.22, 0.08, 0.04, 0.04, 0.04, 0.04, 0.04]))
        hold = int(rng.integers(2, 9))
        return a, hold

    # Flow-guided smart macro proposals
    go_right = fdx >= 0.0
    if near_enemy and helmet in (3, 4, 5, 8) and rng.random() < 0.35:
        return (8 if go_right else 9), int(rng.integers(2, 5))
    if fdy < -0.35:
        # Need to climb UP: strongly prefer run-jumps, vertical jump, or Iron Knight wall climb!
        if helmet in (6, 9) and rng.random() < 0.30:
            return (8 if go_right else 9), int(rng.integers(3, 8))
        if rng.random() < 0.65:
            return (2 if go_right else 3), int(rng.integers(3, 8))
        elif rng.random() < 0.65:
            return 4, int(rng.integers(2, 6))
        else:
            # Back up slightly to get jump clearance under a ledge!
            return (3 if go_right else 2), int(rng.integers(3, 7))
    elif fdy > 0.55 and abs(fdx) < 0.45:
        # Drop down / crawl through floor opening / hit telepad
        if rng.random() < 0.35:
            return (6 if go_right else 7), int(rng.integers(2, 6))
        elif rng.random() < 0.45:
            return 5, int(rng.integers(2, 5))
        return (0 if go_right else 1), int(rng.integers(2, 6))
    else:
        # Horizontal traversal with crisp jump arcs over enemies & pits
        p = rng.random()
        if p < 0.48:
            return (2 if go_right else 3), int(rng.integers(2, 7))
        elif p < 0.84:
            return (0 if go_right else 1), int(rng.integers(2, 7))
        elif p < 0.93:
            return 4, int(rng.integers(2, 5))
        else:
            return (8 if go_right else 9), int(rng.integers(2, 5))


def solve_one(job: tuple[int, int, int, int, float]) -> dict[str, Any]:
    """Go-Explore cell-archive rewind search on ONE (stage_idx, helmet_id) training task."""
    stage_idx, helmet_id, budget_steps, max_ep_steps, time_limit_s = job
    t0 = time.perf_counter()
    rng = np.random.default_rng(7000 + stage_idx * 97 + helmet_id * 13)

    policy: GeneralistConvGRU | None = None
    if _PRIOR_SD is not None:
        policy = GeneralistConvGRU()
        policy.load_state_dict(_PRIOR_SD)
        policy.eval()

    env = GeneralistKidEnv(
        bench_dir=_BENCH_DIR,
        split="train",
        frame_skip=4,
        max_steps=max_ep_steps,
        stall_steps=max_ep_steps,
        sticky_prob=0.0,
        random_helmet_prob=0.0,
        start_jitter_max=0,
        frontier_prob=0.0,
        seed=5000 + stage_idx * 31 + helmet_id,
    )
    obs0, info0 = env.reset(stage_idx=stage_idx, helmet_id=helmet_id, jitter_frames=0)
    st0 = env.prev_st
    assert st0 is not None
    start_bfs = max(env.start_bfs, 1.0)
    root_state = zlib.compress(env.env.em.get_state(), level=1)

    # Archive keyed by spatial cell (32x32 coarse, 16x16 fine near the exit flag!):
    def cell_key(st, bfs_val: float) -> tuple[int, int, int]:
        if bfs_val <= 24.0:
            return (1, st.kid_x // 16, st.kid_y // 16)
        return (0, st.kid_x // 32, st.kid_y // 32)

    archive: dict[tuple[int, int, int], dict[str, Any]] = {
        cell_key(st0, env.prev_bfs): {
            "bfs": env.prev_bfs,
            "steps": 0,
            "visits": 0,
            "state_z": root_state,
            "actions": [],
            "prev_b": False,
            "prev_c": False,
            "hp": st0.hp,
            "helmet": st0.helmet,
        }
    }

    best_bfs = env.prev_bfs
    win_actions: list[int] | None = None
    total_sim_steps = 0
    bursts = 0

    while total_sim_steps < budget_steps and (time.perf_counter() - t0) < time_limit_s and win_actions is None:
        bursts += 1
        # Select archive cell: 70% greedy-progress + low-visit frontier, 30% broad exploration
        cells = list(archive.values())
        if len(cells) == 1:
            node = cells[0]
        else:
            # Score balances proximity to flag (low bfs), fresh cells (low visits), and healthy HP
            scores = np.array(
                [
                    -c["bfs"] - 22.0 * np.sqrt(c["visits"]) + 8.0 * min(c["hp"], 3) - 0.04 * c["steps"]
                    for c in cells
                ],
                dtype=np.float64,
            )
            if rng.random() < 0.72:
                # Top-5 softmax frontier pick
                top_k = np.argsort(-scores)[: min(6, len(cells))]
                sc = scores[top_k] - scores[top_k].max()
                p = np.exp(sc / 18.0)
                p /= p.sum()
                node = cells[int(rng.choice(top_k, p=p))]
            else:
                # Under-visited cell anywhere in archive (escapes local dead ends!)
                vis = np.array([1.0 / (1.0 + c["visits"]) for c in cells], dtype=np.float64)
                vis /= vis.sum()
                node = cells[int(rng.choice(len(cells), p=vis))]

        node["visits"] += 1
        if node["steps"] >= max_ep_steps - 16:
            continue

        # Restore state cleanly
        env.env.em.set_state(zlib.decompress(node["state_z"]))
        env.step_count = node["steps"]
        env.prev_b_held = node["prev_b"]
        env.prev_c_held = node["prev_c"]
        ram = env.env.get_ram()
        st = read_state(ram)
        env.prev_st = st
        env.prev_bfs = env._get_bfs(ram, st)
        env.best_bfs = min(env.best_bfs, env.prev_bfs)
        env.no_progress_steps = 0

        cur_actions = list(node["actions"])
        # Surgical flag-capture mode when within 14 tiles of the exit flag!
        if node["bfs"] <= 14.0:
            burst_len = int(rng.integers(6, 16))
        elif node["bfs"] <= 28.0:
            burst_len = int(rng.integers(12, 26))
        else:
            burst_len = int(rng.integers(24, 56))
        use_policy_burst = (policy is not None) and (node["bfs"] > 14.0) and (rng.random() < 0.30)
        hx = policy.initial_state(1, torch.device("cpu")) if use_policy_burst else None
        force_explore = node["visits"] >= 4

        cur_a = 0
        hold_left = 0
        obs_cur = None

        for _ in range(burst_len):
            if env.step_count >= max_ep_steps:
                break
            if use_policy_burst and policy is not None:
                if obs_cur is None:
                    obs_cur = env.env.get_ram()
                    from src.generalist_obs import extract_generalist_obs
                    obs_vec = extract_generalist_obs(
                        obs_cur, env.prev_st, env._get_bfs_field(obs_cur, env.prev_st), True, env._get_void_mask(obs_cur, env.prev_st)
                    )
                else:
                    obs_vec = obs_cur
                with torch.no_grad():
                    logits, _, hx = policy(torch.from_numpy(obs_vec).view(1, 1, -1), hx)
                    probs = torch.softmax(logits[0, 0] / 0.85, dim=-1).numpy()
                    cur_a = int(rng.choice(NUM_GEN_ACTIONS, p=probs))
            else:
                if hold_left <= 0:
                    ram_now = env.env.get_ram()
                    st_now = env.prev_st
                    bf = env._get_bfs_field(ram_now, st_now)
                    if env.prev_bfs <= 14.0:
                        # Direct pixel vector straight into the flag hitbox!
                        ddx = float(st_now.flag_x - st_now.kid_x)
                        ddy = float(st_now.flag_y - st_now.kid_y)
                        mag = max(1.0, float(np.hypot(ddx, ddy)))
                        fdx, fdy = ddx / mag, ddy / mag
                        cur_a, hold_left = _propose_macro(rng, fdx, fdy, st_now.helmet, False, rng.random() < 0.35)
                        hold_left = min(hold_left, 2)
                    else:
                        fdx, fdy = local_flow_dir(bf, st_now.kid_x, st_now.kid_y, float(st_now.flag_x - st_now.kid_x), float(st_now.flag_y - st_now.kid_y))
                        cur_a, hold_left = _propose_macro(rng, fdx, fdy, st_now.helmet, env.prev_enemy_near, force_explore)
                        if env.prev_bfs <= 28.0:
                            hold_left = min(hold_left, 3)
                hold_left -= 1

            obs_cur, _, term, trunc, info = env.step(cur_a)
            cur_actions.append(cur_a)
            total_sim_steps += 1

            if info["won"]:
                win_actions = cur_actions
                best_bfs = 0.0
                break
            if info["died"] or info["warp_trap"] or term:
                break

            st_n = env.prev_st
            cur_bfs = env.prev_bfs
            if cur_bfs < best_bfs:
                best_bfs = cur_bfs

            # Only archive healthy, alive, grounded/ledge-safe states (or clear BFS improvements)
            if st_n.in_game and st_n.kid_alive and st_n.level_id == env.stage.level_id:
                ck = cell_key(st_n, cur_bfs)
                existing = archive.get(ck)
                better = (
                    existing is None
                    or cur_bfs < existing["bfs"] - 1.0
                    or (abs(cur_bfs - existing["bfs"]) <= 1.0 and (st_n.hp > existing["hp"] or len(cur_actions) < existing["steps"] - 8))
                )
                if better and (st_n.movement in (0, 2, 4, 5, 6) or existing is None):
                    archive[ck] = {
                        "bfs": cur_bfs,
                        "steps": len(cur_actions),
                        "visits": 0 if existing is None else min(existing["visits"], 1),
                        "state_z": zlib.compress(env.env.em.get_state(), level=1),
                        "actions": list(cur_actions),
                        "prev_b": env.prev_b_held,
                        "prev_c": env.prev_c_held,
                        "hp": st_n.hp,
                        "helmet": st_n.helmet,
                    }

    # Replay verified win action sequence from clean frame-1 spawn to record exact clean (obs, act) pairs!
    replay_ok = False
    obs_seq = None
    act_seq = None
    if win_actions is not None:
        obs, _ = env.reset(stage_idx=stage_idx, helmet_id=helmet_id, jitter_frames=0)
        o_list = []
        a_list = []
        for a in win_actions:
            o_list.append(obs.copy())
            a_list.append(int(a))
            obs, _, tm, tr, inf = env.step(a)
            if inf["won"]:
                replay_ok = True
                break
            if tm or tr:
                break
        if replay_ok:
            obs_seq = np.asarray(o_list, dtype=np.float16)
            act_seq = np.asarray(a_list, dtype=np.int16)

    env.close()
    prog = float(np.clip(1.0 - best_bfs / start_bfs, 0.0, 1.0))
    return {
        "stage_idx": stage_idx,
        "level_id": env.stage.level_id,
        "hex_id": env.stage.hex_id,
        "stage_name": env.stage.name,
        "tier": env.stage.tier,
        "helmet_id": helmet_id,
        "solved": bool(replay_ok),
        "best_bfs_prog": round(prog, 4),
        "win_len": len(act_seq) if act_seq is not None else 0,
        "sim_steps": total_sim_steps,
        "archive_cells": len(archive),
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "obs_seq": obs_seq,
        "act_seq": act_seq,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="archives/expert_iter_r1")
    ap.add_argument("--prior-ckpt", default="checkpoints/gen_conv_r5/best.pt")
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--budget-steps", type=int, default=22000)
    ap.add_argument("--time-limit", type=float, default=75.0)
    ap.add_argument("--max-ep-steps", type=int, default=900)
    ap.add_argument("--helmets-per-stage", type=int, default=2, help="1=Kid only, 2=Kid + 1 rotating helmet, 3=Kid + 2 helmets")
    ap.add_argument("--tiers", default="easy,medium,hard")
    ap.add_argument("--only-stages", default="", help="Optional comma-separated hex IDs e.g. 0x20,0x09")
    ap.add_argument("--seed-offset", type=int, default=0)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(Path(_BENCH_DIR, "manifest.json").read_text())
    allowed_tiers = set(args.tiers.split(","))
    only_set = {x.strip().lower() for x in args.only_stages.split(",") if x.strip()} if args.only_stages else None

    sd = None
    if args.prior_ckpt and Path(args.prior_ckpt).exists():
        ck = torch.load(args.prior_ckpt, map_location="cpu", weights_only=False)
        sd = {k: v.detach().cpu() for k, v in (ck["model"] if "model" in ck else ck).items()}

    jobs: list[tuple[int, int, int, int, float]] = []
    for idx, st in enumerate(manifest["train"]):
        if st["tier"] not in allowed_tiers:
            continue
        if only_set is not None and st["hex_id"].lower() not in only_set:
            continue
        jobs.append((idx, 0, args.budget_steps, args.max_ep_steps, args.time_limit))
        if args.helmets_per_stage >= 2:
            h1 = ((idx + args.seed_offset) % 9) + 1
            jobs.append((idx, h1, int(args.budget_steps * 0.9), args.max_ep_steps, args.time_limit * 0.9))
        if args.helmets_per_stage >= 3:
            h2 = ((idx + 4 + args.seed_offset) % 9) + 1
            jobs.append((idx, h2, int(args.budget_steps * 0.9), args.max_ep_steps, args.time_limit * 0.9))

    print(f"Launching Go-Explore Search Teacher on {len(jobs)} TRAIN tasks ({args.workers} workers, tiers={args.tiers})...")
    t0 = time.perf_counter()
    ctx = mp.get_context("spawn")
    with ctx.Pool(processes=args.workers, initializer=_init_solver, initargs=(sd, _BENCH_DIR)) as pool:
        results = pool.map(solve_one, jobs)

    solved_eps = []
    summary_rows = []
    arrays: dict[str, np.ndarray] = {}
    ep_i = 0
    solved_stages = set()
    for r in results:
        obs_seq = r.pop("obs_seq")
        act_seq = r.pop("act_seq")
        summary_rows.append(r)
        if r["solved"] and obs_seq is not None and act_seq is not None:
            arrays[f"obs_{ep_i}"] = obs_seq
            arrays[f"act_{ep_i}"] = act_seq
            arrays[f"meta_{ep_i}"] = np.array([r["stage_idx"], r["level_id"], r["helmet_id"]], dtype=np.int32)
            ep_i += 1
            solved_stages.add(r["hex_id"])
            solved_eps.append(r)
        mark = "SOLVED" if r["solved"] else f"{r['best_bfs_prog']*100:5.1f}%"
        print(
            f"  {r['hex_id']} {r['stage_name']:26s} [{r['tier']:6s}] h={r['helmet_id']} -> "
            f"{mark:7s} len={r['win_len']:3d} cells={r['archive_cells']:4d} ({r['elapsed_s']:.1f}s)"
        )

    np.savez_compressed(out_dir / "dataset.npz", **arrays)
    total_frames = sum(r["win_len"] for r in solved_eps)
    meta = {
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "jobs_total": len(jobs),
        "episodes_solved": len(solved_eps),
        "distinct_train_stages_solved": len(solved_stages),
        "solved_stages_hex": sorted(solved_stages),
        "total_winning_steps": total_frames,
        "rows": summary_rows,
    }
    (out_dir / "summary.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(
        f"\nDONE in {meta['elapsed_s']}s: solved {meta['episodes_solved']}/{len(jobs)} episodes "
        f"across {meta['distinct_train_stages_solved']} distinct TRAIN stages ({total_frames:,} clean winning steps)!"
    )


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Online DAgger v3 Recovery Harvester (STRICTLY real TRAIN direct stages + proc WRAM pool).

ZERO unseen stages ever!
1. Loads a student `GeneralistV3ConvGRU` checkpoint (`--ckpt`).
2. Rolls the student out with mild stochasticity (`--temp 0.35`) across real `train` direct
   stages and a diverse sample of `archives/proc_wram_pool` procedural stages.
3. Whenever the student dies or stalls (`not won`), rewinds `14..22` steps before failure,
   restores the exact emulator savestate, and runs fast v3 Go-Explore recovery search back
   to the true exit flag (`is_level_clear`), verifying `hp > 0` and exact deterministic replay.
4. Saves verified episodes in the EXACT same NPZ schema as `scripts/solve_train_stages_v3.py`
   so `distill_generalist_v3.py --datasets expert_v3_r1/dataset.npz,dagger_v3_r1/dataset.npz`
   merges them seamlessly.
"""
from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import sys
import time
import zlib
from collections import OrderedDict, deque
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import numpy as np
import torch

from scripts.solve_train_stages_v3 import (
    _helmet_bfs_mode,
    _propose_macro_v3,
    _sense_local_geometry,
    _solver_flow_dir,
    compute_solver_bfs,
    select_diverse_proc_jobs,
)
from src.eval_generalist_v3 import _infer_model_kwargs
from src.generalist_v3_env import GeneralistV3KidEnv
from src.generalist_v3_model import GeneralistV3ConvGRU
from src.generalist_v3_obs import (
    NUM_GEN_V3_ACTIONS,
    extract_generalist_v3_obs,
    layout_crc,
)
from src.kc_ram import (
    ADDR_LEVEL_HEIGHT_BLK,
    ADDR_LEVEL_WIDTH_BLK,
    KidState,
    read_state,
    u16,
)
from src.proc_wram_gen import ARCHETYPES

_STUDENT_SD: dict[str, torch.Tensor] | None = None
_MODEL_KWARGS: dict[str, Any] = {}
_BENCH_DIR: str = "archives/generalist_bench"
_PROC_POOL_DIR: str = "archives/proc_wram_pool"


def _init_dagger_v3(
    sd: dict[str, torch.Tensor],
    model_kwargs: dict[str, Any],
    bench_dir: str,
    proc_pool_dir: str | None,
) -> None:
    global _STUDENT_SD, _MODEL_KWARGS, _BENCH_DIR, _PROC_POOL_DIR
    torch.set_num_threads(1)
    _STUDENT_SD = sd
    _MODEL_KWARGS = model_kwargs
    _BENCH_DIR = bench_dir
    _PROC_POOL_DIR = proc_pool_dir or ""


def _verify_full_replay(
    env: GeneralistV3KidEnv,
    is_proc: bool,
    target_idx: int,
    helmet_id: int,
    jitter_frames: int,
    actions: list[int],
) -> tuple[bool, np.ndarray | None, np.ndarray | None, np.ndarray | None]:
    """Replay full episode from clean reset (sticky_prob=0.0), verifying hp > 0 and true exit flag clear."""
    saved_sticky = env.sticky_prob
    saved_stall = env.stall_steps
    saved_max = env.max_steps
    env.sticky_prob = 0.0
    env.stall_steps = max(len(actions) + 16, saved_max)
    env.max_steps = max(len(actions) + 16, saved_max)

    try:
        if is_proc:
            obs, _ = env.reset(proc_id=target_idx, helmet_id=helmet_id, jitter_frames=jitter_frames)
        else:
            obs, _ = env.reset(stage_idx=target_idx, helmet_id=helmet_id, jitter_frames=jitter_frames)

        o_list: list[np.ndarray] = []
        a_list: list[int] = []
        p_list: list[float] = []
        replay_ok = False
        for a in actions:
            prev_st = env.prev_st
            if prev_st is None or prev_st.hp <= 0 or (not prev_st.kid_alive):
                break
            o_list.append(obs.copy())
            a_list.append(int(a))
            obs, _, tm, tr, inf = env.step(int(a))
            p_list.append(float(inf["bfs_progress"]))
            if inf["won"]:
                st_end = env.prev_st
                if (not inf["died"]) and (not inf["warp_trap"]) and (st_end is not None and st_end.hp > 0):
                    replay_ok = True
                break
            if tm or tr or inf["died"] or inf["warp_trap"]:
                break
    finally:
        env.sticky_prob = saved_sticky
        env.stall_steps = saved_stall
        env.max_steps = saved_max

    if replay_ok and o_list:
        return (
            True,
            np.asarray(o_list, dtype=np.float16),
            np.asarray(a_list, dtype=np.int16),
            np.asarray(p_list, dtype=np.float16),
        )
    return False, None, None, None


def _verify_snap_replay(
    env: GeneralistV3KidEnv,
    snap_z: bytes,
    start_prev_action: int | None,
    start_prev_b: bool,
    start_prev_c: bool,
    actions: list[int],
) -> tuple[bool, np.ndarray | None, np.ndarray | None, np.ndarray | None]:
    """Fallback deterministic replay strictly from a rewound savestate `snap_z`."""
    saved_sticky = env.sticky_prob
    saved_stall = env.stall_steps
    saved_max = env.max_steps
    env.sticky_prob = 0.0
    env.stall_steps = max(len(actions) + 16, saved_max)
    env.max_steps = max(len(actions) + 16, saved_max)

    try:
        env.env.em.set_state(zlib.decompress(snap_z))
        ram = env.env.get_ram()
        st = read_state(ram)
        env.step_count = 0
        env.prev_action = start_prev_action
        env.prev_b_held = start_prev_b
        env.prev_c_held = start_prev_c
        env.prev_st = st
        env.start_lives = st.lives
        env.no_progress_steps = 0
        env._sync_bfs_for_ram(ram, st)
        env.prev_bfs = env._get_bfs(ram, st)
        env.best_bfs = env.prev_bfs

        obs = extract_generalist_v3_obs(
            ram,
            st,
            env._get_bfs_field(ram, st),
            env.include_flow_ch,
            env._get_void_mask(ram, st),
            prev_action=env.prev_action,
            prev_b_held=env.prev_b_held,
            prev_c_held=env.prev_c_held,
        )

        o_list: list[np.ndarray] = []
        a_list: list[int] = []
        p_list: list[float] = []
        replay_ok = False
        for a in actions:
            prev_st = env.prev_st
            if prev_st is None or prev_st.hp <= 0 or (not prev_st.kid_alive):
                break
            o_list.append(obs.copy())
            a_list.append(int(a))
            obs, _, tm, tr, inf = env.step(int(a))
            p_list.append(float(inf["bfs_progress"]))
            if inf["won"]:
                st_end = env.prev_st
                if (not inf["died"]) and (not inf["warp_trap"]) and (st_end is not None and st_end.hp > 0):
                    replay_ok = True
                break
            if tm or tr or inf["died"] or inf["warp_trap"]:
                break
    finally:
        env.sticky_prob = saved_sticky
        env.stall_steps = saved_stall
        env.max_steps = saved_max

    if replay_ok and o_list:
        return (
            True,
            np.asarray(o_list, dtype=np.float16),
            np.asarray(a_list, dtype=np.int16),
            np.asarray(p_list, dtype=np.float16),
        )
    return False, None, None, None


def _recover_from_state_v3(
    env: GeneralistV3KidEnv,
    is_proc: bool,
    target_idx: int,
    helmet_id: int,
    jitter_frames: int,
    prefix_actions: list[int],
    snap_z: bytes,
    start_prev_action: int | None,
    start_prev_b: bool,
    start_prev_c: bool,
    rng: np.random.Generator,
    budget_steps: int = 16000,
    max_recovery_steps: int = 700,
    time_limit_s: float = 24.0,
) -> tuple[bool, np.ndarray | None, np.ndarray | None, np.ndarray | None, int]:
    """Fast Go-Explore v3 recovery search from a rewound student mistake savestate to the true exit flag."""
    t0 = time.perf_counter()
    env.env.em.set_state(zlib.decompress(snap_z))
    ram0 = env.env.get_ram()
    st0 = read_state(ram0)
    if st0.hp <= 0 or (not st0.kid_alive) or (not st0.in_game) or st0.level_id != env.stage.level_id:
        return False, None, None, None, 0

    env.step_count = 0
    env.prev_action = start_prev_action
    env.prev_b_held = start_prev_b
    env.prev_c_held = start_prev_c
    env.prev_st = st0
    env.start_lives = st0.lives
    env.no_progress_steps = 0

    wb = u16(ram0, ADDR_LEVEL_WIDTH_BLK)
    hb = u16(ram0, ADDR_LEVEL_HEIGHT_BLK)
    is_vertical = hb > wb or (st0.flag_y < st0.kid_y - 240)

    solver_bfs_cache: OrderedDict[tuple[int, str], tuple[np.ndarray, int, int] | None] = OrderedDict()

    def get_solver_field(ram: np.ndarray, st: KidState) -> tuple[np.ndarray, int, int] | None:
        crc = layout_crc(ram)
        mode = _helmet_bfs_mode(st.helmet)
        k = (crc, mode)
        if k in solver_bfs_cache:
            solver_bfs_cache.move_to_end(k)
            return solver_bfs_cache[k]
        bf = compute_solver_bfs(ram, st, mode)
        solver_bfs_cache[k] = bf
        if len(solver_bfs_cache) > 24:
            solver_bfs_cache.popitem(last=False)
        return bf

    def get_solver_dist(ram: np.ndarray, st: KidState) -> float:
        bf = get_solver_field(ram, st)
        if bf is None:
            return float(abs(st.kid_x - st.flag_x) + abs(st.kid_y - st.flag_y)) / 16.0
        dist, dw, dh = bf
        kx = min(dw - 1, max(0, st.kid_x // 16))
        ky = min(dh - 1, max(0, st.kid_y // 16))
        return float(dist[ky, kx])

    start_sbfs = max(get_solver_dist(ram0, st0), 1.0)

    def cell_key(st: KidState, bfs_val: float) -> tuple[int, int, int, int, int]:
        cell_px = 16 if (bfs_val <= 48.0 or wb <= 80) else 24
        res = 1 if cell_px == 16 else 0
        tp_flag = 1 if (0 < st.telepad_timer < 90) else 0
        return (res, st.kid_x // cell_px, st.kid_y // cell_px, st.helmet, tp_flag)

    archive: dict[tuple[int, int, int, int, int], dict[str, Any]] = {
        cell_key(st0, start_sbfs): {
            "bfs": start_sbfs,
            "steps": 0,
            "visits": 0,
            "state_z": snap_z,
            "actions": [],
            "prev_action": start_prev_action,
            "prev_b": start_prev_b,
            "prev_c": start_prev_c,
            "hp": st0.hp,
            "helmet": st0.helmet,
            "x": st0.kid_x,
            "y": st0.kid_y,
        }
    }

    best_bfs = start_sbfs
    sim_steps = 0

    while sim_steps < budget_steps and (time.perf_counter() - t0) < time_limit_s:
        cells = list(archive.values())
        if len(cells) == 1:
            node = cells[0]
        else:
            r_sel = rng.random()
            if best_bfs <= 20.0 and r_sel < 0.35:
                near_cells = [c for c in cells if c["bfs"] <= best_bfs + 8.0]
                if near_cells:
                    sc = np.array([-3.0 * c["bfs"] - 1.5 * math.sqrt(c["visits"]) for c in near_cells], dtype=np.float64)
                    top_k = np.argsort(-sc)[: min(6, len(near_cells))]
                    s = sc[top_k] - sc[top_k].max()
                    p = np.exp(s / 4.0)
                    p /= p.sum()
                    node = near_cells[int(rng.choice(top_k, p=p))]
                else:
                    node = min(cells, key=lambda c: c["bfs"])
            elif r_sel < 0.82:
                scores = np.array(
                    [
                        -150.0 * (c["bfs"] / start_sbfs)
                        - 5.5 * math.sqrt(c["visits"])
                        + 2.0 * min(c["hp"], 3)
                        - 0.008 * c["steps"]
                        for c in cells
                    ],
                    dtype=np.float64,
                )
                top_k = np.argsort(-scores)[: min(8, len(cells))]
                sc = scores[top_k] - scores[top_k].max()
                p = np.exp(sc / 8.0)
                p /= p.sum()
                node = cells[int(rng.choice(top_k, p=p))]
            elif r_sel < 0.92:
                vis = np.array([1.0 / ((1.0 + c["visits"]) ** 1.5) for c in cells], dtype=np.float64)
                vis /= vis.sum()
                node = cells[int(rng.choice(len(cells), p=vis))]
            else:
                if is_vertical:
                    ys_arr = np.array([c["y"] for c in cells], dtype=np.float64)
                    y_span = max(float(ys_arr.max() - ys_arr.min()), 16.0)
                    ext = (ys_arr.max() - ys_arr) / y_span
                else:
                    xs_arr = np.array([c["x"] for c in cells], dtype=np.float64)
                    x_span = max(float(xs_arr.max() - xs_arr.min()), 16.0)
                    ext = ((xs_arr - xs_arr.min()) / x_span) if (st0.flag_x >= st0.kid_x) else ((xs_arr.max() - xs_arr) / x_span)
                w = np.array([(0.2 + ext[i]) / (1.0 + c["visits"]) for i, c in enumerate(cells)], dtype=np.float64)
                w /= w.sum()
                node = cells[int(rng.choice(len(cells), p=w))]

        node["visits"] += 1
        if node["steps"] >= max_recovery_steps - 10:
            continue

        env.env.em.set_state(zlib.decompress(node["state_z"]))
        env.step_count = node["steps"]
        env.prev_action = node["prev_action"]
        env.prev_b_held = node["prev_b"]
        env.prev_c_held = node["prev_c"]
        ram = env.env.get_ram()
        st = read_state(ram)
        env.prev_st = st
        env.start_lives = st.lives

        cur_actions = list(node["actions"])
        cur_sbfs = node["bfs"]
        if cur_sbfs <= 14.0:
            burst_len = int(rng.integers(8, 18))
        elif cur_sbfs <= 32.0:
            burst_len = int(rng.integers(14, 28))
        else:
            burst_len = int(rng.integers(20, 48))
        force_explore = node["visits"] >= 5

        cur_a = 0
        hold_left = 0

        for _ in range(burst_len):
            if env.step_count >= max_recovery_steps:
                break
            if hold_left <= 0:
                ram_now = env.env.get_ram()
                st_now = env.prev_st
                assert st_now is not None
                sbf = get_solver_field(ram_now, st_now)
                cur_sbfs = get_solver_dist(ram_now, st_now)
                geom = _sense_local_geometry(ram_now, st_now, wb, hb)
                near_flag = cur_sbfs <= 14.0
                if near_flag:
                    ddx = float(st_now.flag_x - st_now.kid_x)
                    ddy = float(st_now.flag_y - st_now.kid_y)
                    mag = max(1.0, math.hypot(ddx, ddy))
                    fdx, fdy = ddx / mag, ddy / mag
                else:
                    fdx, fdy = _solver_flow_dir(sbf, st_now.kid_x, st_now.kid_y, st_now.flag_x, st_now.flag_y)
                cur_a, hold_left = _propose_macro_v3(
                    rng,
                    fdx,
                    fdy,
                    st_now.helmet,
                    False,
                    geom,
                    wb,
                    force_explore,
                    near_flag,
                )
                if cur_sbfs <= 28.0 and cur_a != 9:
                    hold_left = min(hold_left, 4)
            hold_left -= 1

            st_n, won, died, warp_trap = env.step_fast(cur_a)
            cur_actions.append(cur_a)
            sim_steps += 1

            if won and (not died) and (not warp_trap) and st_n.hp > 0:
                # Verify full stitched trajectory from frame 0 first; fallback to verified snap replay
                full_actions = prefix_actions + cur_actions
                ok, o_seq, a_seq, p_seq = _verify_full_replay(
                    env, is_proc, target_idx, helmet_id, jitter_frames, full_actions
                )
                if ok:
                    return True, o_seq, a_seq, p_seq, sim_steps
                ok_s, o_s, a_s, p_s = _verify_snap_replay(
                    env, snap_z, start_prev_action, start_prev_b, start_prev_c, cur_actions
                )
                if ok_s:
                    return True, o_s, a_s, p_s, sim_steps
                break

            if died or warp_trap:
                break

            # Hard hp > 0 corpse guard BEFORE updating best_bfs or archive!
            if st_n.hp <= 0 or (not st_n.kid_alive) or (not st_n.in_game) or st_n.level_id != env.stage.level_id:
                break

            ram_n = env.env.get_ram()
            cur_sbfs = get_solver_dist(ram_n, st_n)
            if cur_sbfs < best_bfs:
                best_bfs = cur_sbfs

            ck = cell_key(st_n, cur_sbfs)
            existing = archive.get(ck)
            better = (
                existing is None
                or cur_sbfs < existing["bfs"] - 1.0
                or (
                    abs(cur_sbfs - existing["bfs"]) <= 1.0
                    and (st_n.hp > existing["hp"] or len(cur_actions) < existing["steps"] - 8)
                )
            )
            valid_pose = (
                st_n.movement in (0, 1, 2, 4, 5, 6)
                or (st_n.helmet in (1, 2) and st_n.movement == 3)
                or existing is None
            )
            if better and valid_pose:
                archive[ck] = {
                    "bfs": cur_sbfs,
                    "steps": len(cur_actions),
                    "visits": 0 if existing is None else min(existing["visits"], 1),
                    "state_z": zlib.compress(env.env.em.get_state(), level=1),
                    "actions": list(cur_actions),
                    "prev_action": env.prev_action,
                    "prev_b": env.prev_b_held,
                    "prev_c": env.prev_c_held,
                    "hp": st_n.hp,
                    "helmet": st_n.helmet,
                    "x": st_n.kid_x,
                    "y": st_n.kid_y,
                }

    return False, None, None, None, sim_steps


def harvest_job_v3(job: dict[str, Any]) -> dict[str, Any]:
    """Run one student rollout; on failure/stall, rewind 14..22 steps and harvest verified v3 recovery."""
    assert _STUDENT_SD is not None
    t0 = time.perf_counter()

    is_proc = bool(job["is_proc"])
    target_idx = int(job["target_idx"])
    helmet_id = int(job["helmet_id"])
    jitter = int(job["jitter"])
    sticky_p = float(job["sticky_prob"])
    temp = float(job["temp"])
    rewind_min = int(job["rewind_min"])
    rewind_max = int(job["rewind_max"])
    max_student_steps = int(job["max_student_steps"])
    stall_steps = int(job["stall_steps"])
    budget_steps = int(job["budget_steps"])
    time_limit_s = float(job["time_limit_s"])
    recoveries_only = bool(job["recoveries_only"])
    seed = int(job["seed"])

    rng = np.random.default_rng(seed)
    policy = GeneralistV3ConvGRU(**_MODEL_KWARGS)
    policy.load_state_dict(_STUDENT_SD)
    policy.eval()

    env = GeneralistV3KidEnv(
        bench_dir=_BENCH_DIR,
        split="train",
        proc_pool_dir=(_PROC_POOL_DIR if is_proc and _PROC_POOL_DIR else None),
        proc_prob=0.0,
        frame_skip=4,
        max_steps=max_student_steps,
        stall_steps=stall_steps,
        sticky_prob=sticky_p,
        random_helmet_prob=0.0,
        start_jitter_max=0,
        frontier_prob=0.0,
        seed=seed,
    )

    if is_proc:
        obs, _ = env.reset(proc_id=target_idx, helmet_id=helmet_id, jitter_frames=jitter)
    else:
        obs, _ = env.reset(stage_idx=target_idx, helmet_id=helmet_id, jitter_frames=jitter)

    hx = policy.initial_state(1, torch.device("cpu"))
    ring: deque[tuple[bytes, int | None, bool, bool, int, bool]] = deque(maxlen=rewind_max + 4)
    a_hist: list[int] = []
    student_won = False
    best_bfs_prog = 0.0

    with torch.no_grad():
        while True:
            cur_st = env.prev_st
            healthy = bool(
                cur_st is not None
                and cur_st.hp > 0
                and cur_st.kid_alive
                and cur_st.in_game
                and cur_st.level_id == env.stage.level_id
            )
            ring.append(
                (
                    zlib.compress(env.env.em.get_state(), level=1),
                    env.prev_action,
                    env.prev_b_held,
                    env.prev_c_held,
                    len(a_hist),
                    healthy,
                )
            )
            logits, _, hx = policy(torch.from_numpy(obs).view(1, 1, -1), hx)
            if temp <= 1e-6:
                act = int(logits[0, 0].argmax().item())
            else:
                probs = torch.softmax(logits[0, 0] / temp, dim=-1).numpy()
                act = int(rng.choice(NUM_GEN_V3_ACTIONS, p=probs))

            obs, _, tm, tr, inf = env.step(act)
            # Record exact executed action (accounts for sticky_prob!) so replay with sticky_prob=0 is bit-identical
            exec_a = int(env.prev_action) if env.prev_action is not None else act
            a_hist.append(exec_a)
            best_bfs_prog = max(best_bfs_prog, float(inf["bfs_progress"]))
            if inf["won"]:
                st_end = env.prev_st
                if (not inf["died"]) and (not inf["warp_trap"]) and (st_end is not None and st_end.hp > 0):
                    student_won = True
                break
            if tm or tr:
                break

    stage_meta = env.stage
    base_row = {
        "is_proc": is_proc,
        "stage_idx": target_idx,
        "proc_id": target_idx if is_proc else -1,
        "level_id": int(stage_meta.level_id),
        "hex_id": stage_meta.hex_id,
        "donor_hex_id": stage_meta.donor_hex_id,
        "archetype": stage_meta.archetype,
        "stage_name": stage_meta.name,
        "tier": stage_meta.tier,
        "helmet_id": helmet_id,
        "student_steps": len(a_hist),
        "student_bfs_prog": round(best_bfs_prog, 4),
    }

    if student_won:
        if recoveries_only:
            env.close()
            return {
                **base_row,
                "kind": "student_win_skipped",
                "solved": False,
                "win_len": len(a_hist),
                "sim_steps": 0,
                "elapsed_s": round(time.perf_counter() - t0, 1),
                "obs_seq": None,
                "act_seq": None,
                "prog_seq": None,
            }
        ok, o_seq, a_seq, p_seq = _verify_full_replay(env, is_proc, target_idx, helmet_id, jitter, a_hist)
        env.close()
        return {
            **base_row,
            "kind": "student_win" if ok else "student_win_replay_fail",
            "solved": bool(ok),
            "win_len": int(len(a_seq)) if a_seq is not None else 0,
            "sim_steps": 0,
            "elapsed_s": round(time.perf_counter() - t0, 1),
            "obs_seq": o_seq,
            "act_seq": a_seq,
            "prog_seq": p_seq,
        }

    # Student failed or stalled: rewind 14..22 steps to a verified healthy savestate & run v3 Go-Explore recovery!
    ring_list = list(ring)
    rewind_k = int(rng.integers(rewind_min, rewind_max + 1))
    pick_idx = max(0, len(ring_list) - 1 - rewind_k)
    while pick_idx > 0 and not ring_list[pick_idx][5]:
        pick_idx -= 1
    if not ring_list[pick_idx][5]:
        # Fallback: pick earliest healthy snapshot in ring
        healthy_indices = [idx for idx, item in enumerate(ring_list) if item[5]]
        if not healthy_indices:
            env.close()
            return {
                **base_row,
                "kind": "failed_no_healthy_snap",
                "solved": False,
                "win_len": 0,
                "sim_steps": 0,
                "elapsed_s": round(time.perf_counter() - t0, 1),
                "obs_seq": None,
                "act_seq": None,
                "prog_seq": None,
            }
        pick_idx = healthy_indices[0]

    snap_z, prev_a, prev_b, prev_c, prefix_len, _ = ring_list[pick_idx]
    ok, o_seq, a_seq, p_seq, sim_steps = _recover_from_state_v3(
        env=env,
        is_proc=is_proc,
        target_idx=target_idx,
        helmet_id=helmet_id,
        jitter_frames=jitter,
        prefix_actions=a_hist[:prefix_len],
        snap_z=snap_z,
        start_prev_action=prev_a,
        start_prev_b=prev_b,
        start_prev_c=prev_c,
        rng=rng,
        budget_steps=budget_steps,
        max_recovery_steps=max_student_steps,
        time_limit_s=time_limit_s,
    )
    env.close()
    return {
        **base_row,
        "kind": "dagger_recovery" if ok else "failed",
        "solved": bool(ok),
        "rewind_steps": len(a_hist) - prefix_len,
        "win_len": int(len(a_seq)) if a_seq is not None else 0,
        "sim_steps": int(sim_steps),
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "obs_seq": o_seq,
        "act_seq": a_seq,
        "prog_seq": p_seq,
    }


def save_dagger_v3_dataset(
    out_dir: Path,
    episodes: list[tuple[dict[str, Any], np.ndarray, np.ndarray, np.ndarray | None]],
    all_rows: list[dict[str, Any]],
    elapsed_s: float,
    jobs_total: int,
    ckpt_path: str,
) -> dict[str, Any]:
    """Save dataset in the EXACT same NPZ schema as `scripts/solve_train_stages_v3.py`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    arrays: dict[str, np.ndarray] = {}
    n_eps = len(episodes)

    ep_stage_idx = np.zeros(n_eps, dtype=np.int32)
    ep_level_id = np.zeros(n_eps, dtype=np.int32)
    ep_helmet_id = np.zeros(n_eps, dtype=np.int32)
    ep_is_proc = np.zeros(n_eps, dtype=np.int8)
    ep_proc_id = np.full(n_eps, -1, dtype=np.int32)
    ep_lengths = np.zeros(n_eps, dtype=np.int32)

    real_solved_hex: set[str] = set()
    proc_solved_ids: set[int] = set()
    proc_by_arch: dict[str, int] = {a: 0 for a in ARCHETYPES}
    helmets_used: dict[int, int] = {}
    student_wins = 0
    dagger_recoveries = 0

    for i, (meta, obs_seq, act_seq, prog_seq) in enumerate(episodes):
        is_p = 1 if meta["is_proc"] else 0
        s_idx = int(meta["stage_idx"])
        lid = int(meta["level_id"])
        hid = int(meta["helmet_id"])
        pid = int(meta["proc_id"])

        arrays[f"obs_{i}"] = obs_seq.astype(np.float16, copy=False)
        arrays[f"act_{i}"] = act_seq.astype(np.int16, copy=False)
        arrays[f"meta_{i}"] = np.array([s_idx, lid, hid, is_p, pid], dtype=np.int32)
        if prog_seq is not None and len(prog_seq) == len(act_seq):
            arrays[f"bfs_prog_{i}"] = prog_seq.astype(np.float16, copy=False)

        ep_stage_idx[i] = s_idx
        ep_level_id[i] = lid
        ep_helmet_id[i] = hid
        ep_is_proc[i] = is_p
        ep_proc_id[i] = pid
        ep_lengths[i] = len(act_seq)

        helmets_used[hid] = helmets_used.get(hid, 0) + 1
        if meta.get("kind") == "student_win":
            student_wins += 1
        else:
            dagger_recoveries += 1

        if is_p:
            proc_solved_ids.add(pid)
            arch = str(meta.get("archetype", ""))
            if arch in proc_by_arch:
                proc_by_arch[arch] += 1
        else:
            real_solved_hex.add(str(meta["hex_id"]))

    arrays["num_episodes"] = np.array(n_eps, dtype=np.int32)
    arrays["ep_stage_idx"] = ep_stage_idx
    arrays["ep_level_id"] = ep_level_id
    arrays["ep_helmet_id"] = ep_helmet_id
    arrays["ep_is_proc"] = ep_is_proc
    arrays["ep_proc_id"] = ep_proc_id
    arrays["ep_lengths"] = ep_lengths

    np.savez_compressed(out_dir / "dataset.npz", **arrays)

    total_steps = int(ep_lengths.sum()) if n_eps > 0 else 0
    real_eps = int(np.sum(ep_is_proc == 0))
    proc_eps = int(np.sum(ep_is_proc == 1))
    summary = {
        "ckpt": ckpt_path,
        "elapsed_s": round(elapsed_s, 1),
        "jobs_total": int(jobs_total),
        "total_episodes": int(n_eps),
        "student_wins": int(student_wins),
        "dagger_recoveries": int(dagger_recoveries),
        "real_episodes": real_eps,
        "proc_episodes": proc_eps,
        "real_train_solved_count": len(real_solved_hex),
        "real_train_solved_hex": sorted(real_solved_hex),
        "proc_solved_count": len(proc_solved_ids),
        "proc_solved_by_archetype": proc_by_arch,
        "helmets_episode_counts": {str(k): v for k, v in sorted(helmets_used.items())},
        "total_steps": total_steps,
        "dataset_path": str(out_dir / "dataset.npz"),
        "rows": all_rows,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Harvest v3 DAgger recoveries on TRAIN direct + proc WRAM stages.")
    ap.add_argument("--ckpt", "--student-ckpt", dest="ckpt", required=True, help="Student GeneralistV3ConvGRU checkpoint")
    ap.add_argument("--out-dir", required=True, help="Output directory for dataset.npz and summary.json")
    ap.add_argument("--bench-dir", default="archives/generalist_bench")
    ap.add_argument("--proc-pool-dir", default="archives/proc_wram_pool")
    ap.add_argument("--temp", type=float, default=0.35, help="Student rollout sampling temperature")
    ap.add_argument("--sticky-prob", type=float, default=0.02, help="Mild sticky-action perturbation during student rollout")
    ap.add_argument("--rollouts-per-stage", type=int, default=2, help="Student rollouts per real train direct stage")
    ap.add_argument("--proc-count", type=int, default=40, help="Diverse procedural WRAM stages to include (0 to disable)")
    ap.add_argument("--skip-real", action="store_true")
    ap.add_argument("--skip-proc", action="store_true")
    ap.add_argument("--tiers", default="easy,medium,hard", help="Allowed real train tiers (never unseen)")
    ap.add_argument("--only-stages", default="", help="Optional comma-separated real train hex IDs e.g. 0x00,0x17")
    ap.add_argument("--rewind-min", type=int, default=14)
    ap.add_argument("--rewind-max", type=int, default=22)
    ap.add_argument("--max-student-steps", type=int, default=900)
    ap.add_argument("--stall-steps", type=int, default=140)
    ap.add_argument("--budget-steps", type=int, default=16000, help="Go-Explore v3 recovery search step budget")
    ap.add_argument("--time-limit", type=float, default=24.0, help="Go-Explore v3 recovery time limit per job (s)")
    ap.add_argument("--recoveries-only", action="store_true", help="Only save teacher recoveries (drop clean student wins)")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed-offset", type=int, default=0)
    return ap


def main() -> None:
    args = build_arg_parser().parse_args()
    if args.rewind_min < 1 or args.rewind_max < args.rewind_min:
        raise ValueError(f"Invalid rewind window: [{args.rewind_min}, {args.rewind_max}]")

    out_dir = Path(args.out_dir)
    manifest = json.loads(Path(args.bench_dir, "manifest.json").read_text())
    allowed_tiers = {t.strip() for t in args.tiers.split(",") if t.strip()}
    only_set = {x.strip().lower() for x in args.only_stages.split(",") if x.strip()} if args.only_stages else None

    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    raw_sd = ck["model"] if isinstance(ck, dict) and "model" in ck else ck
    sd = {k: v.detach().cpu() for k, v in raw_sd.items()}
    model_kwargs = _infer_model_kwargs(sd)

    jobs: list[dict[str, Any]] = []
    if not args.skip_real:
        for idx, st in enumerate(manifest["train"]):
            if st.get("tier") not in allowed_tiers:
                continue
            state_file = str(st.get("state_file", ""))
            if "unseen" in state_file:
                raise AssertionError(f"ZERO LEAKAGE VIOLATION: refused unseen state {state_file}")
            hid_hex = str(st["hex_id"])
            if only_set is not None and hid_hex.lower() not in only_set:
                continue
            for k in range(args.rollouts_per_stage):
                hlm = 0 if k == 0 else (((idx * 3 + k * 2 + args.seed_offset) % 9) + 1)
                jit = k * 2
                jobs.append(
                    {
                        "is_proc": False,
                        "target_idx": idx,
                        "helmet_id": hlm,
                        "jitter": jit,
                        "sticky_prob": args.sticky_prob,
                        "temp": args.temp,
                        "rewind_min": args.rewind_min,
                        "rewind_max": args.rewind_max,
                        "max_student_steps": args.max_student_steps,
                        "stall_steps": args.stall_steps,
                        "budget_steps": args.budget_steps,
                        "time_limit_s": args.time_limit,
                        "recoveries_only": args.recoveries_only,
                        "seed": 31000 + idx * 53 + k * 13 + args.seed_offset * 997,
                    }
                )

    if not args.skip_proc and args.proc_count > 0:
        proc_manifest_path = Path(args.proc_pool_dir) / "manifest.json"
        if not proc_manifest_path.exists():
            raise FileNotFoundError(f"Procedural WRAM pool manifest not found: {proc_manifest_path}")
        proc_jobs = select_diverse_proc_jobs(
            args.proc_pool_dir,
            proc_count=args.proc_count,
            proc_budget=args.budget_steps,
            proc_time_limit=args.time_limit,
            proc_max_ep_steps=args.max_student_steps,
            seed_offset=args.seed_offset,
        )
        for j_i, (_, pid, hlm, _, _, _, _) in enumerate(proc_jobs):
            jobs.append(
                {
                    "is_proc": True,
                    "target_idx": int(pid),
                    "helmet_id": int(hlm),
                    "jitter": (j_i % 3) * 2,
                    "sticky_prob": args.sticky_prob,
                    "temp": args.temp,
                    "rewind_min": args.rewind_min,
                    "rewind_max": args.rewind_max,
                    "max_student_steps": args.max_student_steps,
                    "stall_steps": args.stall_steps,
                    "budget_steps": args.budget_steps,
                    "time_limit_s": args.time_limit,
                    "recoveries_only": args.recoveries_only,
                    "seed": 61000 + int(pid) * 37 + j_i * 7 + args.seed_offset * 997,
                }
            )

    n_real_jobs = sum(1 for j in jobs if not j["is_proc"])
    n_proc_jobs = sum(1 for j in jobs if j["is_proc"])
    print(
        f"Harvesting v3 DAgger recoveries from {args.ckpt} across {len(jobs)} jobs "
        f"({n_real_jobs} real train direct + {n_proc_jobs} proc WRAM, temp={args.temp}, "
        f"rewind={args.rewind_min}..{args.rewind_max}, workers={args.workers})...",
        flush=True,
    )

    t0 = time.perf_counter()
    ctx = mp.get_context("spawn")
    episodes: list[tuple[dict[str, Any], np.ndarray, np.ndarray, np.ndarray | None]] = []
    all_rows: list[dict[str, Any]] = []

    with ctx.Pool(
        processes=args.workers,
        initializer=_init_dagger_v3,
        initargs=(sd, model_kwargs, args.bench_dir, args.proc_pool_dir),
    ) as pool:
        for r in pool.imap_unordered(harvest_job_v3, jobs):
            obs_seq = r.pop("obs_seq")
            act_seq = r.pop("act_seq")
            prog_seq = r.pop("prog_seq")
            all_rows.append(r)
            if r["solved"] and obs_seq is not None and act_seq is not None:
                episodes.append((r, obs_seq, act_seq, prog_seq))
            tag = "PROC" if r["is_proc"] else "REAL"
            print(
                f"  [{tag}] {r['hex_id']:9s} {r['stage_name'][:30]:30s} h={r['helmet_id']} -> "
                f"{r['kind']:16s} len={r['win_len']:4d} s_bfs={r['student_bfs_prog']*100:5.1f}% ({r['elapsed_s']:5.1f}s)",
                flush=True,
            )

    elapsed = time.perf_counter() - t0
    summary = save_dagger_v3_dataset(out_dir, episodes, all_rows, elapsed, len(jobs), args.ckpt)
    print(
        f"\nDAgger v3 harvest complete in {summary['elapsed_s']}s: "
        f"{summary['total_episodes']}/{len(jobs)} verified wins "
        f"({summary['student_wins']} student wins + {summary['dagger_recoveries']} recoveries, "
        f"{summary['real_episodes']} real + {summary['proc_episodes']} proc, "
        f"{summary['total_steps']:,} steps) -> {summary['dataset_path']}",
        flush=True,
    )


if __name__ == "__main__":
    main()

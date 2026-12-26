#!/usr/bin/env python3
"""Online DAgger Recovery Harvester (STRICTLY on TRAIN stages, ZERO unseen leakage!).

Rolls out the current student `GeneralistConvGRU` across solved TRAIN stages with
random helmets (0..9), startup jitter (0..12 frames), and 5% sticky noise.
Whenever the student dies or stalls, rewinds 14 steps before the mistake and invokes
the fast Go-Explore Search Teacher directly from that off-policy state to find a
verified TRUE-EXIT-FLAG recovery trajectory.

Cures BC covariate shift (O(T^2 e) -> O(T e)) and multiplies dataset diversity!
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import time
import zlib
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np
import torch

from scripts.solve_train_stages import _propose_macro
from src.generalist_env import GeneralistKidEnv
from src.generalist_model import GeneralistConvGRU
from src.generalist_obs import GEN_OBS_DIM, NUM_GEN_ACTIONS
from src.kc_ram import read_state
from src.platformer_bfs import local_flow_dir

_STUDENT_SD: dict[str, torch.Tensor] | None = None
_BENCH_DIR = "archives/generalist_bench"


def _init_dagger(sd: dict[str, torch.Tensor], bench_dir: str) -> None:
    global _STUDENT_SD, _BENCH_DIR
    torch.set_num_threads(1)
    _STUDENT_SD = sd
    _BENCH_DIR = bench_dir


def _recover_from_state(
    env: GeneralistKidEnv,
    snap_z: bytes,
    start_prev_b: bool,
    start_prev_c: bool,
    rng: np.random.Generator,
    budget_steps: int = 18000,
    time_limit_s: float = 28.0,
) -> tuple[list[np.ndarray], list[int]] | None:
    """Fast local Go-Explore recovery from a rewound off-policy student mistake state to the exit flag."""
    t0 = time.perf_counter()
    env.env.em.set_state(zlib.decompress(snap_z))
    env.step_count = 0
    env.prev_b_held = start_prev_b
    env.prev_c_held = start_prev_c
    ram0 = env.env.get_ram()
    st0 = read_state(ram0)
    env.prev_st = st0
    env.prev_bfs = env._get_bfs(ram0, st0)
    env.best_bfs = env.prev_bfs
    env.start_lives = st0.lives
    env.no_progress_steps = 0

    def ckey(st, bv: float) -> tuple[int, int, int]:
        return (1, st.kid_x // 16, st.kid_y // 16) if bv <= 20.0 else (0, st.kid_x // 32, st.kid_y // 32)

    archive: dict[tuple[int, int, int], dict[str, Any]] = {
        ckey(st0, env.prev_bfs): {
            "bfs": env.prev_bfs,
            "steps": 0,
            "visits": 0,
            "state_z": snap_z,
            "actions": [],
            "prev_b": start_prev_b,
            "prev_c": start_prev_c,
            "hp": st0.hp,
        }
    }

    win_actions: list[int] | None = None
    sim = 0
    while sim < budget_steps and (time.perf_counter() - t0) < time_limit_s and win_actions is None:
        cells = list(archive.values())
        if len(cells) == 1:
            node = cells[0]
        else:
            scores = np.array([-c["bfs"] - 20.0 * np.sqrt(c["visits"]) + 6.0 * min(c["hp"], 3) for c in cells])
            if rng.random() < 0.75:
                tk = np.argsort(-scores)[: min(6, len(cells))]
                sc = scores[tk] - scores[tk].max()
                p = np.exp(sc / 16.0)
                p /= p.sum()
                node = cells[int(rng.choice(tk, p=p))]
            else:
                vis = np.array([1.0 / (1.0 + c["visits"]) for c in cells])
                vis /= vis.sum()
                node = cells[int(rng.choice(len(cells), p=vis))]
        node["visits"] += 1
        if node["steps"] >= 700:
            continue

        env.env.em.set_state(zlib.decompress(node["state_z"]))
        env.step_count = node["steps"]
        env.prev_b_held = node["prev_b"]
        env.prev_c_held = node["prev_c"]
        ram = env.env.get_ram()
        st = read_state(ram)
        env.prev_st = st
        env.prev_bfs = env._get_bfs(ram, st)
        env.best_bfs = min(env.best_bfs, env.prev_bfs)
        env.start_lives = st.lives
        env.no_progress_steps = 0

        cur_a_seq = list(node["actions"])
        blen = int(rng.integers(8, 20)) if node["bfs"] <= 18.0 else int(rng.integers(20, 48))
        force_ex = node["visits"] >= 3
        cur_a = 0
        hold = 0

        for _ in range(blen):
            if hold <= 0:
                rm = env.env.get_ram()
                sn = env.prev_st
                bf = env._get_bfs_field(rm, sn)
                if env.prev_bfs <= 14.0:
                    ddx, ddy = float(sn.flag_x - sn.kid_x), float(sn.flag_y - sn.kid_y)
                    mag = max(1.0, float(np.hypot(ddx, ddy)))
                    cur_a, hold = _propose_macro(rng, ddx / mag, ddy / mag, sn.helmet, False, rng.random() < 0.3)
                    hold = min(hold, 2)
                else:
                    fdx, fdy = local_flow_dir(bf, sn.kid_x, sn.kid_y, float(sn.flag_x - sn.kid_x), float(sn.flag_y - sn.kid_y))
                    cur_a, hold = _propose_macro(rng, fdx, fdy, sn.helmet, env.prev_enemy_near, force_ex)
            hold -= 1
            _, _, term, _, info = env.step(cur_a)
            cur_a_seq.append(cur_a)
            sim += 1
            if info["won"]:
                win_actions = cur_a_seq
                break
            if info["died"] or info["warp_trap"] or term:
                break
            sn = env.prev_st
            if sn.in_game and sn.kid_alive and sn.level_id == env.stage.level_id:
                ck = ckey(sn, env.prev_bfs)
                ex = archive.get(ck)
                if ex is None or env.prev_bfs < ex["bfs"] - 1.0:
                    archive[ck] = {
                        "bfs": env.prev_bfs,
                        "steps": len(cur_a_seq),
                        "visits": 0,
                        "state_z": zlib.compress(env.env.em.get_state(), level=1),
                        "actions": list(cur_a_seq),
                        "prev_b": env.prev_b_held,
                        "prev_c": env.prev_c_held,
                        "hp": sn.hp,
                    }

    if win_actions is None:
        return None

    # Replay cleanly from snap_z to collect exact (obs, act) pairs
    env.env.em.set_state(zlib.decompress(snap_z))
    env.step_count = 0
    env.prev_b_held = start_prev_b
    env.prev_c_held = start_prev_c
    ram = env.env.get_ram()
    st = read_state(ram)
    env.prev_st = st
    env.prev_bfs = env._get_bfs(ram, st)
    env.best_bfs = env.prev_bfs
    env.start_lives = st.lives
    env.no_progress_steps = 0

    from src.generalist_obs import extract_generalist_obs
    obs = extract_generalist_obs(ram, st, env._get_bfs_field(ram, st), True, env._get_void_mask(ram, st))
    o_l, a_l = [], []
    ok = False
    for a in win_actions:
        o_l.append(obs.copy())
        a_l.append(int(a))
        obs, _, tm, tr, inf = env.step(a)
        if inf["won"]:
            ok = True
            break
        if tm or tr:
            break
    return (o_l, a_l) if ok else None


def harvest_job(job: tuple[int, int, int, float, int]) -> dict[str, Any]:
    stage_idx, helmet_id, jitter, sticky_p, seed = job
    assert _STUDENT_SD is not None
    rng = np.random.default_rng(seed)
    policy = GeneralistConvGRU()
    policy.load_state_dict(_STUDENT_SD)
    policy.eval()

    env = GeneralistKidEnv(
        bench_dir=_BENCH_DIR,
        split="train",
        frame_skip=4,
        max_steps=800,
        stall_steps=110,
        sticky_prob=sticky_p,
        random_helmet_prob=0.0,
        start_jitter_max=0,
        frontier_prob=0.0,
        seed=seed,
    )
    obs, _ = env.reset(stage_idx=stage_idx, helmet_id=helmet_id, jitter_frames=jitter)
    hx = policy.initial_state(1, torch.device("cpu"))

    # Ring buffer of last 18 states so we can rewind ~14 steps before any mistake!
    ring: deque[tuple[bytes, bool, bool, int]] = deque(maxlen=18)
    o_hist: list[np.ndarray] = []
    a_hist: list[int] = []
    student_won = False

    with torch.no_grad():
        while True:
            ring.append((zlib.compress(env.env.em.get_state(), level=1), env.prev_b_held, env.prev_c_held, len(a_hist)))
            logits, _, hx = policy(torch.from_numpy(obs).view(1, 1, -1), hx)
            # Mild temperature 0.55 explores realistic near-policy deviations!
            probs = torch.softmax(logits[0, 0] / 0.55, dim=-1).numpy()
            a = int(rng.choice(NUM_GEN_ACTIONS, p=probs))
            o_hist.append(obs.copy())
            a_hist.append(a)
            obs, _, tm, tr, inf = env.step(a)
            if inf["won"]:
                student_won = True
                break
            if tm or tr:
                break

    if student_won:
        env.close()
        return {
            "stage_idx": stage_idx, "level_id": env.stage.level_id, "hex_id": env.stage.hex_id,
            "helmet_id": helmet_id, "kind": "student_win", "ok": True,
            "obs_seq": np.asarray(o_hist, dtype=np.float16),
            "act_seq": np.asarray(a_hist, dtype=np.int16),
        }

    # Student failed/stalled: rewind to earliest state in ring (~14-18 steps before failure) & recover!
    snap_z, pb, pc, prefix_len = ring[0]
    env.sticky_prob = 0.0
    env.stall_steps = 700
    env.max_steps = 800
    rec = _recover_from_state(env, snap_z, pb, pc, rng, budget_steps=24000, time_limit_s=32.0)
    env.close()
    if rec is None:
        return {
            "stage_idx": stage_idx, "level_id": env.stage.level_id, "hex_id": env.stage.hex_id,
            "helmet_id": helmet_id, "kind": "failed", "ok": False, "obs_seq": None, "act_seq": None,
        }
    rec_o, rec_a = rec
    full_o = o_hist[:prefix_len] + rec_o
    full_a = a_hist[:prefix_len] + rec_a
    return {
        "stage_idx": stage_idx, "level_id": env.stage.level_id, "hex_id": env.stage.hex_id,
        "helmet_id": helmet_id, "kind": "dagger_recovery", "ok": True,
        "obs_seq": np.asarray(full_o, dtype=np.float16),
        "act_seq": np.asarray(full_a, dtype=np.int16),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--student-ckpt", required=True)
    ap.add_argument("--stage-hexes", required=True, help="Comma-separated TRAIN hex IDs to harvest recoveries on")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--rollouts-per-stage", type=int, default=4)
    ap.add_argument("--workers", type=int, default=10)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(Path(_BENCH_DIR, "manifest.json").read_text())
    target_hexes = {x.strip().lower() for x in args.stage_hexes.split(",") if x.strip()}

    ck = torch.load(args.student_ckpt, map_location="cpu", weights_only=False)
    sd = {k: v.detach().cpu() for k, v in (ck["model"] if "model" in ck else ck).items()}

    jobs = []
    for idx, st in enumerate(manifest["train"]):
        if st["hex_id"].lower() not in target_hexes:
            continue
        for k in range(args.rollouts_per_stage):
            hlm = 0 if k == 0 else ((idx * 3 + k * 2) % 9) + 1
            jit = k * 3
            sticky = 0.04 if k >= 1 else 0.02
            jobs.append((idx, hlm, jit, sticky, 9000 + idx * 41 + k * 7))

    print(f"Harvesting DAgger recoveries across {len(jobs)} noisy multi-helmet TRAIN rollouts ({args.workers} workers)...")
    t0 = time.perf_counter()
    ctx = mp.get_context("spawn")
    with ctx.Pool(processes=args.workers, initializer=_init_dagger, initargs=(sd, _BENCH_DIR)) as pool:
        results = pool.map(harvest_job, jobs)

    arrays: dict[str, np.ndarray] = {}
    ep_i = 0
    s_wins = 0
    d_recs = 0
    for r in results:
        if r["ok"] and r["obs_seq"] is not None:
            arrays[f"obs_{ep_i}"] = r["obs_seq"]
            arrays[f"act_{ep_i}"] = r["act_seq"]
            arrays[f"meta_{ep_i}"] = np.array([r["stage_idx"], r["level_id"], r["helmet_id"]], dtype=np.int32)
            ep_i += 1
            if r["kind"] == "student_win":
                s_wins += 1
            else:
                d_recs += 1
    np.savez_compressed(out_dir / "dataset.npz", **arrays)
    total_steps = sum(len(arrays[f"act_{i}"]) for i in range(ep_i))
    print(
        f"DAgger harvest complete in {time.perf_counter()-t0:.1f}s: "
        f"{ep_i}/{len(jobs)} verified wins ({s_wins} student wins + {d_recs} teacher recoveries, {total_steps:,} steps)!"
    )


if __name__ == "__main__":
    main()

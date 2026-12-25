"""Fast parallel multi-seed closed-loop evaluator powered by Blood 0.0.19 (`libkc.dylib`).

Evaluates 26 closed-loop Genesis Plus GX rollouts across clean, unseen stock BLW2,
startup-jitter, and 1% sticky-action suites in ~8-12 seconds across 8 workers using
zero-copy SharedMemory FP32 weights and fused `BloodKernel.step_ram`.
"""
from __future__ import annotations

import multiprocessing as mp
from multiprocessing import shared_memory
import time
import zlib
from pathlib import Path
from typing import Any

import numpy as np
import stable_retro as retro

from src.actions import ACTION_TABLE
from src.blood_kernel import BloodKernel, HX_DIM, TOTAL_PARAMS, pack_model_weights_f32
from src.kc_ram import LEVEL_BLW2, LEVEL_PLETHORA, read_heady_pos, read_state
from src.native_mdp import NATIVE_FRAME_SKIP, step_native
from src.struct_model import StructKidPolicy


def _eval_worker_batch(args: tuple[str, list[dict[str, Any]]]) -> list[dict[str, Any]]:
    shm_name, jobs = args
    shm = shared_memory.SharedMemory(name=shm_name)
    weights = np.ndarray((TOTAL_PARAMS,), dtype=np.float32, buffer=shm.buf)
    bk = BloodKernel()
    env = retro.make("KidChameleon-Genesis-v0", state="BlueLakeWoods1", render_mode=None)
    env.reset()

    results: list[dict[str, Any]] = []
    hx = np.zeros(HX_DIM, dtype=np.float32)

    for job in jobs:
        env.em.set_state(zlib.decompress(job["state_z"]))
        rng = np.random.default_rng(job["seed"])
        sj_max = int(job["start_jitter_max"])
        if sj_max > 0:
            for _ in range(int(rng.integers(0, sj_max + 1))):
                env.step(ACTION_TABLE[0])

        hx.fill(0.0)
        ram = env.get_ram()
        st = read_state(ram)
        prev_lvl = st.level_id
        start_lives = st.lives
        prev_a = 0
        jp = float(job["jitter_prob"])
        tgt = job["target_level"]
        stop_end = bool(job["stop_on_ending"])
        max_steps = int(job["max_steps"])

        won = False
        best_x = st.kid_x
        best_prog_step = 0
        stage_steps = 0
        visited_cave = st.kid_y >= 460
        blw2_upper = st.level_id == LEVEL_BLW2 and st.kid_x >= 400 and st.kid_y < 360 and visited_cave
        best_bhp = st.boss_hp
        best_hy = -100
        min_bhp = st.boss_hp

        for _ in range(max_steps):
            ram = env.get_ram()
            act_greedy, _, _ = bk.step_ram(ram, weights, hx, mode=0)
            if jp > 0.0 and rng.random() < jp:
                a_idx = prev_a
            else:
                a_idx = act_greedy
            prev_a = a_idx

            st, trans, _, _ = step_native(env, a_idx, prev_lvl, frame_skip=NATIVE_FRAME_SKIP)
            stage_steps += 1
            if st.level_id == LEVEL_PLETHORA:
                min_bhp = min(min_bhp, st.boss_hp)

            if stop_end and st.is_ending:
                won = True
                min_bhp = 0
                break
            if trans:
                if tgt is not None and st.level_id == tgt:
                    won = True
                    break
                if prev_lvl == LEVEL_BLW2 and st.level_id == 0x02:
                    break
                prev_lvl = st.level_id
                hx.fill(0.0)
                stage_steps = 0
                best_x = st.kid_x
                best_prog_step = 0
                visited_cave = st.kid_y >= 460
                blw2_upper = False
                best_bhp = st.boss_hp
                best_hy = -100
                continue
            if st.lives < start_lives:
                break

            if st.in_game and st.kid_alive:
                if prev_lvl == LEVEL_BLW2:
                    if st.kid_y >= 460 or (0 < st.telepad_timer < 90):
                        visited_cave = True
                    if visited_cave and not blw2_upper and st.kid_x >= 400 and st.kid_y < 360:
                        blw2_upper = True
                        best_x = st.kid_x
                        best_prog_step = stage_steps
                    if 0 < st.telepad_timer < 90:
                        best_prog_step = stage_steps
                if st.kid_x > best_x + 8:
                    best_x = st.kid_x
                    best_prog_step = stage_steps
                if prev_lvl == LEVEL_PLETHORA:
                    _, hy_now, dt_now = read_heady_pos(env.get_ram())
                    if st.boss_hp < best_bhp:
                        best_bhp = st.boss_hp
                        best_prog_step = stage_steps
                    elif hy_now > best_hy + 10:
                        best_hy = hy_now
                        best_prog_step = stage_steps
                    elif st.boss_hp == 0 and dt_now > 0:
                        best_prog_step = stage_steps

            stag_cap = 850 if prev_lvl == LEVEL_PLETHORA else 450
            if stage_steps - best_prog_step > stag_cap:
                break

        results.append({"suite": job["suite"], "won": won, "min_bhp": int(min_bhp)})

    env.close()
    shm.close()
    return results


def evaluate_policy_blood(
    model: StructKidPolicy,
    seed_dir: Path,
    num_workers: int = 8,
) -> dict[str, Any]:
    """Run fast 26-rollout parallel Blood eval suite across clean, OOD, jitter, and sticky conditions."""
    t0 = time.perf_counter()
    blw1_z = (seed_dir / "blw1_start.state.z").read_bytes()
    blw2_z = (seed_dir / "blw2_start.state.z").read_bytes()
    pleth_z = (seed_dir / "plethora_start.state.z").read_bytes()
    stock_blw2_z = (seed_dir / "stock_blw2.state.z").read_bytes()

    jobs: list[dict[str, Any]] = [
        {"suite": "full_clean", "state_z": blw1_z, "target_level": None, "stop_on_ending": True, "jitter_prob": 0.0, "start_jitter_max": 0, "max_steps": 5200, "seed": 1001},
        {"suite": "stock_blw2_clean", "state_z": stock_blw2_z, "target_level": LEVEL_PLETHORA, "stop_on_ending": False, "jitter_prob": 0.0, "start_jitter_max": 0, "max_steps": 2600, "seed": 1002},
    ]
    for k in range(6):
        jobs.append({"suite": "full_start_jitter", "state_z": blw1_z, "target_level": None, "stop_on_ending": True, "jitter_prob": 0.0, "start_jitter_max": 10, "max_steps": 5200, "seed": 9000 + 100 * k})
        jobs.append({"suite": "full_sticky_1pct", "state_z": blw1_z, "target_level": None, "stop_on_ending": True, "jitter_prob": 0.01, "start_jitter_max": 6, "max_steps": 5200, "seed": 9000 + 100 * k})
        jobs.append({"suite": "blw2_sticky_1pct", "state_z": blw2_z, "target_level": LEVEL_PLETHORA, "stop_on_ending": False, "jitter_prob": 0.01, "start_jitter_max": 6, "max_steps": 2600, "seed": 9000 + 100 * k})
        jobs.append({"suite": "pleth_sticky_1pct", "state_z": pleth_z, "target_level": None, "stop_on_ending": True, "jitter_prob": 0.01, "start_jitter_max": 6, "max_steps": 2800, "seed": 9000 + 100 * k})

    shm = shared_memory.SharedMemory(create=True, size=TOTAL_PARAMS * 4)
    try:
        w_arr = np.ndarray((TOTAL_PARAMS,), dtype=np.float32, buffer=shm.buf)
        pack_model_weights_f32(model, out=w_arr)

        n_w = min(num_workers, len(jobs))
        buckets: list[list[dict[str, Any]]] = [[] for _ in range(n_w)]
        for i, j in enumerate(jobs):
            buckets[i % n_w].append(j)

        ctx = mp.get_context("spawn")
        with ctx.Pool(processes=n_w) as pool:
            nested = pool.map(_eval_worker_batch, [(shm.name, b) for b in buckets])
        flat = [r for sub in nested for r in sub]
    finally:
        shm.close()
        shm.unlink()

    by_suite: dict[str, list[bool]] = {}
    for r in flat:
        by_suite.setdefault(r["suite"], []).append(bool(r["won"]))

    full_clean = all(by_suite["full_clean"])
    stock_blw2_clean = all(by_suite["stock_blw2_clean"])
    full_sj = float(np.mean(by_suite["full_start_jitter"]))
    full_s1 = float(np.mean(by_suite["full_sticky_1pct"]))
    blw2_s1 = float(np.mean(by_suite["blw2_sticky_1pct"]))
    pleth_s1 = float(np.mean(by_suite["pleth_sticky_1pct"]))

    composite = (
        (1000.0 if full_clean else 0.0)
        + (400.0 if stock_blw2_clean else 0.0)
        + 400.0 * full_sj
        + 600.0 * full_s1
        + 350.0 * blw2_s1
        + 350.0 * pleth_s1
    )
    return {
        "full_clean": full_clean,
        "stock_blw2_clean": stock_blw2_clean,
        "full_start_jitter": round(full_sj, 4),
        "full_sticky_1pct": round(full_s1, 4),
        "blw2_sticky_1pct": round(blw2_s1, 4),
        "pleth_sticky_1pct": round(pleth_s1, 4),
        "composite": round(composite, 2),
        "eval_sec": round(time.perf_counter() - t0, 2),
    }


if __name__ == "__main__":
    import json
    import torch

    ckpt = Path("checkpoints/hill_climb_v2_cal/best.pt")
    sd = torch.load(ckpt, map_location="cpu", weights_only=True)
    m = StructKidPolicy()
    m.load_state_dict(sd["model"])
    m.eval()
    res = evaluate_policy_blood(m, Path("checkpoints/hill_climb_v2"), num_workers=8)
    print("BLOOD_EVAL_26:", json.dumps(res, indent=2))

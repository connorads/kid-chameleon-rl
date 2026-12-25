"""Benchmark stable-retro multiprocessing throughput on Apple Silicon."""
from __future__ import annotations

import multiprocessing as mp
import time
import numpy as np
import stable_retro as retro


def _worker(n_frames: int) -> tuple[float, float, float]:
    env = retro.make("KidChameleon-Genesis-v0", state="BlueLakeWoods1", render_mode=None)
    env.reset()
    act = np.zeros(len(env.buttons), dtype=np.int8)
    act[env.buttons.index("RIGHT")] = 1
    st = env.em.get_state()
    t0 = time.perf_counter()
    for i in range(n_frames):
        env.step(act)
        if i % 500 == 499:
            env.em.set_state(st)
    dt = time.perf_counter() - t0
    t_s0 = time.perf_counter()
    for _ in range(200):
        env.em.set_state(st)
    set_ms = (time.perf_counter() - t_s0) / 200 * 1000
    t_g0 = time.perf_counter()
    for _ in range(200):
        _ = env.em.get_state()
    get_ms = (time.perf_counter() - t_g0) / 200 * 1000
    env.close()
    return n_frames / dt, set_ms, get_ms


def main() -> None:
    frames_per_worker = 3000
    for n_procs in (1, 4, 8, 10):
        t0 = time.perf_counter()
        with mp.Pool(n_procs) as pool:
            res = pool.map(_worker, [frames_per_worker] * n_procs)
        wall = time.perf_counter() - t0
        sum_fps = sum(r[0] for r in res)
        eff_fps = frames_per_worker * n_procs / wall
        avg_set = sum(r[1] for r in res) / n_procs
        avg_get = sum(r[2] for r in res) / n_procs
        print(
            f"procs={n_procs:2d}  sum_fps={sum_fps:9.1f}  wall_eff_fps={eff_fps:9.1f}  "
            f"set_ms={avg_set:.3f}  get_ms={avg_get:.3f}  wall={wall:.2f}s"
        )


if __name__ == "__main__":
    main()

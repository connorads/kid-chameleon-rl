"""Honest, comprehensive parallel evaluator for the GeneralistConvGRU Kid Chameleon benchmark.

Evaluates strictly on TRUE EXIT FLAG CLEARS (`is_level_clear`), never counting Elsewhere
telepad warps as wins:
1. All 35 Training stages (clean Kid + random helmet)
2. All 16 Strictly Held-Out Unseen stages (clean Kid + assigned helmets + 5% sticky noise)
3. Per-tier diagnostics (easy, medium, hard, direct=easy+medium+hard, gated)
4. Exact failure-mode accounting (TRUE_WIN, DIED, TIMEOUT, WARP_TRAP)
5. Sequential Campaign playthrough (start at Blue Lake Woods 1, NO Level 2 warp)
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import time
from pathlib import Path
from typing import Any

import numpy as np
import stable_retro as retro
import torch

from src.actions import ACTION_START, ACTION_TABLE, BTN_IDX
from src.generalist_env import GeneralistKidEnv
from src.generalist_model import GeneralistConvGRU
from src.generalist_obs import GEN_ACTION_INDICES, NUM_GEN_ACTIONS, extract_generalist_obs
from src.kc_ram import GAME_MODE_TITLECARD, read_state
from src.platformer_bfs import compute_gravity_bfs_and_void

_STATE_DICT: dict[str, torch.Tensor] | None = None
_BENCH_DIR: str = "archives/generalist_bench"
_INCLUDE_FLOW: bool = True


def _init_worker(sd: dict[str, torch.Tensor], bench_dir: str, include_flow: bool) -> None:
    global _STATE_DICT, _BENCH_DIR, _INCLUDE_FLOW
    torch.set_num_threads(1)
    _STATE_DICT = sd
    _BENCH_DIR = bench_dir
    _INCLUDE_FLOW = include_flow


def _run_job(job: tuple[str, int, int, float, int, int, bool]) -> dict[str, Any]:
    split, stage_idx, helmet_id, sticky_p, jitter, max_steps, deterministic = job
    assert _STATE_DICT is not None
    policy = GeneralistConvGRU()
    policy.load_state_dict(_STATE_DICT)
    policy.eval()

    env = GeneralistKidEnv(
        bench_dir=_BENCH_DIR,
        split=split,
        frame_skip=4,
        max_steps=max_steps,
        stall_steps=260,
        sticky_prob=sticky_p,
        random_helmet_prob=0.0,
        start_jitter_max=0,
        frontier_prob=0.0,
        include_flow_ch=_INCLUDE_FLOW,
        seed=2000 + stage_idx * 37 + helmet_id * 11 + int(sticky_p * 100),
    )
    obs, _ = env.reset(stage_idx=stage_idx, helmet_id=helmet_id, jitter_frames=jitter)
    hx = policy.initial_state(1, torch.device("cpu"))
    rng = np.random.default_rng(999 + stage_idx * 19 + helmet_id)
    counts = np.zeros(NUM_GEN_ACTIONS, dtype=np.int32)
    total_rew = 0.0

    with torch.no_grad():
        while True:
            x = torch.from_numpy(obs).view(1, 1, -1)
            logits, _, hx = policy(x, hx)
            if deterministic:
                act = int(logits[0, 0].argmax().item())
            else:
                probs = torch.softmax(logits[0, 0], dim=-1).numpy()
                act = int(rng.choice(NUM_GEN_ACTIONS, p=probs))
            counts[act] += 1
            obs, rew, term, trunc, info = env.step(act)
            total_rew += rew
            if term or trunc:
                break

    env.close()
    steps = max(int(info["steps"]), 1)
    if info["won"]:
        outcome = "WIN"
    elif info["warp_trap"]:
        outcome = "WARP_TRAP"
    elif info["died"]:
        outcome = "DIED"
    else:
        outcome = "TIMEOUT"

    p = counts / float(steps)
    ent = float(-np.sum(p * np.log(np.clip(p, 1e-9, 1.0))))
    return {
        "split": split,
        "stage_idx": stage_idx,
        "level_id": info["level_id"],
        "stage_name": info["stage_name"],
        "tier": info["tier"],
        "start_helmet": helmet_id,
        "end_helmet": info["end_helmet"],
        "sticky_p": sticky_p,
        "outcome": outcome,
        "won": bool(info["won"]),
        "died": bool(info["died"]),
        "warp_trap": bool(info["warp_trap"]),
        "bfs_progress": float(info["bfs_progress"]),
        "steps": steps,
        "return": float(total_rew),
        "helmet_pickups": int(info["helmet_pickups"]),
        "enemies_killed": int(info["enemies_killed"]),
        "special_frac": float(info["special_uses"]) / float(steps),
        "entropy": ent,
    }


def _agg(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {"n": 0, "win": 0.0, "bfs": 0.0, "died": 0.0, "timeout": 0.0, "warp_trap": 0.0, "kills": 0.0, "pickups": 0.0}
    return {
        "n": len(rows),
        "win": round(float(np.mean([r["won"] for r in rows])), 4),
        "bfs": round(float(np.mean([r["bfs_progress"] for r in rows])), 4),
        "died": round(float(np.mean([r["outcome"] == "DIED" for r in rows])), 4),
        "timeout": round(float(np.mean([r["outcome"] == "TIMEOUT" for r in rows])), 4),
        "warp_trap": round(float(np.mean([r["outcome"] == "WARP_TRAP" for r in rows])), 4),
        "kills": round(float(np.mean([r["enemies_killed"] for r in rows])), 2),
        "pickups": round(float(np.mean([r["helmet_pickups"] for r in rows])), 2),
        "entropy": round(float(np.mean([r["entropy"] for r in rows])), 3),
    }


def evaluate_generalist(
    state_dict: dict[str, torch.Tensor],
    bench_dir: str = "archives/generalist_bench",
    workers: int = 8,
    max_steps: int = 900,
    include_flow: bool = True,
    quick: bool = False,
) -> dict[str, Any]:
    manifest = json.loads((Path(bench_dir) / "manifest.json").read_text())
    n_train = len(manifest["train"])
    n_unseen = len(manifest["unseen"])

    jobs: list[tuple[str, int, int, float, int, int, bool]] = []
    tags: list[str] = []

    # Train: clean Kid (+ rotating helmet when full eval)
    for i in range(n_train):
        jobs.append(("train", i, 0, 0.0, 0, max_steps, True))
        tags.append("train_clean")
        if not quick:
            jobs.append(("train", i, (i % 9) + 1, 0.0, 2, max_steps, True))
            tags.append("train_helmet")

    # Unseen: ALWAYS evaluate clean Kid + rotating helmet + 5% sticky!
    for i in range(n_unseen):
        jobs.append(("unseen", i, 0, 0.0, 0, max_steps, True))
        tags.append("unseen_clean")
        jobs.append(("unseen", i, (i % 9) + 1, 0.0, 2, max_steps, True))
        tags.append("unseen_helmet")
        if not quick:
            jobs.append(("unseen", i, 0, 0.05, 4, max_steps, True))
            tags.append("unseen_sticky5")

    cpu_sd = {k: v.detach().cpu() for k, v in state_dict.items()}
    t0 = time.perf_counter()
    ctx = mp.get_context("spawn")
    with ctx.Pool(processes=workers, initializer=_init_worker, initargs=(cpu_sd, bench_dir, include_flow)) as pool:
        results = pool.map(_run_job, jobs)
    elapsed = time.perf_counter() - t0

    for tag, r in zip(tags, results):
        r["tag"] = tag

    train_c = [r for r in results if r["tag"] == "train_clean"]
    train_all = [r for r in results if r["split"] == "train"]
    unseen_c = [r for r in results if r["tag"] == "unseen_clean"]
    unseen_h = [r for r in results if r["tag"] == "unseen_helmet"]
    unseen_s = [r for r in results if r["tag"] == "unseen_sticky5"]
    unseen_all = [r for r in results if r["split"] == "unseen"]

    unseen_direct = [r for r in unseen_c if r["tier"] != "gated"]
    train_direct = [r for r in train_c if r["tier"] != "gated"]

    by_tier_train = {t: _agg([r for r in train_c if r["tier"] == t]) for t in ("easy", "medium", "hard", "gated")}
    by_tier_unseen = {t: _agg([r for r in unseen_c if r["tier"] == t]) for t in ("easy", "medium", "hard", "gated")}

    # Honest composite score: heavily rewards TRUE UNSEEN FLAG WINS + direct progress
    u_dir_win = float(np.mean([r["won"] for r in unseen_direct])) if unseen_direct else 0.0
    u_all_win = float(np.mean([r["won"] for r in unseen_all])) if unseen_all else 0.0
    u_dir_bfs = float(np.mean([r["bfs_progress"] for r in unseen_direct])) if unseen_direct else 0.0
    t_dir_win = float(np.mean([r["won"] for r in train_direct])) if train_direct else 0.0
    composite = 50.0 * u_dir_win + 20.0 * u_all_win + 20.0 * u_dir_bfs + 10.0 * t_dir_win

    return {
        "elapsed_s": round(elapsed, 2),
        "composite": round(composite, 2),
        "train_clean": _agg(train_c),
        "train_direct": _agg(train_direct),
        "train_all": _agg(train_all),
        "unseen_clean": _agg(unseen_c),
        "unseen_direct": _agg(unseen_direct),
        "unseen_helmet": _agg(unseen_h),
        "unseen_sticky5": _agg(unseen_s),
        "unseen_all": _agg(unseen_all),
        "by_tier_train": by_tier_train,
        "by_tier_unseen": by_tier_unseen,
        "rows": results,
    }


def evaluate_sequential_campaign(
    state_dict: dict[str, torch.Tensor],
    max_stages: int = 12,
    max_steps_per_stage: int = 1800,
    include_flow: bool = True,
) -> dict[str, Any]:
    """Run a real sequential campaign from Blue Lake Woods 1 with 3 lives (NO L2 warp)."""
    policy = GeneralistConvGRU()
    policy.load_state_dict({k: v.detach().cpu() for k, v in state_dict.items()})
    policy.eval()

    env = retro.make("KidChameleon-Genesis-v0", state="BlueLakeWoods1", render_mode=None)
    env.reset()
    noop = np.zeros(12, dtype=np.int8)
    start_btn = ACTION_TABLE[ACTION_START]

    st = read_state(env.get_ram())
    while not (st.in_game and st.kid_alive and st.kid_x > 0):
        env.step(noop)
        st = read_state(env.get_ram())

    stages_cleared: list[int] = []
    visited: list[int] = [int(st.level_id)]
    hx = policy.initial_state(1, torch.device("cpu"))
    bfs_cache: dict[int, tuple[np.ndarray, int, int] | None] = {}
    prev_b = prev_c = False
    cur_lvl = int(st.level_id)
    stage_steps = 0
    total_steps = 0

    with torch.no_grad():
        while len(stages_cleared) < max_stages and total_steps < max_stages * max_steps_per_stage:
            ram = env.get_ram()
            st = read_state(ram)
            if not st.in_game:
                env.step(start_btn if (total_steps % 8 == 0) else noop)
                total_steps += 1
                continue
            if st.lives == 0 and not st.kid_alive:
                break
            if int(st.level_id) != cur_lvl:
                cur_lvl = int(st.level_id)
                visited.append(cur_lvl)
                hx = policy.initial_state(1, torch.device("cpu"))
                stage_steps = 0

            if cur_lvl not in bfs_cache:
                bfs_cache[cur_lvl] = compute_gravity_bfs_and_void(ram, st)
            cached = bfs_cache[cur_lvl]
            bf = (cached[0], cached[2], cached[3]) if cached is not None else None
            vm = cached[1] if cached is not None else None
            obs = extract_generalist_obs(ram, st, bf, include_flow, vm)
            logits, _, hx = policy(torch.from_numpy(obs).view(1, 1, -1), hx)
            act = int(logits[0, 0].argmax().item())
            btn = ACTION_TABLE[GEN_ACTION_INDICES[act]]
            req_b, req_c = bool(btn[BTN_IDX["B"]]), bool(btn[BTN_IDX["C"]])
            btn0 = btn.copy()
            if req_b and prev_b and st.movement != 3:
                btn0[BTN_IDX["B"]] = 0
            if req_c and prev_c:
                btn0[BTN_IDX["C"]] = 0

            cleared = False
            for f in range(4):
                env.step(btn0 if f == 0 else btn)
                sm = read_state(env.get_ram())
                if sm.is_level_clear or sm.is_ending:
                    cleared = True
                    stages_cleared.append(cur_lvl)
                    break
            prev_b, prev_c = req_b, req_c
            stage_steps += 1
            total_steps += 1

            if cleared:
                # Advance cleanly past scoreboard & titlecard into next stage
                saw_tc = False
                for ff in range(900):
                    env.step(start_btn if (ff % 16 == 4) else noop)
                    sm = read_state(env.get_ram())
                    if sm.is_ending:
                        break
                    if sm.game_mode == GAME_MODE_TITLECARD:
                        saw_tc = True
                    if saw_tc and sm.in_game and sm.kid_alive and not sm.is_level_clear and int(sm.level_id) != cur_lvl:
                        break
                hx = policy.initial_state(1, torch.device("cpu"))
                stage_steps = 0
            elif stage_steps >= max_steps_per_stage:
                break

    env.close()
    return {
        "stages_cleared_count": len(stages_cleared),
        "stages_cleared_hex": [f"0x{x:02X}" for x in stages_cleared],
        "visited_hex": [f"0x{x:02X}" for x in visited],
        "total_steps": total_steps,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--campaign", action="store_true")
    ap.add_argument("--no-flow", action="store_true")
    ap.add_argument("--out-json", default="")
    args = ap.parse_args()

    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    sd = ckpt["model"] if "model" in ckpt else ckpt
    res = evaluate_generalist(sd, workers=args.workers, include_flow=not args.no_flow, quick=False)
    if args.campaign:
        res["sequential_campaign"] = evaluate_sequential_campaign(sd, include_flow=not args.no_flow)

    print(f"\n=== GENERALIST BENCHMARK REPORT ({args.ckpt}) [{res['elapsed_s']}s] ===")
    print(f"  Composite:      {res['composite']:.2f}")
    print(f"  Train Direct:   win={res['train_direct']['win']*100:5.1f}%  bfs={res['train_direct']['bfs']*100:5.1f}%  (n={res['train_direct']['n']})")
    print(f"  Train Clean:    win={res['train_clean']['win']*100:5.1f}%  bfs={res['train_clean']['bfs']*100:5.1f}%  (n={res['train_clean']['n']})")
    print(f"  Unseen Direct:  win={res['unseen_direct']['win']*100:5.1f}%  bfs={res['unseen_direct']['bfs']*100:5.1f}%  (n={res['unseen_direct']['n']})")
    print(f"  Unseen Clean:   win={res['unseen_clean']['win']*100:5.1f}%  bfs={res['unseen_clean']['bfs']*100:5.1f}%  (n={res['unseen_clean']['n']})")
    print(f"  Unseen Helmet:  win={res['unseen_helmet']['win']*100:5.1f}%  bfs={res['unseen_helmet']['bfs']*100:5.1f}%  (n={res['unseen_helmet']['n']})")
    print(f"  Unseen Sticky5: win={res['unseen_sticky5']['win']*100:5.1f}%  bfs={res['unseen_sticky5']['bfs']*100:5.1f}%  (n={res['unseen_sticky5']['n']})")
    print("  Unseen by tier:", json.dumps(res["by_tier_unseen"]))
    print("\n--- UNSEEN STAGES (CLEAN KID) ---")
    for r in [x for x in res["rows"] if x["tag"] == "unseen_clean"]:
        print(
            f"  0x{r['level_id']:02X} {r['stage_name']:26s} [{r['tier']:6s}] -> "
            f"{r['outcome']:9s} | BFS={r['bfs_progress']*100:5.1f}% | kills={r['enemies_killed']:2d} | steps={r['steps']:4d}"
        )
    if args.campaign:
        print("\n--- SEQUENTIAL CAMPAIGN ---", json.dumps(res["sequential_campaign"]))
    if args.out_json:
        Path(args.out_json).write_text(json.dumps(res, indent=2) + "\n")


if __name__ == "__main__":
    main()

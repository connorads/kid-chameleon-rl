#!/usr/bin/env python3
"""Honest Neural-Guided Test-Time Lookahead Benchmark for GeneralistV3ConvGRU.

Evaluates any `GeneralistV3ConvGRU` checkpoint on the 12 strictly held-out `unseen_direct`
stages (single-life, true exit-flag clears only, zero unseen training) using shallow
receding-horizon savestate lookahead:
- Every `K` steps (`--plan-every 8`), branches `B` candidate macro rollouts (`--branches 6`)
  of length `H` steps (`--horizon 16`) sampled from `GeneralistV3ConvGRU` logits at
  temperature `T` (`--temperature 0.7`, with branch 0 greedy argmax by default).
- Scores each branch by:
      realised_bfs_gain + 0.5 * critic_value - 20.0 * died - 20.0 * warp_trap + 100.0 * won
  where `realised_bfs_gain = root_bfs - end_bfs` (in BFS tile units).
- Restores the exact emulator + environment + GRU root state cleanly before every branch
  and before executing the winning branch prefix, ensuring bit-exact parity.
"""
from __future__ import annotations

import os

os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
import json
import multiprocessing as mp
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import numpy as np
import torch

from src.generalist_v3_env import GeneralistV3KidEnv
from src.generalist_v3_model import GeneralistV3ConvGRU
from src.generalist_v3_obs import NUM_GEN_V3_ACTIONS

_STATE_DICT: dict[str, torch.Tensor] | None = None
_MODEL_KWARGS: dict[str, Any] = {}
_CFG: dict[str, Any] = {}


def _infer_model_kwargs(sd: dict[str, torch.Tensor]) -> dict[str, Any]:
    kw: dict[str, Any] = {}
    if "post_ln.weight" in sd:
        kw["gru_dim"] = int(sd["post_ln.weight"].shape[0])
    if "actor.2.weight" in sd:
        kw["num_actions"] = int(sd["actor.2.weight"].shape[0])
    return kw


@dataclass
class _EnvSnapshot:
    em_state: bytes
    step_count: int
    prev_action: int | None
    prev_b_held: bool
    prev_c_held: bool
    prev_st: Any
    prev_bfs: float
    best_bfs: float
    helmet_pickups: int
    enemies_killed: int
    prev_kills: int
    prev_enemy_near: bool
    combat_c_bonuses: int
    special_uses: int
    climb_steps: int
    no_progress_steps: int
    anchor_x: int
    anchor_y: int
    cur_bfs_field: tuple[np.ndarray, int, int] | None
    cur_void_mask: np.ndarray | None
    cur_layout_crc: int
    bfs_recomputes: int


def _snapshot_env(env: GeneralistV3KidEnv) -> _EnvSnapshot:
    return _EnvSnapshot(
        em_state=env.env.em.get_state(),
        step_count=env.step_count,
        prev_action=env.prev_action,
        prev_b_held=env.prev_b_held,
        prev_c_held=env.prev_c_held,
        prev_st=env.prev_st,
        prev_bfs=env.prev_bfs,
        best_bfs=env.best_bfs,
        helmet_pickups=env.helmet_pickups,
        enemies_killed=env.enemies_killed,
        prev_kills=env.prev_kills,
        prev_enemy_near=env.prev_enemy_near,
        combat_c_bonuses=env.combat_c_bonuses,
        special_uses=env.special_uses,
        climb_steps=env.climb_steps,
        no_progress_steps=env.no_progress_steps,
        anchor_x=env.anchor_x,
        anchor_y=env.anchor_y,
        cur_bfs_field=env._cur_bfs_field,
        cur_void_mask=env._cur_void_mask,
        cur_layout_crc=env._cur_layout_crc,
        bfs_recomputes=env.bfs_recomputes,
    )


def _restore_env(env: GeneralistV3KidEnv, snap: _EnvSnapshot) -> None:
    env.env.em.set_state(snap.em_state)
    env.step_count = snap.step_count
    env.prev_action = snap.prev_action
    env.prev_b_held = snap.prev_b_held
    env.prev_c_held = snap.prev_c_held
    env.prev_st = snap.prev_st
    env.prev_bfs = snap.prev_bfs
    env.best_bfs = snap.best_bfs
    env.helmet_pickups = snap.helmet_pickups
    env.enemies_killed = snap.enemies_killed
    env.prev_kills = snap.prev_kills
    env.prev_enemy_near = snap.prev_enemy_near
    env.combat_c_bonuses = snap.combat_c_bonuses
    env.special_uses = snap.special_uses
    env.climb_steps = snap.climb_steps
    env.no_progress_steps = snap.no_progress_steps
    env.anchor_x = snap.anchor_x
    env.anchor_y = snap.anchor_y
    env._cur_bfs_field = snap.cur_bfs_field
    env._cur_void_mask = snap.cur_void_mask
    env._cur_layout_crc = snap.cur_layout_crc
    env.bfs_recomputes = snap.bfs_recomputes


def _init_worker(
    sd: dict[str, torch.Tensor],
    model_kwargs: dict[str, Any],
    cfg: dict[str, Any],
) -> None:
    global _STATE_DICT, _MODEL_KWARGS, _CFG
    os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
    os.environ["OMP_NUM_THREADS"] = "1"
    torch.set_num_threads(1)
    _STATE_DICT = sd
    _MODEL_KWARGS = model_kwargs
    _CFG = cfg


def _run_lookahead_stage(stage_idx: int) -> dict[str, Any]:
    assert _STATE_DICT is not None
    cfg = _CFG
    t0 = time.perf_counter()

    policy = GeneralistV3ConvGRU(**_MODEL_KWARGS)
    policy.load_state_dict(_STATE_DICT)
    policy.eval()

    env = GeneralistV3KidEnv(
        bench_dir=cfg["bench_dir"],
        split=cfg["split"],
        proc_pool_dir=None,
        proc_prob=0.0,
        frame_skip=4,
        max_steps=cfg["max_steps"],
        stall_steps=cfg["stall_steps"],
        sticky_prob=0.0,
        random_helmet_prob=0.0,
        start_jitter_max=0,
        frontier_prob=0.0,
        include_flow_ch=cfg["include_flow"],
        seed=cfg["seed"] + stage_idx * 97,
    )

    obs, _ = env.reset(stage_idx=stage_idx, helmet_id=0, jitter_frames=0)
    hx = policy.initial_state(1, torch.device("cpu"))
    rng = np.random.default_rng(cfg["seed"] * 13 + stage_idx * 53 + 7)

    branches = int(cfg["branches"])
    horizon = int(cfg["horizon"])
    plan_every = int(cfg["plan_every"])
    temp = float(cfg["temperature"])
    include_greedy = bool(cfg["include_greedy"])
    val_coef = float(cfg["value_coef"])
    death_pen = float(cfg["death_penalty"])
    warp_pen = float(cfg["warp_penalty"])
    win_bonus = float(cfg["win_bonus"])

    counts = np.zeros(NUM_GEN_V3_ACTIONS, dtype=np.int32)
    total_rew = 0.0
    plan_cycles = 0
    greedy_chosen = 0
    info: dict[str, Any] = {}

    with torch.no_grad():
        done = False
        while not done:
            plan_cycles += 1
            root_snap = _snapshot_env(env)
            root_obs = obs.copy()
            root_hx = hx.clone()
            root_bfs = float(env.prev_bfs)

            best_score = -1e18
            best_actions: list[int] = []
            best_won = False
            best_branch_idx = 0

            for b in range(branches):
                _restore_env(env, root_snap)
                b_obs = root_obs
                b_hx = root_hx.clone()
                b_actions: list[int] = []
                b_won = False
                b_died = False
                b_warp = False
                b_stalled = False

                for _ in range(horizon):
                    x = torch.from_numpy(b_obs).view(1, 1, -1)
                    logits, _, b_hx = policy(x, b_hx)
                    if b == 0 and include_greedy:
                        act = int(logits[0, 0].argmax().item())
                    else:
                        probs = torch.softmax(logits[0, 0] / temp, dim=-1).numpy()
                        act = int(rng.choice(NUM_GEN_V3_ACTIONS, p=probs))
                    b_actions.append(act)
                    b_obs, _, b_term, b_trunc, b_info = env.step(act)
                    if b_info["won"]:
                        b_won = True
                        break
                    if b_info["warp_trap"]:
                        b_warp = True
                        break
                    if b_info["died"]:
                        b_died = True
                        break
                    if b_term:
                        b_stalled = True
                        break
                    if b_trunc:
                        break

                end_bfs = 0.0 if b_won else float(env.prev_bfs)
                realised_bfs_gain = root_bfs - end_bfs
                if b_won or b_died or b_warp or b_stalled:
                    critic_val = 0.0
                else:
                    _, val_t, _ = policy(torch.from_numpy(b_obs).view(1, 1, -1), b_hx)
                    critic_val = float(val_t[0, 0].item())

                score = (
                    realised_bfs_gain
                    + val_coef * critic_val
                    - death_pen * float(b_died or b_stalled)
                    - warp_pen * float(b_warp)
                    + win_bonus * float(b_won)
                    - (0.01 * len(b_actions) if b_won else 0.0)
                )
                if score > best_score:
                    best_score = score
                    best_actions = b_actions
                    best_won = b_won
                    best_branch_idx = b

            if best_branch_idx == 0 and include_greedy:
                greedy_chosen += 1

            # Restore exact root state and commit prefix (or full verified winning branch)
            _restore_env(env, root_snap)
            commit_actions = best_actions if best_won else best_actions[:plan_every]
            for act in commit_actions:
                _, _, hx = policy(torch.from_numpy(obs).view(1, 1, -1), hx)
                counts[act] += 1
                obs, rew, term, trunc, info = env.step(act)
                total_rew += rew
                if term or trunc:
                    done = True
                    break

    wall_s = time.perf_counter() - t0
    env.close()

    steps = max(int(info.get("steps", 0)), 1)
    if info.get("won"):
        outcome = "WIN"
    elif info.get("warp_trap"):
        outcome = "WARP_TRAP"
    elif info.get("died"):
        outcome = "DIED"
    else:
        outcome = "TIMEOUT"

    p = counts / float(steps)
    ent = float(-np.sum(p * np.log(np.clip(p, 1e-9, 1.0))))
    return {
        "stage_idx": stage_idx,
        "level_id": int(info["level_id"]),
        "hex_id": str(info["hex_id"]),
        "stage_name": str(info["stage_name"]),
        "tier": str(info["tier"]),
        "outcome": outcome,
        "won": bool(info["won"]),
        "died": bool(info["died"]),
        "warp_trap": bool(info["warp_trap"]),
        "bfs_progress": round(float(info["bfs_progress"]), 4),
        "steps": steps,
        "return": round(float(total_rew), 2),
        "enemies_killed": int(info["enemies_killed"]),
        "helmet_pickups": int(info["helmet_pickups"]),
        "plan_cycles": plan_cycles,
        "greedy_frac": round(greedy_chosen / max(plan_cycles, 1), 3),
        "entropy": round(ent, 3),
        "wall_s": round(wall_s, 2),
    }


def evaluate_lookahead_v3(
    state_dict: dict[str, torch.Tensor],
    bench_dir: str = "archives/generalist_bench",
    split: str = "unseen",
    include_gated: bool = False,
    workers: int = 8,
    branches: int = 6,
    horizon: int = 16,
    plan_every: int = 8,
    temperature: float = 0.7,
    include_greedy: bool = True,
    value_coef: float = 0.5,
    death_penalty: float = 20.0,
    warp_penalty: float = 20.0,
    win_bonus: float = 100.0,
    max_steps: int = 900,
    stall_steps: int = 260,
    include_flow: bool = True,
    seed: int = 42,
    max_stages: int = 0,
) -> dict[str, Any]:
    manifest = json.loads((Path(bench_dir) / "manifest.json").read_text())
    stage_indices = [
        i
        for i, item in enumerate(manifest[split])
        if include_gated or item.get("tier") != "gated"
    ]
    if max_stages > 0:
        stage_indices = stage_indices[:max_stages]

    cpu_sd = {k: v.detach().cpu() for k, v in state_dict.items()}
    model_kwargs = _infer_model_kwargs(cpu_sd)
    cfg = {
        "bench_dir": bench_dir,
        "split": split,
        "branches": branches,
        "horizon": horizon,
        "plan_every": plan_every,
        "temperature": temperature,
        "include_greedy": include_greedy,
        "value_coef": value_coef,
        "death_penalty": death_penalty,
        "warp_penalty": warp_penalty,
        "win_bonus": win_bonus,
        "max_steps": max_steps,
        "stall_steps": stall_steps,
        "include_flow": include_flow,
        "seed": seed,
    }

    t0 = time.perf_counter()
    n_workers = max(1, min(workers, len(stage_indices)))
    if n_workers == 1:
        _init_worker(cpu_sd, model_kwargs, cfg)
        rows = [_run_lookahead_stage(i) for i in stage_indices]
    else:
        ctx = mp.get_context("spawn")
        with ctx.Pool(
            processes=n_workers,
            initializer=_init_worker,
            initargs=(cpu_sd, model_kwargs, cfg),
        ) as pool:
            rows = pool.map(_run_lookahead_stage, stage_indices)
    total_wall_s = time.perf_counter() - t0

    n = len(rows)
    wins = sum(int(r["won"]) for r in rows)
    win_rate = float(wins) / max(n, 1)
    mean_bfs = float(np.mean([r["bfs_progress"] for r in rows])) if rows else 0.0
    avg_stage_s = float(np.mean([r["wall_s"] for r in rows])) if rows else 0.0
    by_tier = {}
    for tier in ("easy", "medium", "hard", "gated"):
        tr = [r for r in rows if r["tier"] == tier]
        if tr:
            by_tier[tier] = {
                "n": len(tr),
                "wins": sum(int(r["won"]) for r in tr),
                "win": round(float(np.mean([r["won"] for r in tr])), 4),
                "bfs": round(float(np.mean([r["bfs_progress"] for r in tr])), 4),
            }

    return {
        "split": f"{split}_all" if include_gated else f"{split}_direct",
        "config": {
            "branches": branches,
            "horizon": horizon,
            "plan_every": plan_every,
            "temperature": temperature,
            "include_greedy": include_greedy,
            "value_coef": value_coef,
            "death_penalty": death_penalty,
            "warp_penalty": warp_penalty,
            "win_bonus": win_bonus,
            "max_steps": max_steps,
            "stall_steps": stall_steps,
            "seed": seed,
        },
        "n": n,
        "wins": wins,
        "win_rate": round(win_rate, 4),
        "mean_bfs": round(mean_bfs, 4),
        "avg_wall_s_per_stage": round(avg_stage_s, 2),
        "total_wall_s": round(total_wall_s, 2),
        "by_tier": by_tier,
        "rows": rows,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Neural-Guided Test-Time Lookahead Benchmark (Generalist v3)")
    ap.add_argument("--ckpt", required=True, help="Path to GeneralistV3ConvGRU checkpoint")
    ap.add_argument("--bench-dir", default="archives/generalist_bench")
    ap.add_argument("--split", default="unseen", choices=["unseen", "train"])
    ap.add_argument("--include-gated", action="store_true")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--branches", "-B", type=int, default=6)
    ap.add_argument("--horizon", "-H", type=int, default=16)
    ap.add_argument("--plan-every", "-K", type=int, default=8)
    ap.add_argument("--temperature", "-T", type=float, default=0.7)
    ap.add_argument("--no-greedy-branch", action="store_true")
    ap.add_argument("--value-coef", type=float, default=0.5)
    ap.add_argument("--death-penalty", type=float, default=20.0)
    ap.add_argument("--warp-penalty", type=float, default=20.0)
    ap.add_argument("--win-bonus", type=float, default=100.0)
    ap.add_argument("--max-steps", type=int, default=900)
    ap.add_argument("--stall-steps", type=int, default=260)
    ap.add_argument("--max-stages", type=int, default=0, help="Optional cap for smoke testing (0 = all)")
    ap.add_argument("--no-flow", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-json", default="")
    return ap


def main() -> None:
    args = build_arg_parser().parse_args()
    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    sd = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt

    res = evaluate_lookahead_v3(
        sd,
        bench_dir=args.bench_dir,
        split=args.split,
        include_gated=args.include_gated,
        workers=args.workers,
        branches=args.branches,
        horizon=args.horizon,
        plan_every=args.plan_every,
        temperature=args.temperature,
        include_greedy=not args.no_greedy_branch,
        value_coef=args.value_coef,
        death_penalty=args.death_penalty,
        warp_penalty=args.warp_penalty,
        win_bonus=args.win_bonus,
        max_steps=args.max_steps,
        stall_steps=args.stall_steps,
        include_flow=not args.no_flow,
        seed=args.seed,
        max_stages=args.max_stages,
    )
    res["ckpt"] = args.ckpt

    print(
        f"\n=== GENERALIST v3 LOOKAHEAD BENCHMARK ({args.ckpt}) ===\n"
        f"  Split:         {res['split']} (single-life, zero unseen training)\n"
        f"  Lookahead:     B={args.branches} branches | H={args.horizon} steps | "
        f"K={args.plan_every} commit | T={args.temperature:.2f}\n"
        f"  Win Rate:      {res['wins']}/{res['n']} ({res['win_rate']*100:5.1f}%)\n"
        f"  Mean BFS:      {res['mean_bfs']*100:5.1f}%\n"
        f"  Avg Wall/Stg:  {res['avg_wall_s_per_stage']:.2f}s (total wall {res['total_wall_s']:.2f}s across {args.workers} workers)"
    )
    print("  By tier:      ", json.dumps(res["by_tier"]))
    print("\n--- PER-STAGE LOOKAHEAD TABLE ---")
    print(f"  {'ID':4s} {'Stage':26s} {'Tier':6s} {'Outcome':9s} {'BFS':>6s} {'Kills':>5s} {'Steps':>5s} {'Plans':>5s} {'Wall':>6s}")
    for r in res["rows"]:
        print(
            f"  {r['hex_id']:4s} {r['stage_name']:26s} {r['tier']:6s} "
            f"{r['outcome']:9s} {r['bfs_progress']*100:5.1f}% {r['enemies_killed']:5d} "
            f"{r['steps']:5d} {r['plan_cycles']:5d} {r['wall_s']:5.2f}s"
        )

    if args.out_json:
        out_p = Path(args.out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(res, indent=2) + "\n")
        print(f"\nSaved lookahead report to {out_p}")


if __name__ == "__main__":
    main()

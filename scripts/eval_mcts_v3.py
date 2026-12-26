#!/usr/bin/env python3
"""Parallel Neural-Guided PUCT + Cell-Transposition Benchmark CLI for GeneralistV3ConvGRU.

Evaluates `receding_puct` (online receding-horizon PUCT + tabu cell memory, no backtracking)
and/or `neural_tree` (full neural-guided best-first PUCT tree search + cell transposition +
deterministic frame-1 replay verification) on `unseen` (default: 12 `unseen_direct` stages)
or `train` stages.

Zero leakage: never trains on or hardcodes any unseen stage IDs or stage-specific rules.
Strict win rule: `won` triggers ONLY on `is_level_clear` or `is_ending` in a single life.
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
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import numpy as np
import torch

from src.blood_v3_kernel import V3PolicyEvaluator
from src.generalist_v3_env import GeneralistV3KidEnv
from src.mcts_v3_planner import (
    NeuralTreeConfig,
    RecedingPUCTConfig,
    run_neural_tree_stage,
    run_receding_puct_stage,
)

_STATE_DICT: dict[str, torch.Tensor] | None = None
_CFG: dict[str, Any] = {}


def _init_worker(sd: dict[str, torch.Tensor], cfg: dict[str, Any]) -> None:
    global _STATE_DICT, _CFG
    os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
    os.environ["OMP_NUM_THREADS"] = "1"
    torch.set_num_threads(1)
    _STATE_DICT = sd
    _CFG = cfg


def _run_stage_worker(stage_idx: int) -> dict[str, Any]:
    assert _STATE_DICT is not None
    cfg = _CFG
    evaluator = V3PolicyEvaluator(_STATE_DICT, backend=str(cfg["backend"]))
    env = GeneralistV3KidEnv(
        bench_dir=cfg["bench_dir"],
        split=cfg["split"],
        proc_pool_dir=None,
        proc_prob=0.0,
        frame_skip=4,
        max_steps=int(cfg["max_steps"]),
        stall_steps=int(cfg["stall_steps"]),
        sticky_prob=0.0,
        random_helmet_prob=0.0,
        start_jitter_max=0,
        frontier_prob=0.0,
        include_flow_ch=bool(cfg["include_flow"]),
        seed=int(cfg["seed"]) + stage_idx * 97,
    )
    try:
        if cfg["mode"] == "receding_puct":
            pcfg = RecedingPUCTConfig(
                sims_per_decision=int(cfg["sims"]),
                top_k_actions=int(cfg["top_k"]),
                macro_hold=int(cfg["macro_hold"]),
                c_puct=float(cfg["c_puct"]),
                temperature=float(cfg["temperature"]),
                value_coef=float(cfg["value_coef"]),
                aux_coef=float(cfg["aux_coef"]),
                tabu_coef=float(cfg["tabu_coef"]),
                death_penalty=float(cfg["death_penalty"]),
                warp_penalty=float(cfg["warp_penalty"]),
                win_bonus=float(cfg["win_bonus"]),
                max_depth=int(cfg["max_depth"]),
                max_steps=int(cfg["max_steps"]),
                stall_steps=int(cfg["stall_steps"]),
                bare_kid_bfs=cfg["bare_kid_bfs"],
                seed=int(cfg["seed"]),
            )
            row = run_receding_puct_stage(env, evaluator, stage_idx, pcfg, helmet_id=int(cfg["helmet_id"]))
        elif cfg["mode"] == "neural_tree":
            tcfg = NeuralTreeConfig(
                time_budget_s=float(cfg["time_budget"]),
                max_steps=int(cfg["max_steps"]),
                batch_expand=int(cfg["batch_expand"]),
                c_puct=float(cfg["c_puct"]),
                temperature=float(cfg["temperature"]),
                max_nodes=int(cfg["max_nodes"]),
                bare_kid_bfs=cfg["bare_kid_bfs"],
                seed=int(cfg["seed"]),
            )
            row = run_neural_tree_stage(env, evaluator, stage_idx, tcfg, helmet_id=int(cfg["helmet_id"]))
        else:
            raise ValueError(f"Unsupported mode {cfg['mode']!r}")
        row["backend"] = evaluator.backend
        row["blood_available"] = evaluator.blood_available
        return row
    finally:
        env.close()


def evaluate_mcts_v3(
    state_dict: dict[str, torch.Tensor],
    mode: str = "neural_tree",
    bench_dir: str = "archives/generalist_bench",
    split: str = "unseen",
    include_gated: bool = False,
    workers: int = 6,
    max_stages: int = 0,
    helmet_id: int = 0,
    backend: str = "auto",
    # receding_puct options
    sims: int = 28,
    top_k: int = 6,
    macro_hold: int = 4,
    max_depth: int = 6,
    value_coef: float = 0.5,
    aux_coef: float = 8.0,
    tabu_coef: float = 2.2,
    death_penalty: float = 25.0,
    warp_penalty: float = 25.0,
    win_bonus: float = 150.0,
    # neural_tree options
    time_budget: float = 45.0,
    batch_expand: int = 4,
    max_nodes: int = 2500,
    bare_kid_bfs: bool | None = None,
    # shared options
    c_puct: float = 1.5,
    temperature: float = 0.9,
    max_steps: int = 900,
    stall_steps: int = 260,
    include_flow: bool = True,
    seed: int = 42,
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
    cfg: dict[str, Any] = {
        "mode": mode,
        "bench_dir": bench_dir,
        "split": split,
        "helmet_id": helmet_id,
        "backend": backend,
        "sims": sims,
        "top_k": top_k,
        "macro_hold": macro_hold,
        "max_depth": max_depth,
        "value_coef": value_coef,
        "aux_coef": aux_coef,
        "tabu_coef": tabu_coef,
        "death_penalty": death_penalty,
        "warp_penalty": warp_penalty,
        "win_bonus": win_bonus,
        "time_budget": time_budget,
        "batch_expand": batch_expand,
        "max_nodes": max_nodes,
        "bare_kid_bfs": bare_kid_bfs,
        "c_puct": c_puct,
        "temperature": temperature,
        "max_steps": max_steps,
        "stall_steps": stall_steps,
        "include_flow": include_flow,
        "seed": seed,
    }

    t0 = time.perf_counter()
    n_workers = max(1, min(workers, len(stage_indices)))
    if n_workers == 1:
        _init_worker(cpu_sd, cfg)
        rows = [_run_stage_worker(i) for i in stage_indices]
    else:
        ctx = mp.get_context("spawn")
        with ctx.Pool(
            processes=n_workers,
            initializer=_init_worker,
            initargs=(cpu_sd, cfg),
        ) as pool:
            rows = pool.map(_run_stage_worker, stage_indices)
    total_wall_s = time.perf_counter() - t0

    n = len(rows)
    wins = sum(int(r["won"]) for r in rows)
    win_rate = float(wins) / max(n, 1)
    mean_bfs = float(np.mean([r["bfs_progress"] for r in rows])) if rows else 0.0
    avg_stage_s = float(np.mean([r["wall_s"] for r in rows])) if rows else 0.0
    solved_stages = [f"{r['hex_id']} {r['stage_name']}" for r in rows if r["won"]]

    by_tier: dict[str, dict[str, Any]] = {}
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
        "mode": mode,
        "split": f"{split}_all" if include_gated else f"{split}_direct",
        "backend": rows[0].get("backend", backend) if rows else backend,
        "blood_available": bool(rows[0].get("blood_available", False)) if rows else False,
        "config": {k: v for k, v in cfg.items() if k not in ("bench_dir",)},
        "n": n,
        "wins": wins,
        "win_rate": round(win_rate, 4),
        "mean_bfs": round(mean_bfs, 4),
        "solved_stages": solved_stages,
        "avg_wall_s_per_stage": round(avg_stage_s, 2),
        "total_wall_s": round(total_wall_s, 2),
        "by_tier": by_tier,
        "rows": rows,
    }


def _print_report(res: dict[str, Any], ckpt_path: str, workers: int) -> None:
    mode = res["mode"]
    print(
        f"\n=== GENERALIST v3 MCTS BENCHMARK [{mode}] ({ckpt_path}) ===\n"
        f"  Split:         {res['split']} (single-life, zero unseen training)\n"
        f"  Backend:       {res['backend']} (blood_dylib={res['blood_available']})\n"
        f"  Win Rate:      {res['wins']}/{res['n']} ({res['win_rate']*100:5.1f}%)\n"
        f"  Mean BFS:      {res['mean_bfs']*100:5.1f}%\n"
        f"  Avg Wall/Stg:  {res['avg_wall_s_per_stage']:.2f}s (total wall {res['total_wall_s']:.2f}s across {workers} workers)"
    )
    print("  By tier:      ", json.dumps(res["by_tier"]))
    if mode == "neural_tree":
        print(f"\n  {'ID':4s} {'Stage':26s} {'Tier':6s} {'Outcome':8s} {'Rep':3s} {'BFS':>6s} {'Steps':>5s} {'Nodes':>5s} {'Cells':>5s} {'Edges':>5s} {'Wall':>6s}")
        for r in res["rows"]:
            rep = "OK" if r.get("replay_verified") else ("-" if not r["won"] else "ERR")
            print(
                f"  {r['hex_id']:4s} {r['stage_name']:26s} {r['tier']:6s} "
                f"{r['outcome']:8s} {rep:3s} {r['bfs_progress']*100:5.1f}% "
                f"{r['steps']:5d} {r['nodes_created']:5d} {r['unique_cells']:5d} "
                f"{r['total_edges']:5d} {r['wall_s']:5.2f}s"
            )
    else:
        print(f"\n  {'ID':4s} {'Stage':26s} {'Tier':6s} {'Outcome':9s} {'BFS':>6s} {'Steps':>5s} {'Cells':>5s} {'Sims':>5s} {'Reuse':>5s} {'Wall':>6s}")
        for r in res["rows"]:
            print(
                f"  {r['hex_id']:4s} {r['stage_name']:26s} {r['tier']:6s} "
                f"{r['outcome']:9s} {r['bfs_progress']*100:5.1f}% {r['steps']:5d} "
                f"{r['unique_cells']:5d} {r['total_sims']:5d} {r['reused_visits']:5d} {r['wall_s']:5.2f}s"
            )


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="AlphaZero-style Neural-Guided PUCT Tree Search Benchmark (Generalist v3)")
    ap.add_argument("--ckpt", default="checkpoints/gen_v3_ppo_r2/best.pt", help="Path to GeneralistV3ConvGRU checkpoint")
    ap.add_argument("--mode", default="neural_tree", choices=["receding_puct", "neural_tree", "both"])
    ap.add_argument("--bench-dir", default="archives/generalist_bench")
    ap.add_argument("--split", default="unseen", choices=["unseen", "train"])
    ap.add_argument("--include-gated", action="store_true")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--max-stages", type=int, default=0)
    ap.add_argument("--helmet-id", type=int, default=0)
    ap.add_argument("--backend", default="auto", choices=["auto", "blood", "torch"])

    # receding_puct params
    ap.add_argument("--sims", type=int, default=28)
    ap.add_argument("--top-k", type=int, default=6)
    ap.add_argument("--macro-hold", type=int, default=4)
    ap.add_argument("--max-depth", type=int, default=6)
    ap.add_argument("--value-coef", type=float, default=0.5)
    ap.add_argument("--aux-coef", type=float, default=8.0)
    ap.add_argument("--tabu-coef", type=float, default=2.2)
    ap.add_argument("--death-penalty", type=float, default=25.0)
    ap.add_argument("--warp-penalty", type=float, default=25.0)
    ap.add_argument("--win-bonus", type=float, default=150.0)

    # neural_tree params
    ap.add_argument("--time-budget", type=float, default=45.0)
    ap.add_argument("--batch-expand", type=int, default=4)
    ap.add_argument("--max-nodes", type=int, default=2500)
    ap.add_argument(
        "--bare-kid-bfs",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Use bare-Kid physics BFS (default: auto-enabled for helmet_id == 0)",
    )

    # shared params
    ap.add_argument("--c-puct", type=float, default=1.5)
    ap.add_argument("--temperature", type=float, default=0.9)
    ap.add_argument("--max-steps", type=int, default=900)
    ap.add_argument("--stall-steps", type=int, default=260)
    ap.add_argument("--no-flow", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-json", default="docs/mcts_v3_unseen_bench.json")
    return ap


def main() -> None:
    args = build_arg_parser().parse_args()
    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    sd = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt

    modes = ["receding_puct", "neural_tree"] if args.mode == "both" else [args.mode]
    results: dict[str, Any] = {}
    for m in modes:
        res = evaluate_mcts_v3(
            sd,
            mode=m,
            bench_dir=args.bench_dir,
            split=args.split,
            include_gated=args.include_gated,
            workers=args.workers,
            max_stages=args.max_stages,
            helmet_id=args.helmet_id,
            backend=args.backend,
            sims=args.sims,
            top_k=args.top_k,
            macro_hold=args.macro_hold,
            max_depth=args.max_depth,
            value_coef=args.value_coef,
            aux_coef=args.aux_coef,
            tabu_coef=args.tabu_coef,
            death_penalty=args.death_penalty,
            warp_penalty=args.warp_penalty,
            win_bonus=args.win_bonus,
            time_budget=args.time_budget,
            batch_expand=args.batch_expand,
            max_nodes=args.max_nodes,
            bare_kid_bfs=args.bare_kid_bfs,
            c_puct=args.c_puct,
            temperature=args.temperature,
            max_steps=args.max_steps,
            stall_steps=args.stall_steps,
            include_flow=not args.no_flow,
            seed=args.seed,
        )
        res["ckpt"] = args.ckpt
        _print_report(res, args.ckpt, args.workers)
        results[m] = res

    if args.out_json:
        out_p = Path(args.out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        payload = results if len(modes) > 1 else results[modes[0]]
        out_p.write_text(json.dumps(payload, indent=2) + "\n")
        print(f"\nSaved MCTS v3 benchmark report to {out_p}")


if __name__ == "__main__":
    main()

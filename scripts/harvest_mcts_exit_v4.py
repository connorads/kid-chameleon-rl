#!/usr/bin/env python3
"""Bare-Kid (h=0) Expert Iteration Teacher Harvest using Upgraded Neural-Tree MCTS v4.

STRICT ZERO LEAKAGE:
- Hardcodes `split="train"` ONLY — NEVER loads or references `split="unseen"`.
- Verifies `archives/synth_wram_pool/manifest.json` has `source_split == "train"`.
- Runs upgraded `run_neural_tree_stage` (`bare_kid_bfs=True`, stall-escape diverse probes,
  30% BFS-agnostic novelty slot, hot uncompressed savestates, strict `hp > 0` corpse guard)
  with `helmet_id=0` ONLY across:
    1. All 26 direct `split="train"` stages (`tier != "gated"`)
    2. N diverse from-scratch synthetic WRAM courses from `archives/synth_wram_pool`
- Replays EVERY winning action sequence deterministically from frame-1 spawn inside
  `GeneralistV3KidEnv` to record exact `(obs, act, bfs_prog, meta)` trajectories:
    obs:      (T, 1616) float32
    act:      (T,) int64
    bfs_prog: (T,) float32 in [0, 1]
    meta:     (5,) int32 -> [stage_idx, level_id, helmet_id=0, is_proc, proc_id]

Saves into:
  archives/exit_v4_h0/dataset.npz
  archives/exit_v4_h0/summary.json
"""
from __future__ import annotations

import os

os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
import atexit
import json
import multiprocessing as mp
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import numpy as np
import torch

from src.blood_v3_kernel import V3PolicyEvaluator
from src.generalist_v3_env import GeneralistV3KidEnv
from src.generalist_v3_obs import GEN_V3_OBS_DIM
from src.mcts_v3_planner import NeuralTreeConfig, run_neural_tree_stage

_WORKER_ENV: GeneralistV3KidEnv | None = None
_WORKER_EVAL: V3PolicyEvaluator | None = None
_WORKER_CFG: dict[str, Any] = {}


def _cleanup_worker() -> None:
    global _WORKER_ENV
    if _WORKER_ENV is not None:
        try:
            _WORKER_ENV.close()
        except Exception:
            pass
        _WORKER_ENV = None


def _init_worker(sd: dict[str, torch.Tensor], cfg: dict[str, Any]) -> None:
    global _WORKER_ENV, _WORKER_EVAL, _WORKER_CFG
    os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    torch.set_num_threads(1)

    _WORKER_CFG = cfg
    _WORKER_EVAL = V3PolicyEvaluator(sd, backend=str(cfg["backend"]))
    _WORKER_ENV = GeneralistV3KidEnv(
        bench_dir=cfg["bench_dir"],
        split="train",  # ZERO LEAKAGE: strictly hardcoded to split="train"
        proc_pool_dir=cfg["synth_pool_dir"] if cfg["use_synth"] else None,
        proc_prob=0.0,
        frame_skip=4,
        max_steps=int(cfg["max_steps"]),
        stall_steps=int(cfg["max_steps"]) + 10,
        sticky_prob=0.0,
        random_helmet_prob=0.0,
        start_jitter_max=0,
        frontier_prob=0.0,
        include_flow_ch=True,
        seed=int(cfg["seed"]) + (os.getpid() % 997),
    )
    atexit.register(_cleanup_worker)


def _record_verified_episode(
    env: GeneralistV3KidEnv,
    is_proc: bool,
    stage_idx: int,
    proc_id: int,
    win_actions: list[int],
) -> tuple[bool, np.ndarray | None, np.ndarray | None, np.ndarray | None, np.ndarray | None, dict[str, Any]]:
    """Deterministically replay a winning action list from frame-1 spawn and record exact v3 trajectories."""
    saved_stall = env.stall_steps
    env.stall_steps = env.max_steps + 10
    try:
        if is_proc:
            obs, _ = env.reset(proc_id=proc_id, helmet_id=0, jitter_frames=0)
        else:
            obs, _ = env.reset(stage_idx=stage_idx, helmet_id=0, jitter_frames=0)

        obs_list: list[np.ndarray] = []
        act_list: list[int] = []
        prog_list: list[float] = []
        won = False
        died = False
        warp_trap = False
        total_rew = 0.0
        info: dict[str, Any] = {}

        for a in win_actions:
            obs_list.append(obs.astype(np.float32, copy=True))
            act_list.append(int(a))
            obs, rew, term, trunc, info = env.step(int(a))
            total_rew += float(rew)
            prog_list.append(float(np.clip(info.get("bfs_progress", 0.0), 0.0, 1.0)))

            if info.get("won"):
                st = env.prev_st
                if (
                    st is not None
                    and (st.is_level_clear or st.is_ending)
                    and st.hp > 0
                    and st.kid_alive
                    and st.lives >= env.start_lives
                    and not info.get("died")
                    and not info.get("warp_trap")
                ):
                    won = True
                    prog_list[-1] = 1.0
                break
            if info.get("died"):
                died = True
                break
            if info.get("warp_trap"):
                warp_trap = True
                break
            st_cur = env.prev_st
            if st_cur is not None and (
                st_cur.hp <= 0
                or st_cur.lives < env.start_lives
                or (st_cur.in_game and not st_cur.kid_alive)
            ):
                died = True
                break
            if term or trunc:
                break

        ok = bool(won and not died and not warp_trap and len(act_list) >= 2)
        if not ok:
            return False, None, None, None, None, {"replay_return": round(total_rew, 2)}

        obs_arr = np.stack(obs_list, axis=0).astype(np.float32)
        act_arr = np.asarray(act_list, dtype=np.int64)
        prog_arr = np.asarray(prog_list, dtype=np.float32)
        assert obs_arr.shape == (len(act_arr), GEN_V3_OBS_DIM)

        meta_stage_idx = int(env.stage_idx)
        meta_level_id = int(env.stage.level_id)
        meta_is_proc = 1 if is_proc else 0
        meta_proc_id = int(proc_id) if is_proc else -1
        meta_arr = np.array([meta_stage_idx, meta_level_id, 0, meta_is_proc, meta_proc_id], dtype=np.int32)
        return True, obs_arr, act_arr, prog_arr, meta_arr, {
            "replay_return": round(total_rew, 2),
            "replay_steps": len(act_arr),
            "enemies_killed": int(info.get("enemies_killed", 0)),
            "helmet_pickups": int(info.get("helmet_pickups", 0)),
        }
    finally:
        env.stall_steps = saved_stall


def _run_harvest_job(job: tuple[bool, int, int, float, int]) -> dict[str, Any]:
    """Solve one real train stage or synthetic WRAM course with bare Kid (h=0) and record verified trace."""
    assert _WORKER_ENV is not None and _WORKER_EVAL is not None
    is_proc, stage_idx, proc_id, time_budget_s, seed = job
    cfg = _WORKER_CFG

    tcfg = NeuralTreeConfig(
        time_budget_s=float(time_budget_s),
        max_steps=int(cfg["max_steps"]),
        batch_expand=int(cfg["batch_expand"]),
        c_puct=float(cfg["c_puct"]),
        temperature=float(cfg["temperature"]),
        max_nodes=int(cfg["max_nodes"]),
        bare_kid_bfs=True,
        seed=int(seed),
    )

    row = run_neural_tree_stage(
        _WORKER_ENV,
        _WORKER_EVAL,
        stage_idx=stage_idx,
        cfg=tcfg,
        helmet_id=0,
        proc_id=proc_id if is_proc else None,
        include_win_actions=True,
    )
    win_actions: list[int] = row.pop("win_actions", [])

    obs_arr: np.ndarray | None = None
    act_arr: np.ndarray | None = None
    prog_arr: np.ndarray | None = None
    meta_arr: np.ndarray | None = None
    recorded = False

    if row.get("won") and row.get("replay_verified") and win_actions:
        ok, obs_arr, act_arr, prog_arr, meta_arr, rec_info = _record_verified_episode(
            _WORKER_ENV,
            is_proc=is_proc,
            stage_idx=stage_idx,
            proc_id=proc_id,
            win_actions=win_actions,
        )
        if ok:
            recorded = True
            row["return"] = rec_info["replay_return"]
            row["steps"] = rec_info["replay_steps"]
            row["enemies_killed"] = rec_info["enemies_killed"]
            row["helmet_pickups"] = rec_info["helmet_pickups"]
        else:
            row["won"] = False
            row["replay_verified"] = False
            row["outcome"] = "REPLAY_FAIL"

    row["recorded"] = recorded
    row["helmet_id"] = 0
    row["obs_seq"] = obs_arr
    row["act_seq"] = act_arr
    row["prog_seq"] = prog_arr
    row["meta_arr"] = meta_arr
    return row


def select_diverse_synth_ids(synth_pool_dir: Path, synth_count: int, synth_offset: int = 0) -> list[int]:
    """Select diverse `proc_id` courses round-robin across all archetypes and train donor shells."""
    manifest_path = synth_pool_dir / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Synthetic WRAM pool manifest not found: {manifest_path}")
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("source_split") != "train":
        raise AssertionError(
            f"ZERO LEAKAGE VIOLATION: synth pool source_split={manifest.get('source_split')!r}, expected 'train'"
        )

    levels = manifest.get("levels", [])
    by_arch: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for item in levels:
        by_arch[str(item["archetype"])].append(item)

    # Order within each archetype to cover all donors round-robin while prioritizing crisp-length courses first
    ordered_by_arch: dict[str, list[int]] = {}
    for arch in sorted(by_arch.keys()):
        by_donor: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for item in by_arch[arch]:
            by_donor[str(item["donor_hex_id"])].append(item)
        for donor_items in by_donor.values():
            donor_items.sort(key=lambda x: (int(x["start_bfs"]) > 320, int(x["start_bfs"]), int(x["proc_id"])))
        donor_keys = sorted(by_donor.keys())
        ring: list[int] = []
        idx = 0
        while True:
            added = False
            for dk in donor_keys:
                bucket = by_donor[dk]
                if idx < len(bucket):
                    ring.append(int(bucket[idx]["proc_id"]))
                    added = True
            if not added:
                break
            idx += 1
        ordered_by_arch[arch] = ring

    arch_keys = sorted(ordered_by_arch.keys())
    all_ordered: list[int] = []
    seen: set[int] = set()
    cursor = 0
    target_total = synth_offset + synth_count
    while len(all_ordered) < target_total:
        added = False
        for ak in arch_keys:
            bucket = ordered_by_arch[ak]
            if cursor < len(bucket):
                pid = bucket[cursor]
                if pid not in seen:
                    seen.add(pid)
                    all_ordered.append(pid)
                    added = True
                    if len(all_ordered) >= target_total:
                        break
        if not added:
            break
        cursor += 1
    return all_ordered[synth_offset : synth_offset + synth_count]


def save_exit_dataset(
    out_dir: Path,
    episodes: list[tuple[dict[str, Any], np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    all_rows: list[dict[str, Any]],
    elapsed_s: float,
    args: argparse.Namespace,
    jobs_total: int,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    n_eps = len(episodes)

    arrays: dict[str, np.ndarray] = {}
    ep_stage_idx = np.zeros(n_eps, dtype=np.int32)
    ep_level_id = np.zeros(n_eps, dtype=np.int32)
    ep_helmet_id = np.zeros(n_eps, dtype=np.int32)
    ep_is_proc = np.zeros(n_eps, dtype=np.int8)
    ep_proc_id = np.full(n_eps, -1, dtype=np.int32)
    ep_lengths = np.zeros(n_eps, dtype=np.int32)

    real_solved_hex: set[str] = set()
    synth_solved_ids: set[int] = set()
    synth_by_arch: dict[str, int] = defaultdict(int)

    for i, (row, obs_arr, act_arr, prog_arr, meta_arr) in enumerate(episodes):
        arrays[f"obs_{i}"] = obs_arr
        arrays[f"act_{i}"] = act_arr
        arrays[f"bfs_prog_{i}"] = prog_arr
        arrays[f"meta_{i}"] = meta_arr

        ep_stage_idx[i] = int(meta_arr[0])
        ep_level_id[i] = int(meta_arr[1])
        ep_helmet_id[i] = int(meta_arr[2])
        ep_is_proc[i] = int(meta_arr[3])
        ep_proc_id[i] = int(meta_arr[4])
        ep_lengths[i] = int(len(act_arr))

        if int(meta_arr[3]) == 1:
            synth_solved_ids.add(int(meta_arr[4]))
            synth_by_arch[str(row.get("archetype", "unknown"))] += 1
        else:
            real_solved_hex.add(str(row["hex_id"]))

    arrays["num_episodes"] = np.array(n_eps, dtype=np.int32)
    arrays["ep_stage_idx"] = ep_stage_idx
    arrays["ep_level_id"] = ep_level_id
    arrays["ep_helmet_id"] = ep_helmet_id
    arrays["ep_is_proc"] = ep_is_proc
    arrays["ep_proc_id"] = ep_proc_id
    arrays["ep_lengths"] = ep_lengths

    dataset_path = out_dir / "dataset.npz"
    np.savez_compressed(dataset_path, **arrays)

    total_steps = int(ep_lengths.sum()) if n_eps > 0 else 0
    summary = {
        "ckpt": str(args.ckpt),
        "split": "train_only_zero_leakage",
        "zero_leakage_verified": True,
        "helmet_id": 0,
        "workers": int(args.workers),
        "real_budget_s": float(args.real_budget),
        "synth_count_requested": int(args.synth_count),
        "synth_budget_s": float(args.synth_budget),
        "elapsed_s": round(float(elapsed_s), 2),
        "jobs_total": int(jobs_total),
        "total_episodes": int(n_eps),
        "real_h0_solved": len(real_solved_hex),
        "real_h0_hex": sorted(real_solved_hex),
        "synth_h0_solved": len(synth_solved_ids),
        "synth_by_archetype": dict(sorted(synth_by_arch.items())),
        "total_steps": total_steps,
        "dataset_path": str(dataset_path),
        "rows": all_rows,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Bare-Kid (h=0) Expert Iteration Teacher Harvest via MCTS v4 Neural-Tree (ZERO LEAKAGE)"
    )
    ap.add_argument("--ckpt", default="checkpoints/gen_v3_ppo_r2/best.pt")
    ap.add_argument("--bench-dir", default="archives/generalist_bench")
    ap.add_argument("--synth-pool-dir", default="archives/synth_wram_pool")
    ap.add_argument("--out-dir", default="archives/exit_v4_h0")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--real-budget", type=float, default=50.0)
    ap.add_argument("--synth-count", type=int, default=120)
    ap.add_argument("--synth-offset", type=int, default=0)
    ap.add_argument("--synth-budget", type=float, default=18.0)
    ap.add_argument("--max-steps", type=int, default=1200)
    ap.add_argument("--batch-expand", type=int, default=4)
    ap.add_argument("--max-nodes", type=int, default=2500)
    ap.add_argument("--c-puct", type=float, default=1.5)
    ap.add_argument("--temperature", type=float, default=0.9)
    ap.add_argument("--backend", default="auto", choices=["auto", "blood", "torch"])
    ap.add_argument("--skip-real", action="store_true")
    ap.add_argument("--skip-synth", action="store_true")
    ap.add_argument("--merge-into", default="", help="Optional existing out-dir to merge new verified wins into")
    ap.add_argument("--only-unsolved", action="store_true", help="Skip real/synth stages already solved in --merge-into")
    ap.add_argument("--seed", type=int, default=42)
    return ap


def _load_existing_episodes(
    merge_dir: Path,
) -> tuple[
    list[tuple[dict[str, Any], np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    list[dict[str, Any]],
    set[str],
    set[int],
]:
    episodes: list[tuple[dict[str, Any], np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    rows: list[dict[str, Any]] = []
    solved_real_hex: set[str] = set()
    solved_synth_ids: set[int] = set()
    npz_path = merge_dir / "dataset.npz"
    sum_path = merge_dir / "summary.json"
    if not (npz_path.exists() and sum_path.exists()):
        return episodes, rows, solved_real_hex, solved_synth_ids

    old_sum = json.loads(sum_path.read_text())
    old_rows = list(old_sum.get("rows", []))
    rows.extend(old_rows)
    row_by_key: dict[tuple[int, int, int], dict[str, Any]] = {}
    for r in old_rows:
        if r.get("recorded"):
            is_p = 1 if r.get("is_proc") else 0
            key = (is_p, int(r.get("proc_id", -1)) if is_p else int(r.get("stage_idx", -1)), int(r.get("level_id", -1)))
            row_by_key[key] = r

    with np.load(npz_path) as zf:
        n_old = int(zf["num_episodes"])
        for i in range(n_old):
            obs_arr = zf[f"obs_{i}"].astype(np.float32)
            act_arr = zf[f"act_{i}"].astype(np.int64)
            prog_arr = zf[f"bfs_prog_{i}"].astype(np.float32)
            meta_arr = zf[f"meta_{i}"].astype(np.int32)
            s_idx, lid, _, is_p, pid = [int(x) for x in meta_arr]
            key = (is_p, pid if is_p else s_idx, lid)
            rmeta = row_by_key.get(
                key,
                {
                    "stage_idx": s_idx,
                    "level_id": lid,
                    "helmet_id": 0,
                    "is_proc": bool(is_p),
                    "proc_id": pid,
                    "hex_id": f"proc_{pid:04d}" if is_p else f"0x{lid:02X}",
                    "archetype": "synth" if is_p else "real",
                    "recorded": True,
                },
            )
            episodes.append((rmeta, obs_arr, act_arr, prog_arr, meta_arr))
            if is_p:
                solved_synth_ids.add(pid)
            else:
                solved_real_hex.add(str(rmeta["hex_id"]))
    return episodes, rows, solved_real_hex, solved_synth_ids


def main() -> None:
    args = build_arg_parser().parse_args()
    bench_dir = Path(args.bench_dir)
    synth_pool_dir = Path(args.synth_pool_dir)
    out_dir = Path(args.out_dir)

    # STRICT ZERO LEAKAGE: read ONLY manifest["train"], verify no unseen paths exist in train entries
    manifest = json.loads((bench_dir / "manifest.json").read_text())
    train_entries = manifest["train"]
    for item in train_entries:
        sf = str(item.get("state_file", ""))
        if "unseen" in sf.lower():
            raise AssertionError(f"ZERO LEAKAGE VIOLATION in train manifest: {sf}")

    episodes: list[tuple[dict[str, Any], np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    all_rows: list[dict[str, Any]] = []
    existing_real_hex: set[str] = set()
    existing_synth_ids: set[int] = set()
    if args.merge_into:
        episodes, all_rows, existing_real_hex, existing_synth_ids = _load_existing_episodes(Path(args.merge_into))
        print(
            f"Loaded {len(episodes)} existing verified episodes from {args.merge_into} "
            f"(real={len(existing_real_hex)}, synth={len(existing_synth_ids)})",
            flush=True,
        )

    jobs: list[tuple[bool, int, int, float, int]] = []
    if not args.skip_real:
        for idx, item in enumerate(train_entries):
            if item.get("tier") == "gated":
                continue
            if args.only_unsolved and str(item.get("hex_id")) in existing_real_hex:
                continue
            jobs.append((False, idx, -1, float(args.real_budget), int(args.seed)))

    use_synth = (not args.skip_synth) and (int(args.synth_count) > 0)
    if use_synth:
        synth_ids = select_diverse_synth_ids(synth_pool_dir, int(args.synth_count), synth_offset=int(args.synth_offset))
        for pid in synth_ids:
            if args.only_unsolved and pid in existing_synth_ids:
                continue
            jobs.append((True, 0, pid, float(args.synth_budget), int(args.seed) + 1000))

    if not jobs:
        print("No jobs remaining to run.", flush=True)
        return

    n_real_jobs = sum(1 for j in jobs if not j[0])
    n_synth_jobs = sum(1 for j in jobs if j[0])
    print(
        f"Launching Bare-Kid (h=0) MCTS v4 ExIt Harvest on {len(jobs)} jobs "
        f"({n_real_jobs} real direct train @ {args.real_budget:.0f}s + "
        f"{n_synth_jobs} synth WRAM courses @ {args.synth_budget:.0f}s, {args.workers} workers)...",
        flush=True,
    )

    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    sd = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    cpu_sd = {k: v.detach().cpu() for k, v in sd.items()}

    worker_cfg: dict[str, Any] = {
        "bench_dir": str(bench_dir),
        "synth_pool_dir": str(synth_pool_dir),
        "use_synth": use_synth,
        "max_steps": int(args.max_steps),
        "batch_expand": int(args.batch_expand),
        "max_nodes": int(args.max_nodes),
        "c_puct": float(args.c_puct),
        "temperature": float(args.temperature),
        "backend": str(args.backend),
        "seed": int(args.seed),
    }

    t0 = time.perf_counter()
    real_done = 0
    real_wins = 0
    synth_done = 0
    synth_wins = 0

    n_workers = max(1, min(int(args.workers), len(jobs)))
    ctx = mp.get_context("spawn")
    with ctx.Pool(
        processes=n_workers,
        initializer=_init_worker,
        initargs=(cpu_sd, worker_cfg),
    ) as pool:
        for row in pool.imap_unordered(_run_harvest_job, jobs):
            obs_arr = row.pop("obs_seq")
            act_arr = row.pop("act_seq")
            prog_arr = row.pop("prog_seq")
            meta_arr = row.pop("meta_arr")
            all_rows.append(row)

            if row["is_proc"]:
                synth_done += 1
            else:
                real_done += 1

            if row["recorded"] and obs_arr is not None and act_arr is not None and prog_arr is not None and meta_arr is not None:
                episodes.append((row, obs_arr, act_arr, prog_arr, meta_arr))
                if row["is_proc"]:
                    synth_wins += 1
                else:
                    real_wins += 1

            tag = "SYNTH" if row["is_proc"] else "REAL "
            mark = "WIN " if row["recorded"] else f"{row['bfs_progress']*100:4.0f}%"
            print(
                f"  [{tag}] {row['hex_id']:9s} {row['stage_name'][:32]:32s} -> {mark:5s} "
                f"steps={row['steps']:4d} nodes={row['nodes_created']:4d} ({row['wall_s']:5.1f}s) "
                f"[real={real_wins}/{real_done} synth={synth_wins}/{synth_done}]",
                flush=True,
            )

    elapsed_s = time.perf_counter() - t0
    # Deterministic row ordering in summary.json
    all_rows.sort(key=lambda r: (1 if r["is_proc"] else 0, int(r["proc_id"]) if r["is_proc"] else int(r["stage_idx"])))
    summary = save_exit_dataset(out_dir, episodes, all_rows, elapsed_s, args, len(jobs))
    print(
        f"\nHARVEST COMPLETE in {summary['elapsed_s']:.1f}s:\n"
        f"  Real h=0 solved:  {summary['real_h0_solved']}/{n_real_jobs} {summary['real_h0_hex']}\n"
        f"  Synth h=0 solved: {summary['synth_h0_solved']}/{n_synth_jobs}\n"
        f"  Total episodes:   {summary['total_episodes']} verified ({summary['total_steps']:,} steps)\n"
        f"  Dataset saved:    {summary['dataset_path']}",
        flush=True,
    )
    print("  Synth by archetype:", json.dumps(summary["synth_by_archetype"]), flush=True)


if __name__ == "__main__":
    main()

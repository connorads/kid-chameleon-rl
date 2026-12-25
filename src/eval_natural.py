"""Parallel evaluator for the natural multi-stage, multi-helmet Kid Chameleon policy.

Evaluates on:
1. All 16 Training Stages (authentic start + random/assigned helmet)
2. All 6 Strictly Held-Out Unseen Stages (authentic start, assigned helmets, and 5% sticky noise)
3. All 10 Helmets (0..9) behavioural breakdown (win rate, BFS progress, special C usage, wall-climb steps, score)
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from scripts.build_multistage_pool import HELMET_NAMES
from src.natural_env import NaturalKidEnv
from src.natural_obs import NATURAL_OBS_DIM, NUM_NATURAL_ACTIONS
from src.struct_model import StructKidPolicy

_EVAL_STATE_DICT: dict[str, torch.Tensor] | None = None
_EVAL_POOL_DIR: str = "archives/multistage_pool"


def _init_eval_worker(state_dict: dict[str, torch.Tensor], pool_dir: str) -> None:
    global _EVAL_STATE_DICT, _EVAL_POOL_DIR
    torch.set_num_threads(1)
    _EVAL_STATE_DICT = state_dict
    _EVAL_POOL_DIR = pool_dir


def _run_eval_job(job: tuple[str, int, int, float, int, int, bool]) -> dict[str, Any]:
    split, stage_idx, helmet_id, sticky_p, jitter_frames, max_steps, deterministic = job
    assert _EVAL_STATE_DICT is not None
    policy = StructKidPolicy(obs_dim=NATURAL_OBS_DIM, num_actions=NUM_NATURAL_ACTIONS)
    policy.load_state_dict(_EVAL_STATE_DICT)
    policy.eval()

    env = NaturalKidEnv(
        pool_dir=_EVAL_POOL_DIR,
        split=split,
        max_steps=max_steps,
        stall_steps=300,
        sticky_prob=sticky_p,
        random_helmet_prob=0.0,
        start_jitter_max=0,
        frontier_prob=0.0,
        seed=1000 + stage_idx * 31 + helmet_id * 7 + int(sticky_p * 100),
    )
    obs, info = env.reset(stage_idx=stage_idx, helmet_id=helmet_id, jitter_frames=jitter_frames)
    hx = policy.initial_state(1, torch.device("cpu"))
    rng = np.random.default_rng(777 + stage_idx * 17 + helmet_id)

    total_rew = 0.0
    action_counts = np.zeros(NUM_NATURAL_ACTIONS, dtype=np.int32)
    with torch.no_grad():
        while True:
            x = torch.from_numpy(obs).view(1, 1, -1)
            logits, _, hx = policy(x, hx)
            if deterministic:
                act = int(logits[0, 0].argmax().item())
            else:
                probs = torch.softmax(logits[0, 0], dim=-1).numpy()
                act = int(rng.choice(NUM_NATURAL_ACTIONS, p=probs))
            action_counts[act] += 1
            obs, rew, term, trunc, step_info = env.step(act)
            total_rew += rew
            if term or trunc:
                break

    env.close()
    steps = max(int(step_info["steps"]), 1)
    return {
        "split": split,
        "stage_idx": stage_idx,
        "level_id": step_info["level_id"],
        "stage_name": step_info["stage_name"],
        "start_helmet": helmet_id,
        "end_helmet": step_info["end_helmet"],
        "sticky_p": sticky_p,
        "won": bool(step_info["won"]),
        "died": bool(step_info["died"]),
        "bfs_progress": float(step_info["bfs_progress"]),
        "steps": steps,
        "return": float(total_rew),
        "helmet_pickups": int(step_info["helmet_pickups"]),
        "teleports": int(step_info["teleports"]),
        "enemies_killed": int(step_info["enemies_killed"]),
        "blocks_broken": int(step_info["blocks_broken"]),
        "special_frac": float(step_info["special_uses"]) / float(steps),
        "climb_steps": int(step_info["climb_steps"]),
        "action_entropy": float(
            -np.sum((action_counts / steps) * np.log(np.clip(action_counts / steps, 1e-9, 1.0)))
        ),
    }


def evaluate_policy_state_dict(
    state_dict: dict[str, torch.Tensor],
    pool_dir: str = "archives/multistage_pool",
    workers: int = 8,
    max_steps: int = 900,
    full_helmet_sweep: bool = False,
) -> dict[str, Any]:
    """Run parallel evaluation across train + unseen splits (+ optional 10-helmet sweep)."""
    manifest = json.loads((Path(pool_dir) / "manifest.json").read_text())
    n_train = len(manifest["train"])
    n_unseen = len(manifest["unseen"])

    jobs: list[tuple[str, int, int, float, int, int, bool]] = []
    # Train split: authentic start (Kid=0) + rotating helmet (1..9)
    for i in range(n_train):
        jobs.append(("train", i, 0, 0.0, 0, max_steps, True))
        jobs.append(("train", i, (i % 9) + 1, 0.0, 2, max_steps, True))
    # Unseen split: authentic start (Kid=0), rotating helmet (1..9), and 5% sticky noise
    for i in range(n_unseen):
        jobs.append(("unseen", i, 0, 0.0, 0, max_steps, True))
        jobs.append(("unseen", i, (i % 9) + 1, 0.0, 2, max_steps, True))
        jobs.append(("unseen", i, 0, 0.05, 4, max_steps, True))

    if full_helmet_sweep:
        # Test EVERY helmet (0..9) on 3 diverse unseen stages (cave, island, ice)
        for h in range(10):
            for u_idx in (0, 3, 5):
                if u_idx < n_unseen:
                    jobs.append(("helmet_sweep", u_idx, h, 0.0, 0, max_steps, True))

    # Map helmet_sweep back to unseen split in worker
    worker_jobs = [
        ("unseen" if j[0] == "helmet_sweep" else j[0], j[1], j[2], j[3], j[4], j[5], j[6])
        for j in jobs
    ]

    cpu_sd = {k: v.detach().cpu() for k, v in state_dict.items()}
    t0 = time.perf_counter()
    ctx = mp.get_context("spawn")
    with ctx.Pool(processes=workers, initializer=_init_eval_worker, initargs=(cpu_sd, pool_dir)) as pool:
        raw_results = pool.map(_run_eval_job, worker_jobs)
    elapsed = time.perf_counter() - t0

    for j, r in zip(jobs, raw_results):
        r["tag"] = j[0]

    train_clean = [r for r in raw_results if r["tag"] == "train" and r["start_helmet"] == 0]
    train_hlm = [r for r in raw_results if r["tag"] == "train" and r["start_helmet"] > 0]
    unseen_clean = [r for r in raw_results if r["tag"] == "unseen" and r["start_helmet"] == 0 and r["sticky_p"] == 0.0]
    unseen_hlm = [r for r in raw_results if r["tag"] == "unseen" and r["start_helmet"] > 0]
    unseen_sticky = [r for r in raw_results if r["tag"] == "unseen" and r["sticky_p"] > 0.0]

    def _agg(rows: list[dict[str, Any]]) -> dict[str, float]:
        if not rows:
            return {"win": 0.0, "bfs": 0.0, "kills": 0.0, "blocks": 0.0, "pickups": 0.0, "special": 0.0, "climb": 0.0}
        return {
            "win": float(np.mean([r["won"] for r in rows])),
            "bfs": float(np.mean([r["bfs_progress"] for r in rows])),
            "kills": float(np.mean([r["enemies_killed"] for r in rows])),
            "blocks": float(np.mean([r["blocks_broken"] for r in rows])),
            "pickups": float(np.mean([r["helmet_pickups"] for r in rows])),
            "special": float(np.mean([r["special_frac"] for r in rows])),
            "climb": float(np.mean([r["climb_steps"] for r in rows])),
            "teleports": float(np.mean([r["teleports"] for r in rows])),
            "entropy": float(np.mean([r["action_entropy"] for r in rows])),
        }

    tr_all = train_clean + train_hlm
    un_all = unseen_clean + unseen_hlm + unseen_sticky
    tr_s = _agg(tr_all)
    un_s = _agg(un_all)
    un_c = _agg(unseen_clean)
    un_h = _agg(unseen_hlm)
    un_st = _agg(unseen_sticky)

    composite = (
        un_s["win"] * 100.0
        + un_s["bfs"] * 50.0
        + tr_s["win"] * 50.0
        + tr_s["bfs"] * 25.0
    )

    helmet_summary: dict[str, dict[str, float]] = {}
    if full_helmet_sweep:
        sweep_rows = [r for r in raw_results if r["tag"] == "helmet_sweep"]
        for h in range(10):
            h_rows = [r for r in sweep_rows if r["start_helmet"] == h]
            helmet_summary[f"{h}:{HELMET_NAMES[h]}"] = _agg(h_rows)

    return {
        "elapsed_s": elapsed,
        "composite": float(composite),
        "train_clean": _agg(train_clean),
        "train_helmet": _agg(train_hlm),
        "train_all": tr_s,
        "unseen_clean": un_c,
        "unseen_helmet": un_h,
        "unseen_sticky5": un_st,
        "unseen_all": un_s,
        "helmet_sweep": helmet_summary,
        "episodes": raw_results,
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--pool-dir", default="archives/multistage_pool")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--max-steps", type=int, default=1000)
    p.add_argument("--full-helmet-sweep", action="store_true")
    p.add_argument("--out-json", default="")
    args = p.parse_args()

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    sd = ckpt["model"] if "model" in ckpt else ckpt
    res = evaluate_policy_state_dict(
        sd,
        pool_dir=args.pool_dir,
        workers=args.workers,
        max_steps=args.max_steps,
        full_helmet_sweep=args.full_helmet_sweep,
    )
    print(
        f"Eval ({res['elapsed_s']:.1f}s) composite={res['composite']:.2f}\n"
        f"  TRAIN  all   : win={res['train_all']['win']*100:5.1f}%  bfs={res['train_all']['bfs']*100:5.1f}%  "
        f"kills={res['train_all']['kills']:.2f}  blks={res['train_all']['blocks']:.2f}  pickups={res['train_all']['pickups']:.2f}  "
        f"spec={res['train_all']['special']*100:4.1f}%  climb={res['train_all']['climb']:.1f}\n"
        f"  UNSEEN clean : win={res['unseen_clean']['win']*100:5.1f}%  bfs={res['unseen_clean']['bfs']*100:5.1f}%  "
        f"kills={res['unseen_clean']['kills']:.2f}  blks={res['unseen_clean']['blocks']:.2f}  pickups={res['unseen_clean']['pickups']:.2f}\n"
        f"  UNSEEN helmet: win={res['unseen_helmet']['win']*100:5.1f}%  bfs={res['unseen_helmet']['bfs']*100:5.1f}%  "
        f"kills={res['unseen_helmet']['kills']:.2f}  spec={res['unseen_helmet']['special']*100:4.1f}%  climb={res['unseen_helmet']['climb']:.1f}\n"
        f"  UNSEEN stick5: win={res['unseen_sticky5']['win']*100:5.1f}%  bfs={res['unseen_sticky5']['bfs']*100:5.1f}%"
    )
    print("\nPer-stage breakdown (UNSEEN clean + helmet + sticky5):")
    for r in res["episodes"]:
        if r["tag"] == "unseen":
            tag = f"hlm={r['start_helmet']}" + (f" s={int(r['sticky_p']*100)}%" if r["sticky_p"] > 0 else "")
            status = "WIN " if r["won"] else ("DIED" if r["died"] else "TIME")
            print(
                f"  0x{r['level_id']:02X} {r['stage_name']:24s} [{tag:9s}] {status} "
                f"bfs={r['bfs_progress']*100:5.1f}% steps={r['steps']:4d} kills={r['enemies_killed']:2d} blks={r['blocks_broken']:2d} "
                f"pick={r['helmet_pickups']} tp={r['teleports']} spec={r['special_frac']*100:4.1f}% climb={r['climb_steps']:3d}"
            )
    if res["helmet_sweep"]:
        print("\nAll-10-Helmet Sweep on 3 Unseen Stages:")
        for k, v in res["helmet_sweep"].items():
            print(
                f"  {k:16s} win={v['win']*100:5.1f}% bfs={v['bfs']*100:5.1f}% "
                f"kills={v['kills']:.2f} blks={v['blocks']:.2f} spec={v['special']*100:4.1f}% climb={v['climb']:4.1f}"
            )
    if args.out_json:
        Path(args.out_json).write_text(json.dumps(res, indent=2) + "\n")


if __name__ == "__main__":
    main()

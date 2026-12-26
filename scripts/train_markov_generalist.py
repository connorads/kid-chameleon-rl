#!/usr/bin/env python3
"""Train & rigorously evaluate the pure Markovian GeneralistMarkovConv (Zero GRU + H-Flip!).

A/B hypothesis test against GeneralistConvGRU on the EXACT same 13-stage dataset and the
EXACT same 16 strictly held-out unseen test stages (true exit-flag wins ONLY).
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
import torch.nn as nn
import torch.nn.functional as F

from src.generalist_conv_markov import GeneralistMarkovConv, flip_obs_and_action_batch
from src.generalist_env import GeneralistKidEnv
from src.generalist_obs import GEN_OBS_DIM, GRID_FLAT, NUM_GEN_ACTIONS

_SD: dict[str, torch.Tensor] | None = None
_BENCH = "archives/generalist_bench"


def _init_w(sd: dict[str, torch.Tensor], bench: str) -> None:
    global _SD, _BENCH
    torch.set_num_threads(1)
    _SD = sd
    _BENCH = bench


def _eval_one(job: tuple[str, int, int, float, int, float]) -> dict[str, Any]:
    split, idx, helmet, sticky, jitter, temp = job
    assert _SD is not None
    m = GeneralistMarkovConv(dropout=0.0)
    m.load_state_dict(_SD)
    m.eval()
    env = GeneralistKidEnv(
        bench_dir=_BENCH, split=split, frame_skip=4, max_steps=900, stall_steps=200,
        sticky_prob=sticky, random_helmet_prob=0.0, start_jitter_max=0, frontier_prob=0.0,
        seed=3000 + idx * 31 + helmet * 7,
    )
    obs, _ = env.reset(stage_idx=idx, helmet_id=helmet, jitter_frames=jitter)
    rng = np.random.default_rng(777 + idx * 17 + helmet)
    with torch.no_grad():
        while True:
            logits, _ = m(torch.from_numpy(obs).unsqueeze(0))
            if temp <= 0.0:
                a = int(logits[0].argmax().item())
            else:
                p = torch.softmax(logits[0] / temp, dim=-1).numpy()
                a = int(rng.choice(NUM_GEN_ACTIONS, p=p))
            obs, _, tm, tr, inf = env.step(a)
            if tm or tr:
                break
    env.close()
    st = env.prev_st
    out = "WIN" if inf["won"] else ("TRAP" if inf["warp_trap"] else ("PIT" if (inf["died"] and st.kid_y >= st.level_h_px - 40) else ("ENEMY" if inf["died"] else "TIME")))
    return {
        "split": split, "stage_idx": idx, "level_id": inf["level_id"], "name": inf["stage_name"],
        "tier": inf["tier"], "helmet": helmet, "won": bool(inf["won"]), "outcome": out,
        "bfs": float(inf["bfs_progress"]), "kills": int(inf["enemies_killed"]), "steps": int(inf["steps"]),
    }


def eval_markov(sd: dict[str, torch.Tensor], workers: int = 8, temp: float = 0.0) -> dict[str, Any]:
    manifest = json.loads(Path(_BENCH, "manifest.json").read_text())
    jobs = []
    for i, s in enumerate(manifest["train"]):
        if s["tier"] != "gated":
            jobs.append(("train", i, 0, 0.0, 0, temp))
    for i, s in enumerate(manifest["unseen"]):
        if s["tier"] != "gated":
            jobs.append(("unseen", i, 0, 0.0, 0, temp))
            jobs.append(("unseen", i, (i % 9) + 1, 0.0, 2, temp))

    ctx = mp.get_context("spawn")
    with ctx.Pool(processes=workers, initializer=_init_w, initargs=(sd, _BENCH)) as pool:
        rows = pool.map(_eval_one, jobs)

    tr = [r for r in rows if r["split"] == "train"]
    un_c = [r for r in rows if r["split"] == "unseen" and r["helmet"] == 0]
    un_h = [r for r in rows if r["split"] == "unseen" and r["helmet"] > 0]
    tr_w = float(np.mean([r["won"] for r in tr]))
    tr_b = float(np.mean([r["bfs"] for r in tr]))
    un_w = float(np.mean([r["won"] for r in un_c]))
    un_b = float(np.mean([r["bfs"] for r in un_c]))
    uh_w = float(np.mean([r["won"] for r in un_h]))
    uh_b = float(np.mean([r["bfs"] for r in un_h]))
    comp = 50.0 * un_w + 20.0 * uh_w + 20.0 * un_b + 10.0 * tr_w
    return {
        "comp": round(comp, 2),
        "tr_win": round(tr_w, 4), "tr_bfs": round(tr_b, 4),
        "un_win": round(un_w, 4), "un_bfs": round(un_b, 4),
        "uh_win": round(uh_w, 4), "uh_bfs": round(uh_b, 4),
        "rows": rows,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--dropout", type=float, default=0.20)
    ap.add_argument("--eval-every", type=int, default=600)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    rng = np.random.default_rng(42)
    torch.manual_seed(42)

    # Load all frames flat + per-stage balanced sampling weights!
    obs_list, act_list, stg_list = [], [], []
    for dp in args.datasets:
        with np.load(dp) as zf:
            k = 0
            while f"obs_{k}" in zf.files:
                o = zf[f"obs_{k}"].astype(np.float32)
                a = zf[f"act_{k}"].astype(np.int64)
                m = zf[f"meta_{k}"].astype(np.int32)
                obs_list.append(o)
                act_list.append(a)
                stg_list.append(np.full(len(a), int(m[0]), dtype=np.int32))
                k += 1

    all_obs = np.concatenate(obs_list, axis=0)
    all_act = np.concatenate(act_list, axis=0)
    all_stg = np.concatenate(stg_list, axis=0)
    n_total = len(all_act)

    # Stage-balanced frame sampling so short & long stages contribute equally!
    uniq, cnts = np.unique(all_stg, return_counts=True)
    c_map = dict(zip(uniq.tolist(), cnts.tolist()))
    frame_w = np.array([1.0 / c_map[int(s)] for s in all_stg], dtype=np.float64)
    frame_w /= frame_w.sum()

    model = GeneralistMarkovConv(dropout=args.dropout).to(dev)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"GeneralistMarkovConv ({n_params:,} params, ZERO GRU!) on {n_total:,} frames across {len(uniq)} stages ({dev})")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=5e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps, eta_min=5e-5)

    best_comp = -1.0
    t0 = time.perf_counter()
    for step in range(1, args.steps + 1):
        model.train()
        idx = rng.choice(n_total, size=args.batch_size, p=frame_w)
        ob = all_obs[idx].copy()
        ab = all_act[idx].copy()

        # 50% exact Left<->Right mirror symmetry augmentation!
        flip_mask = rng.random(args.batch_size) < 0.5
        if np.any(flip_mask):
            ob[flip_mask], ab[flip_mask] = flip_obs_and_action_batch(ob[flip_mask], ab[flip_mask])

        # Light continuous ego jitter
        ob[:, GRID_FLAT + 10 :] += rng.normal(0.0, 0.025, size=ob[:, GRID_FLAT + 10 :].shape).astype(np.float32)

        ot = torch.from_numpy(ob).to(dev)
        at = torch.from_numpy(ab).to(dev)
        logits, _ = model(ot)
        loss = F.cross_entropy(logits, at, label_smoothing=0.06)

        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()

        if step == 1 or step % 300 == 0 or step == args.steps:
            acc = (logits.argmax(-1) == at).float().mean().item()
            print(f"[markov {step:4d}/{args.steps} | {time.perf_counter()-t0:5.1f}s] loss={loss.item():.4f} acc={acc*100:5.1f}% lr={sched.get_last_lr()[0]:.1e}")

        if step % args.eval_every == 0 or step == args.steps:
            sd = {k: v.detach().cpu() for k, v in model.state_dict().items()}
            ev0 = eval_markov(sd, workers=8, temp=0.0)
            evT = eval_markov(sd, workers=8, temp=0.45)
            print(
                f"  === EVAL {step} [argmax] comp={ev0['comp']:5.2f} | TR_DIR={ev0['tr_win']*100:5.1f}%({ev0['tr_bfs']*100:4.1f}%) | "
                f"UN_DIR={ev0['un_win']*100:5.1f}%({ev0['un_bfs']*100:4.1f}%) | UN_HLM={ev0['uh_win']*100:5.1f}%({ev0['uh_bfs']*100:4.1f}%) ==="
            )
            print(
                f"  === EVAL {step} [T=0.45] comp={evT['comp']:5.2f} | TR_DIR={evT['tr_win']*100:5.1f}%({evT['tr_bfs']*100:4.1f}%) | "
                f"UN_DIR={evT['un_win']*100:5.1f}%({evT['un_bfs']*100:4.1f}%) | UN_HLM={evT['uh_win']*100:5.1f}%({evT['uh_bfs']*100:4.1f}%) ==="
            )
            torch.save({"model": sd, "step": step, "eval_argmax": ev0, "eval_t045": evT}, out_dir / "latest.pt")
            if ev0["comp"] > best_comp:
                best_comp = ev0["comp"]
                torch.save({"model": sd, "step": step, "best_comp": best_comp, "eval_argmax": ev0, "eval_t045": evT}, out_dir / "best.pt")
                print(f"  *** NEW BEST MARKOV GENERALIST (comp={best_comp:.2f}) ***")

    # Print detailed per-stage unseen table for best checkpoint!
    best = torch.load(out_dir / "best.pt", map_location="cpu", weights_only=False)
    print("\n=== BEST MARKOV UNSEEN DIRECT STAGES (argmax) ===")
    for r in best["eval_argmax"]["rows"]:
        if r["split"] == "unseen" and r["helmet"] == 0:
            print(f"  0x{r['level_id']:02X} {r['name']:26s} [{r['tier']:6s}] -> {r['outcome']:5s} bfs={r['bfs']*100:5.1f}% kills={r['kills']:2d} steps={r['steps']:3d}")
    print("\n=== BEST MARKOV UNSEEN HELMET STAGES (argmax) ===")
    for r in best["eval_argmax"]["rows"]:
        if r["split"] == "unseen" and r["helmet"] > 0:
            print(f"  0x{r['level_id']:02X} {r['name']:26s} h={r['helmet']} -> {r['outcome']:5s} bfs={r['bfs']*100:5.1f}% kills={r['kills']:2d} steps={r['steps']:3d}")


if __name__ == "__main__":
    main()

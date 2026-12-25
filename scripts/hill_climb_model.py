"""Multi-Seed Diverse Native DAgger Model Hill-Climber for KidChameleon-RL-0.9M.

Directly attacks the narrow-corridor bottleneck of v1:
1. Solves diverse independent native (fs=2, 12-action) seeds across:
   - BLW1 (2 seeds)
   - BLW2 canonical -> 1px Plethora warp (2 seeds)
   - BLW2 unseen stock built-in savestate -> 1px Plethora warp (1 seed!)
   - Plethora Heady Metal -> EndSequence (2 seeds)
2. Runs bounded hill-climbing DAgger rounds targeting startup-jitter, sticky-1%, sticky-2%,
   and unseen stock BLW2 failures with generous recovery budgets (135s on BLW2/Plethora).
3. Enforces a strict robustness ratchet: only replaces best.pt when composite closed-loop
   robustness strictly improves while preserving 100% clean full-game completion.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import time
import zlib
from pathlib import Path

import numpy as np
import stable_retro as retro
import torch

from src.actions import ACTION_TABLE
from src.kc_ram import LEVEL_BLW1, LEVEL_BLW2, LEVEL_PLETHORA, read_state
from src.native_dagger import (
    _next_target_for_level,
    rollout_student,
    train_dagger_actor,
)
from src.native_mdp import (
    NATIVE_FRAME_SKIP,
    _init_native_worker,
    extract_native_episode,
    solve_native_segment,
)
from src.struct_model import StructKidPolicy
from src.struct_obs import NUM_PPO_ACTIONS, STRUCT_OBS_DIM


def capture_stock_blw2() -> bytes:
    env = retro.make("KidChameleon-Genesis-v0", state="BlueLakeWoods2", render_mode=None)
    env.reset()
    st = read_state(env.get_ram())
    while not (st.in_game and st.kid_alive):
        env.step(ACTION_TABLE[0])
        st = read_state(env.get_ram())
    sz = zlib.compress(env.em.get_state(), level=1)
    env.close()
    return sz


def build_diverse_seeds(base_dir: Path, out_dir: Path, pool: mp.pool.Pool) -> dict:
    """Reuse cached seed 0 from native_dagger_v3 and solve additional diverse seeds + stock BLW2."""
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_p = out_dir / "diverse_seeds.json"
    if cache_p.exists():
        print(f"[hc-seeds] Loading cached diverse seeds from {cache_p}", flush=True)
        return json.loads(cache_p.read_text())

    # Copy base states
    for fname in ("blw1_start.state.z", "blw2_start.state.z", "plethora_start.state.z"):
        (out_dir / fname).write_bytes((base_dir / fname).read_bytes())

    blw1_z = (out_dir / "blw1_start.state.z").read_bytes()
    blw2_z = (out_dir / "blw2_start.state.z").read_bytes()
    pleth_z = (out_dir / "plethora_start.state.z").read_bytes()
    stock_blw2_z = capture_stock_blw2()
    (out_dir / "stock_blw2.state.z").write_bytes(stock_blw2_z)

    base_seeds = json.loads((base_dir / "native_seeds.json").read_text())
    data: dict[str, list[list[int]]] = {
        "blw1": list(base_seeds["blw1"]),
        "blw2": list(base_seeds["blw2"]),
        "stock_blw2": [],
        "plethora": list(base_seeds["plethora"]),
    }

    # Add 2nd diverse BLW1 seed (fast ~15s)
    print("=== Diverse Seed: BLW1 #2 ===", flush=True)
    ok, acts, _, meta = solve_native_segment(
        blw1_z, target_level=LEVEL_BLW2, stop_on_ending=False,
        max_seconds=45.0, frame_skip=NATIVE_FRAME_SKIP, seed_offset=7701, pool=pool,
    )
    if ok:
        data["blw1"].append(acts)
        print(f"  + BLW1 #2 solved ({len(acts)} steps)", flush=True)

    # Add 2nd diverse BLW2 canonical seed
    print("=== Diverse Seed: BLW2 Warp #2 ===", flush=True)
    ok, acts, _, meta = solve_native_segment(
        blw2_z, target_level=LEVEL_PLETHORA, stop_on_ending=False,
        max_seconds=180.0, frame_skip=NATIVE_FRAME_SKIP, burst_steps=100, seed_offset=7702, pool=pool,
    )
    if ok:
        data["blw2"].append(acts)
        print(f"  + BLW2 #2 solved ({len(acts)} steps)", flush=True)

    # Add Unseen Stock BlueLakeWoods2 seed!
    print("=== Diverse Seed: Unseen Stock BlueLakeWoods2 -> Plethora Warp ===", flush=True)
    ok, acts, _, meta = solve_native_segment(
        stock_blw2_z, target_level=LEVEL_PLETHORA, stop_on_ending=False,
        max_seconds=180.0, frame_skip=NATIVE_FRAME_SKIP, burst_steps=100, seed_offset=7703, pool=pool,
    )
    if ok:
        data["stock_blw2"].append(acts)
        print(f"  + Stock BLW2 solved ({len(acts)} steps)", flush=True)
    else:
        print(f"  [warn] Stock BLW2 missed within 180s ({meta})", flush=True)

    # Add 2nd diverse Plethora Heady Metal seed!
    print("=== Diverse Seed: Plethora Heady Metal #2 ===", flush=True)
    ok, acts, _, meta = solve_native_segment(
        pleth_z, target_level=None, stop_on_ending=True,
        max_seconds=200.0, frame_skip=NATIVE_FRAME_SKIP, burst_steps=110, seed_offset=7704, pool=pool,
    )
    if ok:
        data["plethora"].append(acts)
        print(f"  + Plethora #2 solved ({len(acts)} steps)", flush=True)

    cache_p.write_text(json.dumps(data))
    print(
        f"[hc-seeds] Ready: blw1={len(data['blw1'])}, blw2={len(data['blw2'])}, "
        f"stock_blw2={len(data['stock_blw2'])}, plethora={len(data['plethora'])}",
        flush=True,
    )
    return data


def evaluate_matrix_fast(
    model: StructKidPolicy,
    blw1_z: bytes,
    blw2_z: bytes,
    stock_blw2_z: bytes,
    pleth_z: bytes,
    seed_base: int = 9000,
) -> tuple[dict, list[tuple[str, bytes, int]]]:
    """Evaluate clean, startup-jitter, sticky-1%, sticky-2%, and stock-BLW2, returning failure rewinds."""
    failures: list[tuple[str, bytes, int]] = []

    ev_full_clean = rollout_student(
        model, blw1_z, None, True, frame_skip=NATIVE_FRAME_SKIP, jitter_prob=0.0, capture_snapshots=True
    )
    if not ev_full_clean["won"] and ev_full_clean["rewind_state_z"] is not None:
        failures.append(("full_clean", ev_full_clean["rewind_state_z"], ev_full_clean["fail_level"]))

    ev_stock = rollout_student(
        model, stock_blw2_z, LEVEL_PLETHORA, False, frame_skip=NATIVE_FRAME_SKIP, jitter_prob=0.0, capture_snapshots=True
    )
    if not ev_stock["won"] and ev_stock["rewind_state_z"] is not None:
        failures.append(("stock_blw2", ev_stock["rewind_state_z"], LEVEL_BLW2))

    full_sj = [
        rollout_student(
            model, blw1_z, None, True, frame_skip=NATIVE_FRAME_SKIP, jitter_prob=0.0,
            start_jitter_max=10, seed=seed_base + k, capture_snapshots=True
        )
        for k in range(6)
    ]
    full_s1 = [
        rollout_student(
            model, blw1_z, None, True, frame_skip=NATIVE_FRAME_SKIP, jitter_prob=0.01,
            start_jitter_max=6, seed=seed_base + 100 + k, capture_snapshots=True
        )
        for k in range(6)
    ]
    blw2_s2 = [
        rollout_student(
            model, blw2_z, LEVEL_PLETHORA, False, frame_skip=NATIVE_FRAME_SKIP, jitter_prob=0.02,
            start_jitter_max=6, seed=seed_base + 200 + k, capture_snapshots=True
        )
        for k in range(6)
    ]
    pleth_s2 = [
        rollout_student(
            model, pleth_z, None, True, frame_skip=NATIVE_FRAME_SKIP, jitter_prob=0.02,
            start_jitter_max=6, seed=seed_base + 300 + k, capture_snapshots=True
        )
        for k in range(6)
    ]

    for tag, arr in (("full_sj", full_sj), ("full_s1", full_s1), ("blw2_s2", blw2_s2), ("pleth_s2", pleth_s2)):
        for r in arr:
            if not r["won"] and r["rewind_state_z"] is not None:
                failures.append((tag, r["rewind_state_z"], r["fail_level"]))
                break  # At most 1 failure per bucket per round

    metrics = {
        "full_clean": bool(ev_full_clean["won"]),
        "stock_blw2_clean": bool(ev_stock["won"]),
        "full_start_jitter": float(np.mean([x["won"] for x in full_sj])),
        "full_sticky_1pct": float(np.mean([x["won"] for x in full_s1])),
        "blw2_sticky_2pct": float(np.mean([x["won"] for x in blw2_s2])),
        "pleth_sticky_2pct": float(np.mean([x["won"] for x in pleth_s2])),
    }
    metrics["composite"] = round(
        (1000.0 if metrics["full_clean"] else 0.0)
        + (250.0 if metrics["stock_blw2_clean"] else 0.0)
        + metrics["full_start_jitter"] * 400.0
        + metrics["full_sticky_1pct"] * 500.0
        + metrics["blw2_sticky_2pct"] * 400.0
        + metrics["pleth_sticky_2pct"] * 400.0,
        2,
    )
    return metrics, failures


def run_model_hill_climb(
    base_dir: Path,
    out_dir: Path,
    rounds: int = 8,
    train_steps: int = 900,
    workers: int = 8,
) -> dict:
    ctx = mp.get_context("spawn")
    pool = ctx.Pool(processes=workers, initializer=_init_native_worker)
    try:
        seeds = build_diverse_seeds(base_dir, out_dir, pool)
        blw1_z = (out_dir / "blw1_start.state.z").read_bytes()
        blw2_z = (out_dir / "blw2_start.state.z").read_bytes()
        stock_blw2_z = (out_dir / "stock_blw2.state.z").read_bytes()
        pleth_z = (out_dir / "plethora_start.state.z").read_bytes()

        # Use 1 clean canonical seed per distinct start state (avoids multi-modal averaging on identical states!)
        # while including the distinct Unseen Stock BlueLakeWoods2 start state!
        episodes: list[tuple[np.ndarray, np.ndarray, float]] = []
        for acts in seeds["blw1"][:1]:
            o, a, _, _ = extract_native_episode(blw1_z, acts, frame_skip=NATIVE_FRAME_SKIP)
            episodes.append((o, a, 1.0))
        for acts in seeds["blw2"][:1]:
            o, a, _, _ = extract_native_episode(blw2_z, acts, frame_skip=NATIVE_FRAME_SKIP)
            episodes.append((o, a, 1.4))
        for acts in seeds["stock_blw2"][:1]:
            o, a, _, _ = extract_native_episode(stock_blw2_z, acts, frame_skip=NATIVE_FRAME_SKIP)
            episodes.append((o, a, 1.5))
        for acts in seeds["plethora"][:1]:
            o, a, _, _ = extract_native_episode(pleth_z, acts, frame_skip=NATIVE_FRAME_SKIP)
            episodes.append((o, a, 1.5))

        print(
            f"[hc] Bootstrapped {len(episodes)} diverse stage episodes "
            f"({sum(len(a) for _, a, _ in episodes):,} total steps)",
            flush=True,
        )

        # Warm-start from our verified v3 actor so we never lose clean performance
        model = StructKidPolicy(obs_dim=STRUCT_OBS_DIM, num_actions=NUM_PPO_ACTIONS)
        prev_sd = torch.load(base_dir / "best.pt", map_location="cpu", weights_only=True)
        model.load_state_dict(prev_sd["model"])

        # Measure baseline before hill-climb
        base_m, _ = evaluate_matrix_fast(model, blw1_z, blw2_z, stock_blw2_z, pleth_z)
        print(f"[hc] BASELINE (native_dagger_v3): {json.dumps(base_m)}", flush=True)
        best_score = base_m["composite"]
        best_sd = {k: v.clone() for k, v in model.state_dict().items()}
        torch.save({"model": best_sd, "round": -1, "metrics": base_m, "frame_skip": NATIVE_FRAME_SKIP}, out_dir / "best.pt")

        history = [{"round": -1, "episodes": len(episodes), "metrics": base_m}]

        for r in range(rounds):
            t0 = time.perf_counter()
            lr_r = 5e-4 if r == 0 else 3e-4
            loss_r, acc_r = train_dagger_actor(
                model, episodes, steps=train_steps, batch_size=32, seq_len=96, lr=lr_r, obs_noise=0.008
            )
            dt_tr = time.perf_counter() - t0
            m, failures = evaluate_matrix_fast(model, blw1_z, blw2_z, stock_blw2_z, pleth_z)

            kept = False
            if m["full_clean"] and m["composite"] > best_score:
                best_score = m["composite"]
                best_sd = {k: v.clone() for k, v in model.state_dict().items()}
                tmp = out_dir / "best.pt.tmp"
                torch.save({"model": best_sd, "round": r, "metrics": m, "frame_skip": NATIVE_FRAME_SKIP}, tmp)
                os.replace(tmp, out_dir / "best.pt")
                kept = True
            elif not m["full_clean"]:
                # Strict ratchet: restore best weights before next round if clean regressed
                model.load_state_dict(best_sd)

            rec = {
                "round": r,
                "episodes": len(episodes),
                "dataset_steps": int(sum(len(a) for _, a, _ in episodes)),
                "train_loss": round(loss_r, 5),
                "train_acc": round(acc_r, 4),
                "kept_new_best": kept,
                "metrics": m,
            }
            history.append(rec)
            (out_dir / "history.json").write_text(json.dumps(history, indent=2))
            print(
                f"\n[HC R{r:02d}] eps={len(episodes)} steps={rec['dataset_steps']:,} loss={loss_r:.4f} acc={acc_r*100:.1f}% ({dt_tr:.1f}s) "
                f"{'*** NEW BEST! ***' if kept else ''}\n"
                f"  clean={m['full_clean']} stockBLW2={m['stock_blw2_clean']} | "
                f"fullSJ={m['full_start_jitter']*100:.0f}% fullS1={m['full_sticky_1pct']*100:.0f}% | "
                f"blw2S2={m['blw2_sticky_2pct']*100:.0f}% plethS2={m['pleth_sticky_2pct']*100:.0f}% | "
                f"score={m['composite']:.1f} (best={best_score:.1f})",
                flush=True,
            )

            # Recover up to 2 failures per round with generous budgets
            recovered = 0
            for idx_f, (tag, rz, flvl) in enumerate(failures[:2]):
                tgt_lvl, stop_end = _next_target_for_level(flvl)
                budget = 140.0 if flvl in (LEVEL_BLW2, LEVEL_PLETHORA) else 40.0
                print(f"  [hc-recover:{tag}] lvl=0x{flvl:02X} budget={budget:.0f}s...", flush=True)
                ok_rec, acts_rec, _, meta_rec = solve_native_segment(
                    rz, target_level=tgt_lvl, stop_on_ending=stop_end,
                    max_seconds=budget, frame_skip=NATIVE_FRAME_SKIP,
                    burst_steps=100, seed_offset=8000 + 30 * r + idx_f, pool=pool, verbose=False,
                )
                if ok_rec and len(acts_rec) > 0:
                    o_rec, a_rec, _, _ = extract_native_episode(rz, acts_rec, frame_skip=NATIVE_FRAME_SKIP)
                    episodes.append((o_rec, a_rec, 1.8))
                    recovered += 1
                    print(f"    -> RECOVERED! +{len(a_rec)} steps ({meta_rec})", flush=True)
                else:
                    print(f"    -> Missed within {budget:.0f}s ({meta_rec})", flush=True)
            if recovered == 0 and r >= 3 and best_score >= 1800.0:
                break

        return {"best_score": best_score, "history": history}
    finally:
        pool.close()
        pool.join()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--base-dir", default="checkpoints/native_dagger_v3")
    p.add_argument("--out-dir", default="checkpoints/hill_climb_v1")
    p.add_argument("--rounds", type=int, default=6)
    p.add_argument("--train-steps", type=int, default=900)
    args = p.parse_args()
    run_model_hill_climb(Path(args.base_dir), Path(args.out_dir), rounds=args.rounds, train_steps=args.train_steps)


if __name__ == "__main__":
    main()

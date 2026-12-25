"""Blood-Powered Rewind-Teacher Sticky-Recovery DAgger (439-dim, zero multi-modal pollution).

Breaks the sticky-noise ceiling of pure Self-Imitation Learning:
1. Rolls out the current best 439-dim policy via Blood `libkc.dylib` under real 1.5%
   sticky-action noise on strictly disjoint training seeds (`60000+`), keeping a rolling
   ring buffer of `(state_z, hx)` every 4 steps.
2. When a noisy episode dies in BLW2 cave, BLW2 upper sky, or Plethora lure/stomp,
   rewinds 24 native steps (~0.8 s before death) to capture the exact sticky-perturbed
   off-corridor `(state_z, hx_at_rewind)`.
3. Runs native 12-action Go-Explore (`solve_native_segment`) from that exact off-corridor
   state to prove a complete stage win, then keeps ONLY the first `recovery_window`
   steps (220 steps = 7.3 s) of the verified winning recovery so it fixes the exact
   death basin WITHOUT introducing conflicting random-burst actions downstream!
4. Trains the 439-dim Actor with:
     2.2 * Canonical Clean Core CE + 1.0 * Verified Rewind-Recovery CE + 0.08 * Reverse KL
   and ratchets strictly upward on the 9-second 26-seed held-out Blood eval (`9000..9500`),
   stopping early on diminishing returns.
"""
from __future__ import annotations

import argparse
import copy
import json
import multiprocessing as mp
import os
import time
import zlib
from pathlib import Path
from typing import Any

import numpy as np
import stable_retro as retro
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.actions import ACTION_TABLE
from src.blood_eval import evaluate_policy_blood
from src.blood_kernel import BloodKernel, HX_DIM, NUM_ACTIONS, OBS_DIM, pack_model_weights_f32
from src.kc_ram import LEVEL_BLW1, LEVEL_BLW2, LEVEL_PLETHORA, read_heady_pos, read_state
from src.native_mdp import NATIVE_FRAME_SKIP, _init_native_worker, solve_native_segment, step_native
from src.struct_model import StructKidPolicy
from src.train_blood_sil_ppo import _collect_canonical_episodes, _sample_chunk_batch


def collect_sticky_failure_rewinds(
    model: StructKidPolicy,
    seed_dir: Path,
    round_idx: int,
    max_rewinds_per_stage: int = 2,
    rewind_steps: int = 84,
) -> list[dict[str, Any]]:
    """Roll out current policy under sticky noise on training seeds and capture pre-death rewinds."""
    bk = BloodKernel()
    weights = pack_model_weights_f32(model)
    env = retro.make("KidChameleon-Genesis-v0", state="BlueLakeWoods1", render_mode=None)
    env.reset()

    stage_specs = [
        ("blw2", (seed_dir / "blw2_start.state.z").read_bytes(), LEVEL_PLETHORA, False, 0.015, 6),
        ("plethora", (seed_dir / "plethora_start.state.z").read_bytes(), None, True, 0.012, 6),
        ("blw1", (seed_dir / "blw1_start.state.z").read_bytes(), LEVEL_BLW2, False, 0.04, 6),
    ]

    rewinds: list[dict[str, Any]] = []
    hx = np.zeros(HX_DIM, dtype=np.float32)

    for s_name, sz, tgt_lvl, stop_end, jp, sj_max in stage_specs:
        found = 0
        for trial in range(14):
            if found >= max_rewinds_per_stage:
                break
            seed = 60000 + round_idx * 1000 + trial * 31 + (0 if s_name == "blw2" else (100 if s_name == "plethora" else 200))
            rng = np.random.default_rng(seed)
            env.em.set_state(zlib.decompress(sz))
            sj = int(rng.integers(0, sj_max + 1))
            for _ in range(sj):
                env.step(ACTION_TABLE[0])

            hx.fill(0.0)
            st = read_state(env.get_ram())
            prev_lvl = st.level_id
            start_lives = st.lives
            prev_a = 0
            ring: list[tuple[int, bytes, np.ndarray, int, int]] = []
            failed = False
            won = False
            best_x = st.kid_x; best_p = 0; visited_cave = st.kid_y >= 460; blw2_up = False; best_bhp = st.boss_hp; best_hy = -100

            max_s = 2600 if s_name != "blw1" else 1200
            for step in range(max_s):
                ram = env.get_ram()
                st_cur = read_state(ram)
                if step % 4 == 0 and st_cur.in_game and st_cur.kid_alive:
                    ring.append((step, zlib.compress(env.em.get_state(), 1), hx.copy(), int(st_cur.kid_x), int(st_cur.kid_y)))
                    if len(ring) > 48:
                        ring.pop(0)

                act_g, _, _ = bk.step_ram(ram, weights, hx, mode=0)
                a = prev_a if rng.random() < jp else act_g
                prev_a = a
                st_a, trans, _, _ = step_native(env, a, prev_lvl, frame_skip=NATIVE_FRAME_SKIP)
                if stop_end and st_a.is_ending:
                    won = True; break
                if trans:
                    if prev_lvl == st_a.level_id:
                        continue
                    if tgt_lvl is not None and st_a.level_id == tgt_lvl:
                        won = True; break
                    failed = True; break
                if st_a.lives < start_lives:
                    failed = True; break

                if st_a.in_game and st_a.kid_alive:
                    if prev_lvl == LEVEL_BLW2:
                        if st_a.kid_y >= 460 or (0 < st_a.telepad_timer < 90):
                            visited_cave = True
                        if visited_cave and not blw2_up and st_a.kid_x >= 400 and st_a.kid_y < 360:
                            blw2_up = True; best_x = st_a.kid_x; best_p = step
                        if 0 < st_a.telepad_timer < 90:
                            best_p = step
                    if st_a.kid_x > best_x + 8:
                        best_x = st_a.kid_x; best_p = step
                    if prev_lvl == LEVEL_PLETHORA:
                        _, hy, dt = read_heady_pos(env.get_ram())
                        if st_a.boss_hp < best_bhp:
                            best_bhp = st_a.boss_hp; best_p = step
                        elif hy > best_hy + 10:
                            best_hy = hy; best_p = step
                        elif st_a.boss_hp == 0 and dt > 0:
                            best_p = step
                if step - best_p > (800 if prev_lvl == LEVEL_PLETHORA else 450):
                    failed = True; break

            if failed and not won and len(ring) >= 8:
                # Rewind ~2.8s (84 native steps) BEFORE lives decrements so Kid is still on solid ground
                # before entering the fatal fall/death animation (~45-60 steps)!
                target_step = max(0, ring[-1][0] - rewind_steps)
                chosen = min(ring, key=lambda r: abs(r[0] - target_step))
                rewinds.append({
                    "stage": s_name,
                    "state_z": chosen[1],
                    "hx_init": chosen[2],
                    "target_level": tgt_lvl,
                    "stop_on_ending": stop_end,
                    "step": chosen[0],
                    "kid_x": chosen[3],
                    "kid_y": chosen[4],
                })
                found += 1
                print(f"  [rewind] {s_name:8s} trial={trial:2d} rewound to step={chosen[0]:4d} pos=({chosen[3]},{chosen[4]})", flush=True)

    env.close()
    return rewinds


def extract_blood_recovery_clip(
    state_z: bytes,
    hx_init: np.ndarray,
    acts: list[int],
    stage_name: str,
    window_steps: int = 240,
) -> dict[str, Any]:
    """Extract Blood-exact 439-dim obs for the truncated recovery window of a verified winning solve."""
    bk = BloodKernel()
    env = retro.make("KidChameleon-Genesis-v0", state="BlueLakeWoods1", render_mode=None)
    env.reset()
    env.em.set_state(zlib.decompress(state_z))
    prev_lvl = read_state(env.get_ram()).level_id

    use_acts = acts[:window_steps] if window_steps > 0 else acts
    obs_list: list[np.ndarray] = []
    act_list: list[int] = []
    for a in use_acts:
        obs_arr = np.empty(OBS_DIM, dtype=np.float32)
        bk.extract_obs(env.get_ram(), mode=0, out=obs_arr)
        obs_list.append(obs_arr)
        act_list.append(int(a))
        st, trans, _, _ = step_native(env, int(a), prev_lvl, frame_skip=NATIVE_FRAME_SKIP)
        if st.is_ending:
            break
        if trans and st.level_id != prev_lvl:
            break
    env.close()
    n = len(act_list)
    return {
        "name": f"rewind_{stage_name}",
        "obs": np.stack(obs_list, axis=0),
        "act": np.asarray(act_list, dtype=np.int64),
        "valid": np.ones(n, dtype=np.float32),
        "hx_init": hx_init.astype(np.float32),
    }


def train_rewind_dagger(
    init_ckpt: Path,
    seed_dir: Path,
    out_dir: Path,
    rounds: int = 5,
    recovery_window: int = 240,
    train_steps: int = 220,
    num_workers: int = 8,
    lr: float = 7e-5,
    kl_coef: float = 0.08,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    model = StructKidPolicy(obs_dim=OBS_DIM, num_actions=NUM_ACTIONS)
    sd = torch.load(init_ckpt, map_location="cpu", weights_only=True)
    model.load_state_dict(sd["model"])
    print(f"[rewind-dagger] Loaded {init_ckpt} ({model.param_count():,} params)", flush=True)

    anchor = copy.deepcopy(model).eval()
    for p in anchor.parameters():
        p.requires_grad_(False)

    canonical_eps = _collect_canonical_episodes(seed_dir)
    base_ev = evaluate_policy_blood(model, seed_dir, num_workers=num_workers)
    print(f"[rewind-dagger] BASELINE 26-seed eval ({base_ev['eval_sec']}s): {json.dumps(base_ev)}", flush=True)
    best_score = base_ev["composite"]
    best_sd = copy.deepcopy(model.state_dict())
    torch.save({"model": best_sd, "round": 0, "eval": base_ev, "frame_skip": NATIVE_FRAME_SKIP}, out_dir / "best.pt")

    recovery_clips: list[dict[str, Any]] = []
    actor_params = [p for n, p in model.named_parameters() if not n.startswith(("c_", "critic."))]
    opt = torch.optim.AdamW(actor_params, lr=lr, weight_decay=1e-4)
    rng = np.random.default_rng(1225)
    history: list[dict[str, Any]] = [{"round": 0, "eval": base_ev, "clips": 0}]
    stale_rounds = 0

    ctx = mp.get_context("spawn")
    for rnd in range(1, rounds + 1):
        model.load_state_dict(best_sd)
        model.eval()
        print(f"\n=== Rewind-DAgger Round {rnd}/{rounds} ===", flush=True)
        rewinds = collect_sticky_failure_rewinds(model, seed_dir, rnd, max_rewinds_per_stage=2)

        solved_this_round = 0
        with ctx.Pool(processes=num_workers, initializer=_init_native_worker) as pool:
            for r_i, rw in enumerate(rewinds):
                budget = 110.0 if rw["stage"] == "plethora" else (95.0 if rw["stage"] == "blw2" else 30.0)
                ok, acts, _, meta = solve_native_segment(
                    rw["state_z"],
                    target_level=rw["target_level"],
                    stop_on_ending=rw["stop_on_ending"],
                    max_seconds=budget,
                    frame_skip=NATIVE_FRAME_SKIP,
                    burst_steps=100,
                    seed_offset=7000 + rnd * 100 + r_i * 7,
                    pool=pool,
                )
                print(
                    f"  [teacher] {rw['stage']:8s} pos=({rw['kid_x']},{rw['kid_y']}) -> ok={ok} len={len(acts)} meta={meta.get('level_id')}/{meta.get('boss_hp')}",
                    flush=True,
                )
                if ok and len(acts) >= 16:
                    clip = extract_blood_recovery_clip(
                        rw["state_z"], rw["hx_init"], acts, rw["stage"], window_steps=recovery_window
                    )
                    recovery_clips.append(clip)
                    solved_this_round += 1

        if not recovery_clips:
            print(f"[rewind-dagger R{rnd}] No recoveries solved yet.", flush=True)
            stale_rounds += 1
            if stale_rounds >= 2:
                break
            continue

        # Train actor mixing 60% canonical clean core + 40% verified truncated rewind recoveries!
        model.train()
        losses, kls = [], []
        for _ in range(train_steps):
            obs_c, act_c, m_c, hx_c = _sample_chunk_batch(canonical_eps, 9, 128, rng, obs_noise_std=0.0)
            obs_r, act_r, m_r, hx_r = _sample_chunk_batch(recovery_clips, 7, 128, rng, obs_noise_std=0.002)
            obs_cat = torch.cat([obs_c, obs_r], dim=0)
            act_cat = torch.cat([act_c, act_r], dim=0)
            m_cat = torch.cat([m_c, m_r], dim=0)
            hx_cat = torch.cat([hx_c, hx_r], dim=1)

            logits, _ = model.forward_actor(obs_cat, hx_cat[0:1])
            ce = F.cross_entropy(logits.reshape(-1, NUM_ACTIONS), act_cat.reshape(-1), reduction="none", label_smoothing=0.005).view_as(m_cat)
            ce_clean = (ce[:9] * m_cat[:9]).sum() / m_cat[:9].sum().clamp_min(1.0)
            ce_rec = (ce[9:] * m_cat[9:]).sum() / m_cat[9:].sum().clamp_min(1.0)

            with torch.no_grad():
                anc_l, _ = anchor.forward_actor(obs_cat, hx_cat[0:1])
                anc_lp = F.log_softmax(anc_l, dim=-1)
            lp = F.log_softmax(logits, dim=-1)
            rev_kl = (lp.exp() * (lp - anc_lp)).sum(dim=-1)
            kl_mean = (rev_kl * m_cat).sum() / m_cat.sum().clamp_min(1.0)

            loss = 2.2 * ce_clean + 1.0 * ce_rec + kl_coef * kl_mean
            opt.zero_grad(set_to_none=True); loss.backward()
            nn.utils.clip_grad_norm_(actor_params, 1.0); opt.step()
            losses.append(float(loss.item())); kls.append(float(kl_mean.item()))

        model.eval()
        ev = evaluate_policy_blood(model, seed_dir, num_workers=num_workers)
        kept = False
        if ev["full_clean"] and ev["stock_blw2_clean"] and ev["composite"] > best_score:
            best_score = ev["composite"]
            best_sd = copy.deepcopy(model.state_dict())
            tmp = out_dir / "best.pt.tmp"
            torch.save({"model": best_sd, "round": rnd, "eval": ev, "frame_skip": NATIVE_FRAME_SKIP}, tmp)
            os.replace(tmp, out_dir / "best.pt")
            kept = True
            stale_rounds = 0
        else:
            stale_rounds += 1

        rec = {
            "round": rnd,
            "solved_new": solved_this_round,
            "total_clips": len(recovery_clips),
            "loss": round(float(np.mean(losses)), 4),
            "kl": round(float(np.mean(kls)), 4),
            "kept": kept,
            "eval": ev,
        }
        history.append(rec)
        (out_dir / "history.json").write_text(json.dumps(history, indent=2))
        print(
            f"[rewind-dagger R{rnd}/{rounds}] +clips={solved_this_round} (tot={len(recovery_clips)}) "
            f"loss={rec['loss']:.4f} kl={rec['kl']:.4f} | "
            f"clean={'WIN' if ev['full_clean'] else 'FAIL'} stockBLW2={'WIN' if ev['stock_blw2_clean'] else 'FAIL'} "
            f"fullSJ={ev['full_start_jitter']*100:.0f}% fullS1={ev['full_sticky_1pct']*100:.0f}% "
            f"blw2S1={ev['blw2_sticky_1pct']*100:.0f}% plethS1={ev['pleth_sticky_1pct']*100:.0f}% | "
            f"score={ev['composite']:.1f} (best={best_score:.1f}) {'*NEW BEST*' if kept else ''}",
            flush=True,
        )
        if stale_rounds >= 3:
            print("[rewind-dagger] Diminishing returns (3 rounds without new best); stopping cleanly.", flush=True)
            break

    return {"best_score": best_score, "history": history}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--init-ckpt", default="checkpoints/blood_sil_v1/best.pt")
    p.add_argument("--seed-dir", default="checkpoints/hill_climb_v2")
    p.add_argument("--out-dir", default="checkpoints/rewind_dagger_v1")
    p.add_argument("--rounds", type=int, default=5)
    p.add_argument("--window", type=int, default=240)
    args = p.parse_args()
    train_rewind_dagger(Path(args.init_ckpt), Path(args.seed_dir), Path(args.out_dir), rounds=args.rounds, recovery_window=args.window)


if __name__ == "__main__":
    main()

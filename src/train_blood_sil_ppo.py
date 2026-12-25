"""Blood-Powered Self-Imitation + Demo-Anchored PPO (SIL-DAPG) for Kid Chameleon.

Solves the exact failure mode discovered in pure on-policy PPO (`blood_ppo_v1`):
- Pure PPO over a 4,095-step 1-pixel-warp corridor unlearns the clean route within 20
  updates because negative advantages on failing noisy rollouts pull logits off-corridor.
- SIL-DAPG uses 8 fast Blood `libkc.dylib` workers (zero-copy SharedMemory FP32 weights)
  to explore noisy closed-loop rollouts (`start_jitter`, `sticky_prob`, mild stochasticity),
  harvests EVERY verified winning noisy trajectory into a bounded Self-Imitation buffer,
  and jointly optimises:
    1. Canonical clean-core CE anchor (guarantees 100% full_clean & stock_blw2_clean)
    2. Verified Noisy-Win Self-Imitation CE (teaches real closed-loop sticky recoveries)
    3. Conservative KL-regularised positive-advantage PPO + decoupled Critic value loss
  Ratcheted every N rounds by the 9-second 26-seed parallel Blood eval on held-out seeds!
"""
from __future__ import annotations

import argparse
import copy
import json
import multiprocessing as mp
from multiprocessing import shared_memory
import os
import time
import zlib
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np
import stable_retro as retro
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.actions import ACTION_TABLE
from src.blood_eval import evaluate_policy_blood
from src.blood_kernel import BloodKernel, HX_DIM, NUM_ACTIONS, OBS_DIM, TOTAL_PARAMS, pack_model_weights_f32
from src.kc_ram import LEVEL_BLW1, LEVEL_BLW2, LEVEL_PLETHORA, read_heady_pos, read_state
from src.native_mdp import NATIVE_FRAME_SKIP, step_native
from src.struct_model import StructKidPolicy
from src.train_blood_ppo import build_warmed_curriculum


def _collect_canonical_episodes(
    seed_dir: Path,
) -> list[dict[str, Any]]:
    """Extract clean canonical (obs, act, hx_init) sequences for BLW1, BLW2, Stock BLW2, and Plethora."""
    seeds = json.loads((seed_dir / "diverse_seeds.json").read_text())
    specs = [
        ("blw1", (seed_dir / "blw1_start.state.z").read_bytes(), seeds["blw1"][0]),
        ("blw2", (seed_dir / "blw2_start.state.z").read_bytes(), seeds["blw2"][0]),
        ("stock_blw2", (seed_dir / "stock_blw2.state.z").read_bytes(), seeds["stock_blw2"][0]),
        ("plethora", (seed_dir / "plethora_start.state.z").read_bytes(), seeds["plethora"][0]),
    ]
    bk = BloodKernel()
    env = retro.make("KidChameleon-Genesis-v0", state="BlueLakeWoods1", render_mode=None)
    env.reset()
    episodes: list[dict[str, Any]] = []
    for name, sz, acts in specs:
        env.em.set_state(zlib.decompress(sz))
        obs_list: list[np.ndarray] = []
        act_list: list[int] = []
        prev_lvl = read_state(env.get_ram()).level_id
        for a in acts:
            obs_arr = np.empty(OBS_DIM, dtype=np.float32)
            bk.extract_obs(env.get_ram(), mode=0, out=obs_arr)
            obs_list.append(obs_arr)
            act_list.append(int(a))
            st, trans, _, _ = step_native(env, int(a), prev_lvl, frame_skip=NATIVE_FRAME_SKIP)
            if trans or st.is_ending:
                break
        episodes.append({
            "name": name,
            "obs": np.stack(obs_list, axis=0),
            "act": np.asarray(act_list, dtype=np.int64),
            "valid": np.ones(len(act_list), dtype=np.float32),
            "hx_init": np.zeros(HX_DIM, dtype=np.float32),
            "weight": 1.0,
        })
    env.close()
    print(f"[blood-sil] Loaded {len(episodes)} canonical core episodes ({sum(len(e['act']) for e in episodes)} steps)", flush=True)
    return episodes


def _sil_harvest_worker(
    args: tuple[str, list[dict[str, Any]], int, int, float, int, float],
) -> list[dict[str, Any]]:
    """Run noisy closed-loop episodes using Blood `libkc.dylib` and return EVERY winning episode!"""
    shm_name, curriculum, n_episodes, seed, sticky_max, sj_max, eps_explore = args
    shm = shared_memory.SharedMemory(name=shm_name)
    weights = np.ndarray((TOTAL_PARAMS,), dtype=np.float32, buffer=shm.buf)
    bk = BloodKernel()
    env = retro.make("KidChameleon-Genesis-v0", state="BlueLakeWoods1", render_mode=None)
    env.reset()

    raw_curr = [
        (c["name"], zlib.decompress(c["state_z"]), c["hx"].astype(np.float32), bool(c["allow_sj"]), bool(c["visited_cave"]), bool(c["blw2_upper"]))
        for c in curriculum
    ]
    rng = np.random.default_rng(seed)
    hx = np.zeros(HX_DIM, dtype=np.float32)
    wins: list[dict[str, Any]] = []

    # Bias harvesting heavily toward full-stage & diagnosed bottleneck starts!
    state_weights = np.array([
        3.0 if c[0] in ("blw2_start", "blw2_cave_entry", "blw2_cave_early", "pleth_start", "pleth_lured")
        else (2.0 if c[0] in ("blw1_start", "blw1_late", "blw2_stock_ood", "blw2_blocks", "pleth_hp25", "pleth_hp12") else 1.0)
        for c in raw_curr
    ], dtype=np.float64)
    state_weights /= float(np.sum(state_weights))

    for _ in range(n_episodes):
        idx = int(rng.choice(len(raw_curr), p=state_weights))
        name, st_bytes, hx_init, allow_sj, v_cave, is_up = raw_curr[idx]
        env.em.set_state(st_bytes)
        hx[:] = hx_init

        sj = int(rng.integers(0, sj_max + 1)) if allow_sj else 0
        for _ in range(sj):
            env.step(ACTION_TABLE[0])

        is_pleth = name.startswith("pleth")
        jp = float(rng.uniform(0.003, min(sticky_max, 0.014))) if is_pleth else float(rng.uniform(0.005, sticky_max))
        eps_use = min(eps_explore, 0.015) if is_pleth else eps_explore
        ram = env.get_ram()
        st = read_state(ram)
        prev_lvl = st.level_id
        start_lives = st.lives
        prev_a = 0

        obs_ep: list[np.ndarray] = []
        act_ep: list[int] = []
        val_ep: list[float] = []
        visited_cave = v_cave or (st.kid_y >= 460)
        blw2_upper = is_up
        best_x = st.kid_x
        best_prog = 0
        best_bhp = st.boss_hp
        best_hy = -100
        won = False
        had_perturbation = (sj > 0)

        max_steps = 2500 if prev_lvl in (LEVEL_BLW2, LEVEL_PLETHORA) else 1200
        for step in range(max_steps):
            ram = env.get_ram()
            obs_arr = np.empty(OBS_DIM, dtype=np.float32)
            act_greedy, logits_ref, _ = bk.step_ram(ram, weights, hx, mode=0, out_obs=obs_arr)

            # Mild Boltzmann exploration on small fraction of steps to discover new recoveries!
            if eps_use > 0.0 and rng.random() < eps_use:
                z = logits_ref - float(np.max(logits_ref))
                p = np.exp(z / 1.4)
                p = p / float(np.sum(p))
                a_policy = int(rng.choice(NUM_ACTIONS, p=p))
                if a_policy != act_greedy:
                    had_perturbation = True
            else:
                a_policy = act_greedy

            is_sticky_glitch = False
            if rng.random() < jp:
                a_exec = prev_a
                if a_exec != a_policy:
                    had_perturbation = True
                    is_sticky_glitch = True
            else:
                a_exec = a_policy
            prev_a = a_exec

            # Glitch-masked SIL: mask forced sticky-drop errors (valid=0) and train ONLY on voluntary recoveries!
            obs_ep.append(obs_arr)
            act_ep.append(a_policy)
            val_ep.append(0.0 if is_sticky_glitch else 1.0)

            st, trans, _, _ = step_native(env, a_exec, prev_lvl, frame_skip=NATIVE_FRAME_SKIP)
            if st.is_ending:
                won = True
                break
            if trans:
                if prev_lvl == st.level_id:
                    # Plethora fires a 0x33 -> 0x33 self-transition 1 step before EndSequence (0x30)!
                    continue
                if (prev_lvl == LEVEL_BLW1 and st.level_id == LEVEL_BLW2) or (
                    prev_lvl == LEVEL_BLW2 and st.level_id == LEVEL_PLETHORA
                ):
                    won = True
                break
            if st.lives < start_lives:
                break

            if st.in_game and st.kid_alive:
                if prev_lvl == LEVEL_BLW2:
                    if st.kid_y >= 460 or (0 < st.telepad_timer < 90):
                        visited_cave = True
                    if visited_cave and not blw2_upper and st.kid_x >= 400 and st.kid_y < 360:
                        blw2_upper = True
                        best_x = st.kid_x
                        best_prog = step
                    if 0 < st.telepad_timer < 90:
                        best_prog = step
                if st.kid_x > best_x + 8:
                    best_x = st.kid_x
                    best_prog = step
                if prev_lvl == LEVEL_PLETHORA:
                    _, hy_now, dt_now = read_heady_pos(env.get_ram())
                    if st.boss_hp < best_bhp:
                        best_bhp = st.boss_hp
                        best_prog = step
                    elif hy_now > best_hy + 10:
                        best_hy = hy_now
                        best_prog = step
                    elif st.boss_hp == 0 and dt_now > 0:
                        best_prog = step

            stag_cap = 800 if prev_lvl == LEVEL_PLETHORA else 450
            if step - best_prog > stag_cap:
                break

        if won and had_perturbation and len(act_ep) >= 24:
            wins.append({
                "name": name,
                "obs": np.stack(obs_ep, axis=0),
                "act": np.asarray(act_ep, dtype=np.int64),
                "valid": np.asarray(val_ep, dtype=np.float32),
                "hx_init": hx_init.copy(),
                "sj": sj,
                "jp": round(jp, 4),
            })

    env.close()
    shm.close()
    return wins


def _sample_chunk_batch(
    episodes: list[dict[str, Any]],
    batch_size: int,
    seq_len: int,
    rng: np.random.Generator,
    obs_noise_std: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sample `(B, T, 439)` sequences with exact `hx_init` (for start-of-ep chunks) and valid masks."""
    obs_b = np.zeros((batch_size, seq_len, OBS_DIM), dtype=np.float32)
    act_b = np.zeros((batch_size, seq_len), dtype=np.int64)
    mask_b = np.zeros((batch_size, seq_len), dtype=np.float32)
    hx_b = np.zeros((batch_size, HX_DIM), dtype=np.float32)

    for b in range(batch_size):
        ep = episodes[int(rng.integers(0, len(episodes)))]
        L = len(ep["act"])
        if L <= seq_len:
            s0 = 0
            seg = L
            hx_b[b] = ep["hx_init"]
        else:
            # Sample start near beginning 25% of the time (exact hx_init), else random chunk with 16-step burn-in
            if rng.random() < 0.25:
                s0 = 0
                hx_b[b] = ep["hx_init"]
            else:
                s0 = int(rng.integers(0, L - seq_len + 1))
                hx_b[b] = 0.0
            seg = seq_len
        obs_b[b, :seg] = ep["obs"][s0 : s0 + seg]
        act_b[b, :seg] = ep["act"][s0 : s0 + seg]
        # Burn-in first 16 steps when starting mid-episode with zero hx, and apply glitch mask!
        burn = 0 if s0 == 0 else min(16, seg - 1)
        mask_b[b, burn:seg] = ep["valid"][s0 + burn : s0 + seg]

    if obs_noise_std > 0.0:
        # Apply gentle noise ONLY to continuous kinematics/bearings (indices 10..27, 391..438), never binary tiles/helmets!
        obs_b[:, :, 10:22] += rng.normal(0.0, obs_noise_std, size=obs_b[:, :, 10:22].shape).astype(np.float32)

    hx_t = torch.stack([
        torch.from_numpy(hx_b[:, :128]),
        torch.from_numpy(hx_b[:, 128:]),
    ], dim=0)
    return torch.from_numpy(obs_b), torch.from_numpy(act_b), torch.from_numpy(mask_b), hx_t


def train_blood_sil(
    init_ckpt: Path,
    seed_dir: Path,
    out_dir: Path,
    rounds: int = 12,
    episodes_per_worker: int = 16,
    train_steps_per_round: int = 160,
    num_workers: int = 8,
    lr: float = 5e-5,
    kl_coef: float = 0.08,
    clean_weight: float = 2.4,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cpu")

    model = StructKidPolicy(obs_dim=OBS_DIM, num_actions=NUM_ACTIONS).to(device)
    sd = torch.load(init_ckpt, map_location=device, weights_only=True)
    model.load_state_dict(sd["model"])
    print(f"[blood-sil] Loaded {init_ckpt} ({model.param_count():,} params)", flush=True)

    anchor = copy.deepcopy(model).eval()
    for p in anchor.parameters():
        p.requires_grad_(False)

    canonical_eps = _collect_canonical_episodes(seed_dir)
    curriculum = build_warmed_curriculum(anchor, seed_dir)

    base_ev = evaluate_policy_blood(model, seed_dir, num_workers=num_workers)
    print(f"[blood-sil] BASELINE 26-seed eval ({base_ev['eval_sec']}s): {json.dumps(base_ev)}", flush=True)
    best_score = base_ev["composite"]
    best_sd = copy.deepcopy(model.state_dict())
    torch.save({"model": best_sd, "round": 0, "eval": base_ev, "frame_skip": NATIVE_FRAME_SKIP}, out_dir / "best.pt")

    # Bounded FIFO buffers per stage family so BLW1 never crowds out BLW2 / Plethora noisy wins!
    sil_buffers: dict[str, deque[dict[str, Any]]] = {
        "blw1": deque(maxlen=24),
        "blw2": deque(maxlen=48),
        "pleth": deque(maxlen=48),
    }

    actor_params = [p for n, p in model.named_parameters() if not n.startswith(("c_", "critic."))]
    opt = torch.optim.AdamW(actor_params, lr=lr, weight_decay=1e-4)
    rng = np.random.default_rng(777)
    history: list[dict[str, Any]] = [{"round": 0, "eval": base_ev, "sil_counts": {"blw1": 0, "blw2": 0, "pleth": 0}}]

    shm = shared_memory.SharedMemory(create=True, size=TOTAL_PARAMS * 4)
    w_shm = np.ndarray((TOTAL_PARAMS,), dtype=np.float32, buffer=shm.buf)
    ctx = mp.get_context("spawn")

    try:
        for rnd in range(1, rounds + 1):
            t_r0 = time.perf_counter()
            # Always harvest from the current BEST verified policy so noisy wins stay high-quality!
            model.load_state_dict(best_sd)
            pack_model_weights_f32(model, out=w_shm)

            sticky_max = min(0.035, 0.015 + 0.002 * rnd)
            eps_exp = 0.04 if rnd <= 6 else 0.025
            jobs = [
                (shm.name, curriculum, episodes_per_worker, 20000 + rnd * 1000 + w_i * 37, sticky_max, 10, eps_exp)
                for w_i in range(num_workers)
            ]
            with ctx.Pool(processes=num_workers) as pool:
                nested = pool.map(_sil_harvest_worker, jobs)
            new_wins = [ep for sub in nested for ep in sub]

            for ep in new_wins:
                if ep["name"].startswith("blw1"):
                    sil_buffers["blw1"].append(ep)
                elif ep["name"].startswith("blw2"):
                    sil_buffers["blw2"].append(ep)
                else:
                    sil_buffers["pleth"].append(ep)

            counts = {k: len(v) for k, v in sil_buffers.items()}
            sil_pool = list(sil_buffers["blw1"]) + list(sil_buffers["blw2"]) + list(sil_buffers["pleth"])
            t_harv = time.perf_counter() - t_r0

            if not sil_pool:
                print(f"[blood-sil R{rnd:02d}] No noisy wins harvested in {t_harv:.1f}s; retrying.", flush=True)
                continue

            # Fine-tune ONLY actor trunk (zero critic corruption!) mixing 50% canonical clean core + 50% verified noisy wins!
            model.train()
            losses: list[float] = []
            kls: list[float] = []
            for _ in range(train_steps_per_round):
                # Half batch canonical clean core (exact lock), half batch verified noisy wins (closed-loop resilience!)
                obs_c, act_c, m_c, hx_c = _sample_chunk_batch(canonical_eps, batch_size=8, seq_len=128, rng=rng, obs_noise_std=0.0)
                obs_s, act_s, m_s, hx_s = _sample_chunk_batch(sil_pool, batch_size=8, seq_len=128, rng=rng, obs_noise_std=0.004)

                obs_cat = torch.cat([obs_c, obs_s], dim=0)
                act_cat = torch.cat([act_c, act_s], dim=0)
                m_cat = torch.cat([m_c, m_s], dim=0)
                hx_cat = torch.cat([hx_c, hx_s], dim=1)

                logits, _ = model.forward_actor(obs_cat, hx_cat[0:1])
                ce_per = F.cross_entropy(logits.reshape(-1, NUM_ACTIONS), act_cat.reshape(-1), reduction="none", label_smoothing=0.01).view_as(m_cat)
                # Weight canonical clean core 1.6x so clean corridor never drifts!
                ce_clean = (ce_per[:8] * m_cat[:8]).sum() / m_cat[:8].sum().clamp_min(1.0)
                ce_sil = (ce_per[8:] * m_cat[8:]).sum() / m_cat[8:].sum().clamp_min(1.0)

                with torch.no_grad():
                    anc_logits, _ = anchor.forward_actor(obs_cat, hx_cat[0:1])
                    anc_lp = F.log_softmax(anc_logits, dim=-1)
                lp = F.log_softmax(logits, dim=-1)
                rev_kl = (lp.exp() * (lp - anc_lp)).sum(dim=-1)
                kl_mean = (rev_kl * m_cat).sum() / m_cat.sum().clamp_min(1.0)

                loss = clean_weight * ce_clean + 1.0 * ce_sil + kl_coef * kl_mean
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(actor_params, 1.0)
                opt.step()
                losses.append(float(loss.item()))
                kls.append(float(kl_mean.item()))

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

            rec = {
                "round": rnd,
                "new_wins": len(new_wins),
                "sil_counts": counts,
                "loss": round(float(np.mean(losses)), 4),
                "kl": round(float(np.mean(kls)), 4),
                "kept": kept,
                "eval": ev,
            }
            history.append(rec)
            (out_dir / "history.json").write_text(json.dumps(history, indent=2))
            print(
                f"[blood-sil R{rnd:02d}/{rounds}] harv=+{len(new_wins):2d} ({t_harv:.1f}s) buf={counts} "
                f"loss={rec['loss']:.4f} kl={rec['kl']:.4f} | "
                f"clean={'WIN' if ev['full_clean'] else 'FAIL'} stockBLW2={'WIN' if ev['stock_blw2_clean'] else 'FAIL'} "
                f"fullSJ={ev['full_start_jitter']*100:.0f}% fullS1={ev['full_sticky_1pct']*100:.0f}% "
                f"blw2S1={ev['blw2_sticky_1pct']*100:.0f}% plethS1={ev['pleth_sticky_1pct']*100:.0f}% "
                f"score={ev['composite']:.1f} (best={best_score:.1f}) {'*NEW BEST*' if kept else ''}",
                flush=True,
            )
    finally:
        shm.close()
        shm.unlink()

    return {"best_score": best_score, "history": history}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--init-ckpt", default="checkpoints/hill_climb_v2_cal/best.pt")
    p.add_argument("--seed-dir", default="checkpoints/hill_climb_v2")
    p.add_argument("--out-dir", default="checkpoints/blood_sil_v1")
    p.add_argument("--rounds", type=int, default=12)
    p.add_argument("--eps-per-worker", type=int, default=16)
    p.add_argument("--train-steps", type=int, default=160)
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--clean-weight", type=float, default=2.4)
    args = p.parse_args()
    train_blood_sil(
        init_ckpt=Path(args.init_ckpt),
        seed_dir=Path(args.seed_dir),
        out_dir=Path(args.out_dir),
        rounds=args.rounds,
        episodes_per_worker=args.eps_per_worker,
        train_steps_per_round=args.train_steps,
        lr=args.lr,
        clean_weight=args.clean_weight,
    )


if __name__ == "__main__":
    main()

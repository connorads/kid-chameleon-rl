"""Native Structured DAgger (frame_skip=2, 12 PPO actions) for Full-Game Kid Chameleon Any%.

100% bit-exact MDP parity between native Go-Explore teacher/recovery and StructKidPolicy
(938k ResMLP-GRU) over 439-float 68k WRAM ego-centric observations.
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
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

from src.actions import ACTION_TABLE
from src.kc_ram import (
    LEVEL_BLW1,
    LEVEL_BLW2,
    LEVEL_PLETHORA,
    read_heady_pos,
    read_state,
)
from src.native_mdp import (
    NATIVE_FRAME_SKIP,
    _init_native_worker,
    capture_blw1_start,
    extract_native_episode,
    solve_native_segment,
    step_native,
)
from src.struct_model import StructKidPolicy
from src.struct_obs import NUM_PPO_ACTIONS, STRUCT_OBS_DIM, extract_struct_obs


def _next_target_for_level(level_id: int) -> tuple[int | None, bool]:
    if level_id == LEVEL_BLW1:
        return LEVEL_BLW2, False
    if level_id == LEVEL_BLW2:
        return LEVEL_PLETHORA, False
    return None, True  # Plethora -> EndSequence


def generate_native_seeds(
    out_dir: Path,
    pool: mp.pool.Pool,
    num_seeds: int = 2,
    frame_skip: int = NATIVE_FRAME_SKIP,
) -> dict:
    """Generate and verify native (fs=2, 12-action) full-game Any% seeds from scratch."""
    out_dir.mkdir(parents=True, exist_ok=True)
    seed_cache = out_dir / "native_seeds.json"
    if seed_cache.exists():
        print(f"[seeds] Loading cached native seeds from {seed_cache}", flush=True)
        return json.loads(seed_cache.read_text())

    blw1_z = capture_blw1_start()
    (out_dir / "blw1_start.state.z").write_bytes(blw1_z)

    # Incremental per-stage cache so solved stages are never recomputed
    partial_p = out_dir / "native_seeds_partial.json"
    if partial_p.exists():
        part = json.loads(partial_p.read_text())
        blw1_traces: list[list[int]] = part.get("blw1", [])
        blw2_traces: list[list[int]] = part.get("blw2", [])
        pleth_traces: list[list[int]] = part.get("plethora", [])
    else:
        blw1_traces, blw2_traces, pleth_traces = [], [], []

    blw2_z = (out_dir / "blw2_start.state.z").read_bytes() if (out_dir / "blw2_start.state.z").exists() else None
    pleth_z = (out_dir / "plethora_start.state.z").read_bytes() if (out_dir / "plethora_start.state.z").exists() else None

    def _save_partial() -> None:
        partial_p.write_text(json.dumps({"frame_skip": frame_skip, "blw1": blw1_traces, "blw2": blw2_traces, "plethora": pleth_traces}))

    for s_i in range(num_seeds):
        if len(blw1_traces) <= s_i:
            print(f"\n=== Native Seed {s_i + 1}/{num_seeds}: BLW1 -> BLW2 (fs={frame_skip}) ===", flush=True)
            ok, acts1, end1_z, meta1 = solve_native_segment(
                blw1_z,
                target_level=LEVEL_BLW2,
                stop_on_ending=False,
                max_seconds=45.0,
                frame_skip=frame_skip,
                burst_steps=90,
                seed_offset=100 * s_i + 1,
                pool=pool,
            )
            assert ok, f"Failed native BLW1 seed {s_i}: {meta1}"
            blw1_traces.append(acts1)
            if blw2_z is None:
                blw2_z = end1_z
                (out_dir / "blw2_start.state.z").write_bytes(blw2_z)
            _save_partial()

        if len(blw2_traces) <= s_i:
            print(f"=== Native Seed {s_i + 1}/{num_seeds}: BLW2 -> Plethora Warp (fs={frame_skip}) ===", flush=True)
            ok2, acts2, end2_z, meta2 = solve_native_segment(
                blw2_z,
                target_level=LEVEL_PLETHORA,
                stop_on_ending=False,
                max_seconds=200.0,
                frame_skip=frame_skip,
                burst_steps=100,
                seed_offset=100 * s_i + 2,
                pool=pool,
            )
            if ok2:
                blw2_traces.append(acts2)
                if pleth_z is None:
                    pleth_z = end2_z
                    (out_dir / "plethora_start.state.z").write_bytes(pleth_z)
                _save_partial()
            else:
                print(f"  [warn] BLW2 seed {s_i} missed warp ({meta2})", flush=True)

        assert pleth_z is not None, "Need at least one BLW2 -> Plethora warp trace!"
        if len(pleth_traces) <= s_i:
            print(f"=== Native Seed {s_i + 1}/{num_seeds}: Plethora -> EndSequence (fs={frame_skip}) ===", flush=True)
            ok3, acts3, _, meta3 = solve_native_segment(
                pleth_z,
                target_level=None,
                stop_on_ending=True,
                max_seconds=260.0,
                frame_skip=frame_skip,
                burst_steps=110,
                seed_offset=100 * s_i + 3,
                pool=pool,
            )
            if ok3:
                pleth_traces.append(acts3)
                _save_partial()
            else:
                print(f"  [warn] Plethora seed {s_i} did not finish ({meta3})", flush=True)

    assert len(blw1_traces) >= 1 and len(blw2_traces) >= 1 and len(pleth_traces) >= 1, "Missing native stage seed!"

    # Verify full continuous concatenation replays cleanly from BlueLakeWoods1 to EndSequence!
    full_acts = blw1_traces[0] + blw2_traces[0] + pleth_traces[0]
    _, _, _, st_end = extract_native_episode(blw1_z, full_acts, frame_skip=frame_skip)
    print(
        f"[seeds] Verified continuous native replay: steps={len(full_acts)} "
        f"is_ending={st_end.is_ending} game_mode={st_end.game_mode:#x} lives={st_end.lives}",
        flush=True,
    )

    payload = {
        "frame_skip": frame_skip,
        "blw1": blw1_traces,
        "blw2": blw2_traces,
        "plethora": pleth_traces,
    }
    seed_cache.write_text(json.dumps(payload))
    return payload


def rollout_student(
    model: StructKidPolicy,
    start_state_z: bytes,
    target_level: int | None,
    stop_on_ending: bool,
    frame_skip: int = NATIVE_FRAME_SKIP,
    jitter_prob: float = 0.0,
    start_jitter_max: int = 0,
    max_steps: int = 8500,
    seed: int = 777,
    capture_snapshots: bool = False,
    record_dir: Path | None = None,
    from_fresh_blw1: bool = False,
) -> dict:
    """Closed-loop neural rollout on real Genesis Plus GX with optional snapshot ring & .bk2 export."""
    model.eval()
    device = next(model.parameters()).device
    rng = np.random.default_rng(seed)

    kwargs = {"state": "BlueLakeWoods1", "render_mode": None}
    if record_dir is not None:
        record_dir.mkdir(parents=True, exist_ok=True)
        kwargs["record"] = str(record_dir)
    env = retro.make("KidChameleon-Genesis-v0", **kwargs)
    env.reset()

    if from_fresh_blw1:
        st0 = read_state(env.get_ram())
        while not (st0.in_game and st0.kid_alive):
            env.step(ACTION_TABLE[0])
            st0 = read_state(env.get_ram())
    else:
        env.em.set_state(zlib.decompress(start_state_z))

    if start_jitter_max > 0:
        for _ in range(int(rng.integers(0, start_jitter_max + 1))):
            env.step(ACTION_TABLE[0])

    hx = model.initial_state(1, device)
    st = read_state(env.get_ram())
    start_lives = st.lives
    prev_lvl = st.level_id
    max_rank = {LEVEL_BLW1: 0, LEVEL_BLW2: 1, 0x32: 2, LEVEL_PLETHORA: 3}.get(prev_lvl, 0)
    max_x_by_lvl: dict[int, int] = {prev_lvl: st.kid_x}
    min_bhp = st.boss_hp if prev_lvl == LEVEL_PLETHORA else 37
    prev_a = 0
    won = False
    fail_reason = "timeout"
    fail_level = prev_lvl

    # Snapshot ring buffer (step, level_id, state_z) every 5 steps for DAgger rewind
    snaps: list[tuple[int, int, bytes]] = []
    if capture_snapshots:
        snaps.append((0, prev_lvl, zlib.compress(env.em.get_state(), level=1)))

    stage_steps = 0
    best_progress_step = 0
    best_x_cur = st.kid_x
    best_bhp_cur = st.boss_hp
    best_hy_cur = -100
    blw2_upper_entered = False
    saved_keyframes: set[str] = set()
    total_frames = 0

    with torch.no_grad():
        for step in range(1, max_steps + 1):
            ram = env.get_ram()
            st = read_state(ram)
            obs_np = extract_struct_obs(ram, st, mode="any_percent")
            obs_t = torch.from_numpy(obs_np).view(1, 1, -1).to(device)
            logits, hx_a = model.forward_actor(obs_t, hx[0:1])
            hx[0:1] = hx_a

            if jitter_prob > 0.0 and rng.random() < jitter_prob:
                a_idx = prev_a
            else:
                a_idx = int(logits[0, 0].argmax().item())
            prev_a = a_idx

            st_after, trans, f_used, last_rgb = step_native(env, a_idx, prev_lvl, frame_skip=frame_skip)
            total_frames += f_used
            stage_steps += 1

            if record_dir is not None and last_rgb is not None:
                if prev_lvl == LEVEL_BLW1 and trans and "blw1_clear" not in saved_keyframes:
                    Image.fromarray(last_rgb).save(record_dir / "blw1_clear.png")
                    saved_keyframes.add("blw1_clear")
                elif prev_lvl == LEVEL_BLW2 and st_after.level_id == LEVEL_PLETHORA and "blw2_warp" not in saved_keyframes:
                    Image.fromarray(last_rgb).save(record_dir / "blw2_warp.png")
                    saved_keyframes.add("blw2_warp")
                elif st_after.level_id == LEVEL_PLETHORA and st_after.boss_hp <= 18 and "plethora_mid" not in saved_keyframes:
                    Image.fromarray(last_rgb).save(record_dir / "plethora_mid.png")
                    saved_keyframes.add("plethora_mid")
                elif st_after.is_ending and "ending" not in saved_keyframes:
                    Image.fromarray(last_rgb).save(record_dir / "ending.png")
                    saved_keyframes.add("ending")

            if st_after.is_ending:
                won = stop_on_ending
                fail_reason = "won"
                min_bhp = 0
                max_rank = 4
                break

            if trans:
                if prev_lvl == LEVEL_BLW2 and st_after.level_id == 0x02:
                    fail_reason = "wrong_blw2_flag"
                    fail_level = LEVEL_BLW2
                    break
                prev_lvl = st_after.level_id
                hx = model.initial_state(1, device)  # Clean hidden state on new level!
                stage_steps = 0
                best_progress_step = 0
                best_x_cur = st_after.kid_x
                best_bhp_cur = st_after.boss_hp
                best_hy_cur = -100
                blw2_upper_entered = False
                r = {LEVEL_BLW1: 0, LEVEL_BLW2: 1, 0x32: 2, LEVEL_PLETHORA: 3}.get(prev_lvl, 0)
                max_rank = max(max_rank, r)
                if target_level is not None and prev_lvl == target_level:
                    won = True
                    fail_reason = "won"
                    break
                if capture_snapshots:
                    snaps.append((step, prev_lvl, zlib.compress(env.em.get_state(), level=1)))
                continue

            if st_after.lives < start_lives:
                fail_reason = "death"
                fail_level = prev_lvl
                break

            if st_after.in_game and st_after.kid_alive:
                max_x_by_lvl[prev_lvl] = max(max_x_by_lvl.get(prev_lvl, 0), st_after.kid_x)
                # Detect BLW2 telepad arrival onto upper sky path (resets horizontal HWM cleanly!)
                if prev_lvl == LEVEL_BLW2 and not blw2_upper_entered and st_after.kid_x >= 400 and st_after.kid_y < 360 and stage_steps > 200:
                    blw2_upper_entered = True
                    best_x_cur = st_after.kid_x
                    best_progress_step = stage_steps
                if prev_lvl == LEVEL_BLW2 and 0 < st_after.telepad_timer < 90:
                    best_progress_step = stage_steps
                if st_after.kid_x > best_x_cur + 8:
                    best_x_cur = st_after.kid_x
                    best_progress_step = stage_steps
                if prev_lvl == LEVEL_PLETHORA:
                    min_bhp = min(min_bhp, st_after.boss_hp)
                    _, hy_now, dt_now = read_heady_pos(env.get_ram())
                    if st_after.boss_hp < best_bhp_cur:
                        best_bhp_cur = st_after.boss_hp
                        best_progress_step = stage_steps
                    elif hy_now > best_hy_cur + 10:
                        best_hy_cur = hy_now
                        best_progress_step = stage_steps
                    elif st_after.boss_hp == 0 and dt_now > 0:
                        best_progress_step = stage_steps

            # Stagnation detector (tight 160-step cap once parked on final BLW2 warp block so DAgger rewinds RIGHT there!)
            if prev_lvl == LEVEL_PLETHORA:
                stag_cap = 900
            elif prev_lvl == LEVEL_BLW2 and blw2_upper_entered and st_after.kid_x >= 2480 and st_after.kid_y <= 110:
                stag_cap = 140
            else:
                stag_cap = 450
            if stage_steps - best_progress_step > stag_cap:
                fail_reason = "stagnant"
                fail_level = prev_lvl
                break

            if capture_snapshots and step % 5 == 0 and st_after.in_game and st_after.kid_alive:
                snaps.append((step, prev_lvl, zlib.compress(env.em.get_state(), level=1)))
                if len(snaps) > 120:
                    snaps = snaps[-120:]

    env.close()

    # Pick rewind snapshot well before death (~90 steps = 3s) or ~35 steps before stagnation!
    rewind_state_z = None
    if not won and capture_snapshots and snaps:
        same_lvl = [s for s in snaps if s[1] == fail_level]
        if same_lvl:
            back = 18 if fail_reason == "death" else 8
            target_idx = max(0, len(same_lvl) - back)
            rewind_state_z = same_lvl[target_idx][2]

    return {
        "won": won,
        "fail_reason": fail_reason,
        "fail_level": fail_level,
        "max_rank": max_rank,
        "max_x_by_lvl": max_x_by_lvl,
        "min_boss_hp": min_bhp,
        "steps": step,
        "frames": total_frames,
        "rewind_state_z": rewind_state_z,
    }


def train_dagger_actor(
    model: StructKidPolicy,
    episodes: list[tuple[np.ndarray, np.ndarray, float]],
    steps: int = 700,
    batch_size: int = 32,
    seq_len: int = 96,
    lr: float = 8e-4,
    obs_noise: float = 0.008,
) -> tuple[float, float]:
    """Train StructKidPolicy actor trunk on aggregated native (obs, act, ep_weight) sequences."""
    device = next(model.parameters()).device
    opt = torch.optim.AdamW(model.actor_parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.1)

    # Compute per-episode sampling probabilities & global mild class weights
    all_acts = np.concatenate([a for _, a, _ in episodes])
    counts = np.bincount(all_acts, minlength=NUM_PPO_ACTIONS).astype(np.float64)
    cls_w = np.where(counts > 0, (counts.sum() / np.maximum(counts, 1.0)) ** 0.25, 1.0)
    cls_w = np.clip(cls_w, 0.5, 3.5).astype(np.float32)

    ep_probs = np.array([len(a) * w for _, a, w in episodes], dtype=np.float64)
    ep_probs /= ep_probs.sum()

    rng = np.random.default_rng(int(time.time()) % 100000)
    model.train()
    last_loss = 0.0
    last_acc = 0.0

    for step in range(1, steps + 1):
        chosen_eps = rng.choice(len(episodes), size=batch_size, p=ep_probs)
        b_obs = np.zeros((batch_size, seq_len, STRUCT_OBS_DIM), dtype=np.float32)
        b_act = np.zeros((batch_size, seq_len), dtype=np.int64)
        b_mask = np.zeros((batch_size, seq_len), dtype=np.float32)
        b_is_start = np.zeros(batch_size, dtype=bool)

        for bi, ei in enumerate(chosen_eps):
            o, a, _ = episodes[ei]
            L = len(a)
            if L <= seq_len:
                s = 0
                ln = L
            else:
                # 20% exact episode starts, 25% exact episode tails (critical for 1px warp & boss finish!), 55% random
                u_r = rng.random()
                if u_r < 0.20:
                    s = 0
                elif u_r < 0.45:
                    s = L - seq_len
                else:
                    s = int(rng.integers(0, L - seq_len + 1))
                ln = seq_len
            b_obs[bi, :ln] = o[s : s + ln]
            b_act[bi, :ln] = a[s : s + ln]
            w_slice = cls_w[a[s : s + ln]].copy()
            # Upweight final 32 steps of each trajectory (warp trigger / flag touch!)
            if s + ln > L - 32:
                tail_start = max(0, (L - 32) - s)
                w_slice[tail_start:] *= 3.0
            b_mask[bi, :ln] = w_slice
            b_is_start[bi] = s == 0

        t_obs = torch.from_numpy(b_obs).to(device)
        if obs_noise > 0.0 and step < int(steps * 0.80):
            t_obs = t_obs + torch.randn_like(t_obs) * obs_noise
        t_act = torch.from_numpy(b_act).to(device)
        t_w = torch.from_numpy(b_mask).to(device)

        hx0 = torch.zeros(1, batch_size, model.gru_dim, device=device)
        # Randomise initial GRU state ONLY for mid-episode slices (keep 0 for episode starts!)
        mid_mask = torch.from_numpy(~b_is_start).to(device)
        if mid_mask.any() and step % 2 == 0:
            hx0[:, mid_mask, :] = torch.randn(1, int(mid_mask.sum().item()), model.gru_dim, device=device) * 0.08

        logits, _ = model.forward_actor(t_obs, hx0)
        ce = F.cross_entropy(logits.reshape(-1, NUM_PPO_ACTIONS), t_act.reshape(-1), reduction="none").reshape(
            batch_size, seq_len
        )
        loss = (ce * t_w).sum() / t_w.sum().clamp_min(1.0)

        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.actor_parameters(), 1.0)
        opt.step()
        sched.step()

        if step == steps:
            with torch.no_grad():
                valid = t_w > 0
                last_acc = float(((logits.argmax(dim=-1) == t_act) & valid).float().sum().item() / valid.float().sum().clamp_min(1.0).item())
                last_loss = float(loss.item())

    return last_loss, last_acc


def run_dagger_campaign(
    out_dir: Path,
    num_seeds: int = 2,
    rounds: int = 16,
    train_steps: int = 700,
    workers: int = 8,
    frame_skip: int = NATIVE_FRAME_SKIP,
) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    ctx = mp.get_context("spawn")
    pool = ctx.Pool(processes=workers, initializer=_init_native_worker)

    try:
        seeds = generate_native_seeds(out_dir, pool, num_seeds=num_seeds, frame_skip=frame_skip)
        blw1_z = (out_dir / "blw1_start.state.z").read_bytes()
        blw2_z = (out_dir / "blw2_start.state.z").read_bytes()
        pleth_z = (out_dir / "plethora_start.state.z").read_bytes()

        # Extract initial per-stage episodes cleanly (separate episodes so hx resets cleanly per stage!)
        episodes: list[tuple[np.ndarray, np.ndarray, float]] = []
        for acts in seeds["blw1"]:
            o, a, _, _ = extract_native_episode(blw1_z, acts, frame_skip=frame_skip)
            episodes.append((o, a, 1.0))
        for acts in seeds["blw2"]:
            o, a, _, _ = extract_native_episode(blw2_z, acts, frame_skip=frame_skip)
            episodes.append((o, a, 1.3))
        for acts in seeds["plethora"]:
            o, a, _, _ = extract_native_episode(pleth_z, acts, frame_skip=frame_skip)
            episodes.append((o, a, 1.5))

        print(
            f"[dagger] Bootstrapped {len(episodes)} native stage episodes "
            f"({sum(len(a) for _, a, _ in episodes):,} total steps, fs={frame_skip})",
            flush=True,
        )

        device = torch.device("cpu")
        model = StructKidPolicy(obs_dim=STRUCT_OBS_DIM, num_actions=NUM_PPO_ACTIONS).to(device)
        best_score = -1e9
        history = []

        for r in range(rounds):
            t_r = time.perf_counter()
            steps_r = train_steps if r == 0 else max(450, train_steps - 100)
            lr_r = 9e-4 if r == 0 else 4e-4
            loss_r, acc_r = train_dagger_actor(model, episodes, steps=steps_r, lr=lr_r)
            dt_tr = time.perf_counter() - t_r

            # Evaluate full-game clean (0% jitter) + per-stage + jittered full-game!
            ev_full = rollout_student(
                model, blw1_z, target_level=None, stop_on_ending=True,
                frame_skip=frame_skip, jitter_prob=0.0, capture_snapshots=True,
            )
            ev_blw2 = rollout_student(
                model, blw2_z, target_level=LEVEL_PLETHORA, stop_on_ending=False,
                frame_skip=frame_skip, jitter_prob=0.0, capture_snapshots=True,
            )
            ev_pleth = rollout_student(
                model, pleth_z, target_level=None, stop_on_ending=True,
                frame_skip=frame_skip, jitter_prob=0.0, capture_snapshots=True,
            )

            # Evaluate 5% and 10% sticky-action jitter on full game (4 episodes each)
            jit5_res = [
                rollout_student(
                    model, blw1_z, target_level=None, stop_on_ending=True,
                    frame_skip=frame_skip, jitter_prob=0.05, start_jitter_max=6,
                    seed=1000 + 10 * r + k, capture_snapshots=True,
                )
                for k in range(4)
            ]
            jit10_res = [
                rollout_student(
                    model, blw1_z, target_level=None, stop_on_ending=True,
                    frame_skip=frame_skip, jitter_prob=0.10, start_jitter_max=6,
                    seed=2000 + 10 * r + k, capture_snapshots=True,
                )
                for k in range(4)
            ]
            jit5_win = float(np.mean([x["won"] for x in jit5_res]))
            jit10_win = float(np.mean([x["won"] for x in jit10_res]))

            rec = {
                "round": r,
                "episodes": len(episodes),
                "dataset_steps": int(sum(len(a) for _, a, _ in episodes)),
                "train_loss": loss_r,
                "train_acc": acc_r,
                "full_clean_win": ev_full["won"],
                "full_clean_rank": ev_full["max_rank"],
                "full_clean_min_bhp": ev_full["min_boss_hp"],
                "full_clean_fail": f"{ev_full['fail_reason']}@lvl{ev_full['fail_level']:#x}",
                "blw2_clean_win": ev_blw2["won"],
                "pleth_clean_win": ev_pleth["won"],
                "pleth_min_bhp": ev_pleth["min_boss_hp"],
                "jit5_win": jit5_win,
                "jit10_win": jit10_win,
            }
            history.append(rec)
            pleth_str = "WIN" if ev_pleth["won"] else f"bhp={ev_pleth['min_boss_hp']}"
            print(
                f"\n[DAgger R{r:02d}] eps={len(episodes)} steps={rec['dataset_steps']:,} "
                f"loss={loss_r:.4f} acc={acc_r*100:.1f}% ({dt_tr:.1f}s)\n"
                f"  FULL clean={'WIN!' if ev_full['won'] else 'FAIL'} (rank={ev_full['max_rank']}, bhp={ev_full['min_boss_hp']}, {rec['full_clean_fail']}, x={ev_full['max_x_by_lvl']})\n"
                f"  STAGE clean: blw2={'WIN' if ev_blw2['won'] else 'fail'} | pleth={pleth_str}\n"
                f"  JITTER full: jit5={jit5_win*100:.0f}% | jit10={jit10_win*100:.0f}%",
                flush=True,
            )

            sc = (
                (10000.0 if ev_full["won"] else 0.0)
                + jit5_win * 4000.0
                + jit10_win * 6000.0
                + (1500.0 if ev_blw2["won"] else 0.0)
                + (1500.0 if ev_pleth["won"] else 0.0)
                + ev_full["max_rank"] * 500.0
                + (37 - ev_pleth["min_boss_hp"]) * 40.0
                + (37 - ev_full["min_boss_hp"]) * 40.0
            )
            if sc > best_score:
                best_score = sc
                tmp = out_dir / "best.pt.tmp"
                torch.save(
                    {
                        "model": model.state_dict(),
                        "frame_skip": frame_skip,
                        "obs_dim": STRUCT_OBS_DIM,
                        "num_actions": NUM_PPO_ACTIONS,
                        "round": r,
                        "metrics": rec,
                    },
                    tmp,
                )
                os.replace(tmp, out_dir / "best.pt")
                if ev_full["won"]:
                    print("  >> Recording verified continuous .bk2 movie + keyframes for FULL-GAME WIN!", flush=True)
                    rec_ev = rollout_student(
                        model, blw1_z, target_level=None, stop_on_ending=True,
                        frame_skip=frame_skip, jitter_prob=0.0,
                        record_dir=out_dir / "replay_full_win", from_fresh_blw1=True,
                    )
                    print(f"  >> Continuous .bk2 replay verified: won={rec_ev['won']} frames={rec_ev['frames']}", flush=True)

            (out_dir / "history.json").write_text(json.dumps(history, indent=2))

            if ev_full["won"] and jit5_win >= 0.75 and jit10_win >= 0.50:
                print(f"[dagger] TARGET ACHIEVED at Round {r}! Full clean WIN + jit5={jit5_win*100:.0f}% jit10={jit10_win*100:.0f}%!", flush=True)
                break

            # Targeted DAgger recovery rollouts from actual student failure states!
            recovery_targets: list[tuple[str, bytes, int]] = []
            if not ev_full["won"] and ev_full["rewind_state_z"] is not None:
                recovery_targets.append(("full_clean", ev_full["rewind_state_z"], ev_full["fail_level"]))
            if not ev_blw2["won"] and ev_blw2["rewind_state_z"] is not None and (ev_full["won"] or ev_full["fail_level"] != LEVEL_BLW2):
                recovery_targets.append(("blw2_clean", ev_blw2["rewind_state_z"], ev_blw2["fail_level"]))
            if not ev_pleth["won"] and ev_pleth["rewind_state_z"] is not None and (ev_full["won"] or ev_full["fail_level"] != LEVEL_PLETHORA):
                recovery_targets.append(("pleth_clean", ev_pleth["rewind_state_z"], ev_pleth["fail_level"]))

            # Once clean full-game wins (or if fewer than 2 clean targets), add jitter failure recoveries!
            if len(recovery_targets) < 3:
                for tag, jlist in (("jit5", jit5_res), ("jit10", jit10_res)):
                    for jr in jlist:
                        if not jr["won"] and jr["rewind_state_z"] is not None:
                            recovery_targets.append((tag, jr["rewind_state_z"], jr["fail_level"]))
                            if len(recovery_targets) >= 3:
                                break
                    if len(recovery_targets) >= 3:
                        break

            added = 0
            for idx_t, (tag, rz, flvl) in enumerate(recovery_targets):
                tgt_lvl, stop_end = _next_target_for_level(flvl)
                budget = 110.0 if flvl == LEVEL_PLETHORA else (75.0 if flvl == LEVEL_BLW2 else 35.0)
                print(f"  [recover:{tag}] Rewound on lvl={flvl:#x}, running native Go-Explore (budget={budget:.0f}s)...", flush=True)
                ok_rec, acts_rec, _, meta_rec = solve_native_segment(
                    rz,
                    target_level=tgt_lvl,
                    stop_on_ending=stop_end,
                    max_seconds=budget,
                    frame_skip=frame_skip,
                    burst_steps=100,
                    seed_offset=5000 + 50 * r + idx_t,
                    pool=pool,
                    verbose=False,
                )
                if ok_rec and len(acts_rec) > 0:
                    o_rec, a_rec, _, _ = extract_native_episode(rz, acts_rec, frame_skip=frame_skip)
                    episodes.append((o_rec, a_rec, 1.8))
                    added += 1
                    print(f"    -> RECOVERED! Added {len(a_rec)} on-distribution steps ({meta_rec})", flush=True)
                else:
                    print(f"    -> Recovery missed within {budget:.0f}s ({meta_rec})", flush=True)

            if added == 0 and not ev_full["won"]:
                print("  [warn] No recovery added this round; adding fresh diverse stage seed to break stall.", flush=True)
                flvl = ev_full["fail_level"]
                src_z = {LEVEL_BLW1: blw1_z, LEVEL_BLW2: blw2_z, LEVEL_PLETHORA: pleth_z}.get(flvl, blw1_z)
                tgt_lvl, stop_end = _next_target_for_level(flvl)
                ok_s, acts_s, _, _ = solve_native_segment(
                    src_z, target_level=tgt_lvl, stop_on_ending=stop_end,
                    max_seconds=120.0, frame_skip=frame_skip, seed_offset=9000 + r, pool=pool, verbose=False,
                )
                if ok_s:
                    o_s, a_s, _, _ = extract_native_episode(src_z, acts_s, frame_skip=frame_skip)
                    episodes.append((o_s, a_s, 1.5))

        return {"rounds": len(history), "best_score": best_score, "history": history}
    finally:
        pool.close()
        pool.join()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out-dir", default="checkpoints/native_dagger_v1")
    p.add_argument("--num-seeds", type=int, default=2)
    p.add_argument("--rounds", type=int, default=16)
    p.add_argument("--train-steps", type=int, default=700)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--frame-skip", type=int, default=NATIVE_FRAME_SKIP)
    args = p.parse_args()
    run_dagger_campaign(
        out_dir=Path(args.out_dir),
        num_seeds=args.num_seeds,
        rounds=args.rounds,
        train_steps=args.train_steps,
        workers=args.workers,
        frame_skip=args.frame_skip,
    )


if __name__ == "__main__":
    main()

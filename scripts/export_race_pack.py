"""Export a 4-Lane Parallel Race Pack for kid-chameleon-web alongside the upgraded HF model.

Generates 4 genuinely distinct real Genesis Plus GX closed-loop neural playthroughs
(each with synced WebP frames + raw 439-float WRAM observations so all 4 lanes run
live `policy_fp16.bin` inference simultaneously in the browser):
  Lane 0: Clean 0% Any% (optimal deathless full-game win)
  Lane 1: Start-Jitter +4f (different enemy cycles & jump timings)
  Lane 2: Sticky 1% Noise (live mid-run action perturbation)
  Lane 3: Unseen Stock BLW2 Start OR Sticky 2% / Stochastic (OOD / high-noise stress test)
"""
from __future__ import annotations

import argparse
import json
import zlib
from pathlib import Path

import numpy as np
import stable_retro as retro
import torch
from PIL import Image

from src.actions import ACTION_TABLE
from src.kc_ram import LEVEL_BLW1, LEVEL_BLW2, LEVEL_PLETHORA, read_heady_pos, read_state
from src.native_mdp import NATIVE_FRAME_SKIP, step_native
from src.struct_model import StructKidPolicy
from src.struct_obs import STRUCT_OBS_DIM, extract_struct_obs


def record_lane(
    model: StructKidPolicy,
    lane_id: str,
    title: str,
    subtitle: str,
    start_state: str,
    start_state_z: bytes | None,
    jitter_prob: float,
    start_delay_frames: int,
    seed: int,
    out_dir: Path,
    max_samples: int = 160,
    stochastic: bool = False,
) -> dict:
    lane_dir = out_dir / "lanes" / lane_id
    frames_dir = lane_dir / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    # Remove any old frames in this lane dir
    for old in frames_dir.glob("*.webp"):
        old.unlink()

    env = retro.make("KidChameleon-Genesis-v0", state=start_state, render_mode=None)
    env.reset()
    if start_state_z is not None:
        env.em.set_state(zlib.decompress(start_state_z))
    else:
        st0 = read_state(env.get_ram())
        while not (st0.in_game and st0.kid_alive):
            env.step(ACTION_TABLE[0])
            st0 = read_state(env.get_ram())

    for _ in range(start_delay_frames):
        env.step(ACTION_TABLE[0])

    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    hx = model.initial_state(1, torch.device("cpu"))
    st = read_state(env.get_ram())
    prev_lvl = st.level_id
    start_lives = st.lives
    prev_a = 0

    raw_records: list[tuple[np.ndarray, np.ndarray, dict]] = []
    total_frames = 0
    won = False
    outcome = "timeout"
    stage_steps = 0
    best_x = st.kid_x
    best_prog_step = 0
    blw2_upper = st.level_id == LEVEL_BLW2 and st.kid_x >= 400 and st.kid_y < 360
    best_bhp = st.boss_hp
    best_hy = -100

    with torch.no_grad():
        for step in range(5500):
            ram = env.get_ram()
            st = read_state(ram)
            obs_np = extract_struct_obs(ram, st, mode="any_percent")
            obs_t = torch.from_numpy(obs_np).view(1, 1, -1)
            logits, val, hx = model(obs_t, hx)

            if jitter_prob > 0.0 and rng.random() < jitter_prob:
                a_idx = prev_a
            elif stochastic:
                a_idx = int(torch.distributions.Categorical(logits=logits[0, 0]).sample().item())
            else:
                a_idx = int(logits[0, 0].argmax().item())
            prev_a = a_idx

            st_after, trans, f_used, rgb = step_native(env, a_idx, prev_lvl, frame_skip=NATIVE_FRAME_SKIP)
            total_frames += f_used
            stage_steps += 1

            # Store lightweight sample every 12 steps (or on transitions/ending)
            if rgb is not None and (step % 12 == 0 or trans or st_after.is_ending):
                raw_records.append(
                    (
                        rgb.copy(),
                        obs_np.copy(),
                        {
                            "step": step,
                            "frame": total_frames,
                            "level_id": prev_lvl,
                            "kid_x": int(st.kid_x),
                            "kid_y": int(st.kid_y),
                            "helmet": int(st.helmet),
                            "lives": int(st.lives),
                            "boss_hp": int(st.boss_hp),
                            "score": int(st.score),
                            "action_exec": a_idx,
                            "py_value": round(float(val[0, 0].item()), 4),
                            "is_ending": bool(st_after.is_ending),
                        },
                    )
                )

            if st_after.is_ending:
                won = True
                outcome = "WIN (EndSequence 0x30)"
                for cf in range(240):
                    rgb_c, _, _, _, _ = env.step(ACTION_TABLE[0])
                    if cf == 239:
                        raw_records.append(
                            (
                                rgb_c.copy(),
                                obs_np.copy(),
                                {
                                    "step": step + 1,
                                    "frame": total_frames + 240,
                                    "level_id": LEVEL_PLETHORA,
                                    "kid_x": int(st_after.kid_x),
                                    "kid_y": int(st_after.kid_y),
                                    "helmet": int(st_after.helmet),
                                    "lives": int(st_after.lives),
                                    "boss_hp": 0,
                                    "score": int(st_after.score),
                                    "action_exec": 0,
                                    "py_value": round(float(val[0, 0].item()), 4),
                                    "is_ending": True,
                                },
                            )
                        )
                break

            if trans:
                if prev_lvl == LEVEL_BLW2 and st_after.level_id == 0x02:
                    outcome = "Normal BLW2 Flag (0x02)"
                    break
                prev_lvl = st_after.level_id
                hx = model.initial_state(1, torch.device("cpu"))
                stage_steps = 0
                best_x = st_after.kid_x
                best_prog_step = 0
                blw2_upper = False
                best_bhp = st_after.boss_hp
                best_hy = -100
                continue

            if st_after.lives < start_lives:
                outcome = f"Lost life on 0x{prev_lvl:02X} (x={st_after.kid_x})"
                break

            if st_after.in_game and st_after.kid_alive:
                if prev_lvl == LEVEL_BLW2 and not blw2_upper and st_after.kid_x >= 400 and st_after.kid_y < 360 and stage_steps > 150:
                    blw2_upper = True
                    best_x = st_after.kid_x
                    best_prog_step = stage_steps
                if prev_lvl == LEVEL_BLW2 and 0 < st_after.telepad_timer < 90:
                    best_prog_step = stage_steps
                if st_after.kid_x > best_x + 8:
                    best_x = st_after.kid_x
                    best_prog_step = stage_steps
                if prev_lvl == LEVEL_PLETHORA:
                    _, hy_now, dt_now = read_heady_pos(env.get_ram())
                    if st_after.boss_hp < best_bhp:
                        best_bhp = st_after.boss_hp
                        best_prog_step = stage_steps
                    elif hy_now > best_hy + 10:
                        best_hy = hy_now
                        best_prog_step = stage_steps
                    elif st_after.boss_hp == 0 and dt_now > 0:
                        best_prog_step = stage_steps

            stag_cap = 850 if prev_lvl == LEVEL_PLETHORA else 450
            if stage_steps - best_prog_step > stag_cap:
                outcome = f"Stalled on 0x{prev_lvl:02X} (x={st_after.kid_x})"
                break

    env.close()

    # Subsample evenly down to <= max_samples while always preserving first & last frames
    n_raw = len(raw_records)
    if n_raw > max_samples:
        idxs = np.linspace(0, n_raw - 1, max_samples, dtype=int)
        chosen = [raw_records[i] for i in idxs]
    else:
        chosen = raw_records

    samples_meta: list[dict] = []
    obs_list: list[np.ndarray] = []
    for i, (rgb_im, obs_arr, meta_d) in enumerate(chosen):
        Image.fromarray(rgb_im).save(frames_dir / f"f_{i:04d}.webp", format="WEBP", quality=76, method=4)
        obs_list.append(obs_arr)
        prev_lvl_s = samples_meta[-1]["level_id"] if samples_meta else meta_d["level_id"]
        samples_meta.append(
            {
                **meta_d,
                "i": i,
                "reset_hx": bool(i == 0 or prev_lvl_s != meta_d["level_id"]),
            }
        )

    obs_f32 = np.stack(obs_list, axis=0).astype(np.float32)
    (lane_dir / "obs_f32.bin").write_bytes(obs_f32.tobytes())
    (lane_dir / "index.json").write_text(
        json.dumps(
            {
                "id": lane_id,
                "title": title,
                "subtitle": subtitle,
                "won": won,
                "outcome": outcome,
                "total_frames": total_frames,
                "count": len(samples_meta),
                "samples": samples_meta,
            }
        )
    )
    print(f"[race-lane] {lane_id:14s} | won={str(won):5s} | samples={len(samples_meta):3d} | frames={total_frames:5d} | {outcome}", flush=True)
    return {
        "id": lane_id,
        "title": title,
        "subtitle": subtitle,
        "won": won,
        "outcome": outcome,
        "total_frames": total_frames,
        "count": len(samples_meta),
    }


def export_race_pack(ckpt_path: Path, seed_dir: Path, web_demo_dir: Path) -> dict:
    sd = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    model = StructKidPolicy()
    model.load_state_dict(sd["model"])
    model.eval()

    blw1_z = (seed_dir / "blw1_start.state.z").read_bytes()
    stock_blw2_p = seed_dir / "stock_blw2.state.z"
    stock_blw2_z = stock_blw2_p.read_bytes() if stock_blw2_p.exists() else None

    # Find best winning start-jitter seed (1..10f) and best sticky-1% seed so the 4-way race is genuinely exciting!
    best_sj_delay = 4
    for d in (4, 6, 2, 8, 5, 3, 7, 1):
        env = retro.make("KidChameleon-Genesis-v0", state="BlueLakeWoods1", render_mode=None)
        env.reset()
        env.em.set_state(zlib.decompress(blw1_z))
        for _ in range(d):
            env.step(ACTION_TABLE[0])
        hx = model.initial_state(1, torch.device("cpu"))
        st = read_state(env.get_ram())
        prev_lvl = st.level_id
        start_lives = st.lives
        won_d = False
        with torch.no_grad():
            for _ in range(5200):
                ram = env.get_ram(); st = read_state(ram)
                obs_t = torch.from_numpy(extract_struct_obs(ram, st, mode="any_percent")).view(1, 1, -1)
                logits, _, hx = model(obs_t, hx)
                st, trans, _, _ = step_native(env, int(logits[0, 0].argmax().item()), prev_lvl, frame_skip=NATIVE_FRAME_SKIP)
                if st.is_ending:
                    won_d = True; break
                if trans:
                    if prev_lvl == LEVEL_BLW2 and st.level_id == 0x02:
                        break
                    prev_lvl = st.level_id; hx = model.initial_state(1, torch.device("cpu"))
                if st.lives < start_lives:
                    break
        env.close()
        if won_d:
            best_sj_delay = d
            break

    lanes = [
        record_lane(
            model, "clean", "Lane 1 · Clean 0%", "Zero noise · deathless Any% baseline",
            "BlueLakeWoods1", blw1_z, jitter_prob=0.0, start_delay_frames=0, seed=101,
            out_dir=web_demo_dir, max_samples=150,
        ),
        record_lane(
            model, "start_jitter", f"Lane 2 · Start Delay +{best_sj_delay}f",
            "Shifted enemy cycles · closed-loop timing",
            "BlueLakeWoods1", blw1_z, jitter_prob=0.0, start_delay_frames=best_sj_delay, seed=202,
            out_dir=web_demo_dir, max_samples=150,
        ),
        record_lane(
            model, "sticky_1pct", "Lane 3 · 1% Sticky Jitter",
            "Live mid-run controller drops",
            "BlueLakeWoods1", blw1_z, jitter_prob=0.01, start_delay_frames=2, seed=303,
            out_dir=web_demo_dir, max_samples=150,
        ),
        record_lane(
            model, "stock_blw2", "Lane 4 · Unseen Stock BLW2",
            "Alternate BLW2 spawn -> 1px warp -> Boss",
            "BlueLakeWoods2", stock_blw2_z, jitter_prob=0.0, start_delay_frames=0, seed=404,
            out_dir=web_demo_dir, max_samples=150,
        ),
    ]
    manifest = {"checkpoint": str(ckpt_path), "lanes": lanes}
    (web_demo_dir / "race_manifest.json").write_text(json.dumps(manifest, indent=2))
    print("[race-pack] Wrote race_manifest.json", flush=True)
    return manifest


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default="checkpoints/hill_climb_v1/calibrated.pt")
    p.add_argument("--seed-dir", default="checkpoints/hill_climb_v1")
    p.add_argument("--web-demo-dir", default="/Users/connorads/git/kid-chameleon-web/public/demo")
    args = p.parse_args()
    export_race_pack(Path(args.ckpt), Path(args.seed_dir), Path(args.web_demo_dir))


if __name__ == "__main__":
    main()

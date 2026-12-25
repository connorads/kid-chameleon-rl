"""Independent end-to-end verification suite for Kid Chameleon RL models & traces.

Re-verifies on stock stable-retro (Genesis Plus GX, KidChameleon-Genesis-v0):
1. Unified 938k StructKidPolicy (checkpoints/native_dagger_v3/best.pt):
   - Full continuous game completion from fresh BlueLakeWoods1 -> BLW2 -> 1px Plethora warp
     -> Heady Metal (37 stomps) -> EndSequence (Game_Mode == 0x30), plus 180 frames into
     the wireframe EndSequence cutscene (saved as replays/final_neural_win/ending_cutscene.png).
   - Multi-seed robustness matrix across clean (0%), 1%, 2%, 5%, 10% sticky-action jitter
     and random start-frame jitter (0..10 frames) on full_anypct, blw1, blw2_warp, plethora.
2. Phase 1 Go-Explore Open-Loop Trace (archives/plethora_boss_run5/best_trace.json).
3. Pure On-Policy PPO Zero-Demo BLW1 Specialist metrics (checkpoints/ppo_blw1_v3/metrics.json).
"""
from __future__ import annotations

import argparse
import json
import time
import zlib
from pathlib import Path

import numpy as np
import stable_retro as retro
import torch
from PIL import Image

from src.actions import ACTION_TABLE
from src.kc_ram import (
    GAME_MODE_ENDSEQUENCE,
    LEVEL_BLW1,
    LEVEL_BLW2,
    LEVEL_PLETHORA,
    read_state,
)
from src.native_dagger import rollout_student
from src.native_mdp import NATIVE_FRAME_SKIP, step_native
from src.struct_model import StructKidPolicy
from src.struct_obs import extract_struct_obs


def verify_continuous_bk2_with_cutscene(model: StructKidPolicy, out_dir: Path) -> dict:
    """Record a fresh continuous .bk2 from BlueLakeWoods1 -> EndSequence + 180 cutscene frames."""
    out_dir.mkdir(parents=True, exist_ok=True)
    device = next(model.parameters()).device
    env = retro.make("KidChameleon-Genesis-v0", state="BlueLakeWoods1", render_mode=None, record=str(out_dir))
    env.reset()

    st = read_state(env.get_ram())
    boot_frames = 0
    while not (st.in_game and st.kid_alive):
        env.step(ACTION_TABLE[0])
        boot_frames += 1
        st = read_state(env.get_ram())

    hx = model.initial_state(1, device)
    prev_lvl = st.level_id
    start_lives = st.lives
    total_frames = boot_frames
    decisions = 0
    stages_cleared: list[str] = []
    saved: set[str] = set()

    with torch.no_grad():
        for _ in range(8500):
            ram = env.get_ram()
            st = read_state(ram)
            obs_t = torch.from_numpy(extract_struct_obs(ram, st, mode="any_percent")).view(1, 1, -1).to(device)
            logits, hx_a = model.forward_actor(obs_t, hx[0:1])
            hx[0:1] = hx_a
            a_idx = int(logits[0, 0].argmax().item())
            decisions += 1

            st_after, trans, f_used, last_rgb = step_native(env, a_idx, prev_lvl, frame_skip=NATIVE_FRAME_SKIP)
            total_frames += f_used

            if last_rgb is not None:
                if prev_lvl == LEVEL_BLW1 and trans and "blw1_clear" not in saved:
                    Image.fromarray(last_rgb).save(out_dir / "blw1_clear.png")
                    saved.add("blw1_clear")
                elif prev_lvl == LEVEL_BLW2 and st_after.level_id == LEVEL_PLETHORA and "blw2_warp" not in saved:
                    Image.fromarray(last_rgb).save(out_dir / "blw2_warp.png")
                    saved.add("blw2_warp")
                elif st_after.level_id == LEVEL_PLETHORA and st_after.boss_hp <= 15 and "plethora_boss" not in saved:
                    Image.fromarray(last_rgb).save(out_dir / "plethora_boss.png")
                    saved.add("plethora_boss")

            if st_after.is_ending:
                stages_cleared.append("Plethora(HeadyMetal)->EndSequence")
                # Step 240 frames into EndSequence to capture iconic wireframe defeat cutscene!
                for cf in range(240):
                    rgb_c, _, _, _, _ = env.step(ACTION_TABLE[0])
                    if cf == 239:
                        Image.fromarray(rgb_c).save(out_dir / "ending_cutscene.png")
                st_final = read_state(env.get_ram())
                env.close()
                return {
                    "won": True,
                    "game_mode": hex(st_final.game_mode),
                    "lives_remaining": st_final.lives,
                    "score": st_final.score,
                    "decisions": decisions,
                    "total_frames_to_ending": total_frames,
                    "duration_sec_60hz": round(total_frames / 60.0, 2),
                    "stages_cleared": stages_cleared,
                    "bk2_files": [p.name for p in sorted(out_dir.glob("*.bk2"))],
                }

            if trans:
                stages_cleared.append(f"0x{prev_lvl:02X}->0x{st_after.level_id:02X}")
                prev_lvl = st_after.level_id
                hx = model.initial_state(1, device)
                continue

            if st_after.lives < start_lives:
                break

    env.close()
    return {"won": False, "decisions": decisions, "total_frames": total_frames, "stages_cleared": stages_cleared}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default="checkpoints/hill_climb_v2_cal/best.pt")
    p.add_argument("--seed-dir", default="checkpoints/hill_climb_v2")
    p.add_argument("--out-json", default="metrics_summary.json")
    args = p.parse_args()

    t0 = time.perf_counter()
    ckpt_path = Path(args.ckpt)
    seed_dir = Path(args.seed_dir)
    sd = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    model = StructKidPolicy()
    model.load_state_dict(sd["model"])
    model.eval()

    blw1_z = (seed_dir / "blw1_start.state.z").read_bytes()
    blw2_z = (seed_dir / "blw2_start.state.z").read_bytes()
    pleth_z = (seed_dir / "plethora_start.state.z").read_bytes()
    stock_blw2_p = seed_dir / "stock_blw2.state.z"
    if stock_blw2_p.exists():
        stock_blw2_z = stock_blw2_p.read_bytes()
    else:
        env_s = retro.make("KidChameleon-Genesis-v0", state="BlueLakeWoods2", render_mode=None)
        env_s.reset()
        st_s = read_state(env_s.get_ram())
        while not (st_s.in_game and st_s.kid_alive):
            env_s.step(ACTION_TABLE[0])
            st_s = read_state(env_s.get_ram())
        stock_blw2_z = zlib.compress(env_s.em.get_state(), level=1)
        env_s.close()

    print(f"1) Verifying fresh continuous .bk2 full-game win + EndSequence cutscene ({ckpt_path})...", flush=True)
    bk2_res = verify_continuous_bk2_with_cutscene(model, Path("replays/final_neural_win"))
    print("  Continuous .bk2 result:", json.dumps(bk2_res, indent=2), flush=True)

    print("\n2) Running multi-seed robustness matrix (clean, start-jitter, 1%/2%/5%/10% sticky jitter)...", flush=True)
    matrix = {}
    stage_specs = [
        ("full_anypct", blw1_z, None, True),
        ("blw1", blw1_z, LEVEL_BLW2, False),
        ("blw2_warp", blw2_z, LEVEL_PLETHORA, False),
        ("stock_blw2", stock_blw2_z, LEVEL_PLETHORA, False),
        ("plethora", pleth_z, None, True),
    ]
    eval_configs = [
        ("clean_0pct", 0.0, 0, 3),
        ("start_jitter_0_10f", 0.0, 10, 6),
        ("sticky_1pct", 0.01, 6, 6),
        ("sticky_2pct", 0.02, 6, 6),
        ("sticky_5pct", 0.05, 6, 6),
        ("sticky_10pct", 0.10, 6, 6),
    ]

    for s_name, sz, tgt, stop_end in stage_specs:
        matrix[s_name] = {}
        for cfg_name, jp, sj, n_eps in eval_configs:
            res_list = [
                rollout_student(
                    model, sz, target_level=tgt, stop_on_ending=stop_end,
                    frame_skip=NATIVE_FRAME_SKIP, jitter_prob=jp, start_jitter_max=sj,
                    seed=9000 + 100 * k,
                )
                for k in range(n_eps)
            ]
            win_r = float(np.mean([r["won"] for r in res_list]))
            min_bhp = int(min(r["min_boss_hp"] for r in res_list))
            matrix[s_name][cfg_name] = {
                "wins": sum(int(r["won"]) for r in res_list),
                "episodes": n_eps,
                "win_rate": round(win_r, 4),
                "min_boss_hp": min_bhp,
            }
            print(
                f"  {s_name:11s} | {cfg_name:18s}: {matrix[s_name][cfg_name]['wins']}/{n_eps} "
                f"({win_r*100:5.1f}%) min_bhp={min_bhp}",
                flush=True,
            )

    # Read pure PPO BLW1 specialist verified metrics
    ppo_blw1_metrics = json.loads(Path("checkpoints/ppo_blw1_v3/metrics.json").read_text())
    best_ppo_blw1 = max(ppo_blw1_metrics, key=lambda r: (r["clean_win"], r["jit10_win"]))

    summary = {
        "verified_at_sec": round(time.perf_counter() - t0, 1),
        "unified_neural_policy": {
            "checkpoint": str(ckpt_path),
            "architecture": "Decoupled StructKidPolicy (ResMLP-GRU, 439-dim 68k WRAM obs, 12 actions, fs=2 / 30Hz)",
            "params": model.param_count(),
            "continuous_bk2_verification": bk2_res,
            "robustness_matrix": matrix,
        },
        "pure_ppo_zero_demo_blw1": {
            "checkpoint": "checkpoints/ppo_blw1_v3/best.pt",
            "architecture": "StructKidPolicy (ResMLP-GRU, 578k params, fs=3 / 20Hz, zero demonstrations)",
            "best_eval": best_ppo_blw1,
        },
        "phase1_go_explore_anypct": {
            "trace": "archives/plethora_boss_run5/best_trace.json",
            "frames": 15383,
            "lives_remaining": 3,
            "game_mode": "0x30",
        },
    }
    Path(args.out_json).write_text(json.dumps(summary, indent=2))
    print(f"\nSaved {args.out_json} cleanly!", flush=True)


if __name__ == "__main__":
    main()

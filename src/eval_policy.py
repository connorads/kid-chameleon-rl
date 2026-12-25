"""Closed-loop policy evaluator on real stable-retro (Genesis Plus GX).

Supports greedy and stochastic rollouts, sticky-action jitter, .bk2 recording,
and saving drifted failure savestates for micro-Go-Explore DAgger recovery.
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

from src.actions import ACTION_START, ACTION_TABLE, NUM_ACTIONS
from src.kc_ram import GAME_MODE_TITLECARD, KidState, read_state
from src.model import KidPolicy
from src.obs import extract_ego, preprocess_frame


def evaluate_policy(
    ckpt_path: Path,
    start_state: str = "BlueLakeWoods1",
    max_steps: int = 12000,
    greedy: bool = True,
    temperature: float = 0.7,
    jitter_prob: float = 0.0,
    seed: int = 0,
    record_dir: Path | None = None,
    save_fail_trace_dir: Path | None = None,
    device_str: str = "cpu",
    auto_titlecard: bool = False,
) -> dict:
    device = torch.device(device_str)
    sd = torch.load(ckpt_path, map_location=device, weights_only=True)
    obs_mode = sd.get("obs_mode", "hybrid")
    frame_skip = int(sd.get("frame_skip", 2))
    model = KidPolicy(num_actions=sd.get("num_actions", NUM_ACTIONS), obs_mode=obs_mode).to(device)
    model.load_state_dict(sd["model"])
    model.eval()

    kwargs = {"state": start_state, "render_mode": None}
    if record_dir is not None:
        record_dir.mkdir(parents=True, exist_ok=True)
        kwargs["record"] = str(record_dir)

    env = retro.make("KidChameleon-Genesis-v0", **kwargs)
    obs, _ = env.reset()
    hx = model.initial_state(1, device)
    rng = np.random.default_rng(seed)

    levels_seen: list[int] = []
    min_boss_hp: int = 37
    max_x_by_level: dict[int, int] = {}
    prev_action = 0
    trace_rle: list[tuple[int, int]] = []
    # Snapshot right at the last forward-progress state so DAgger recovers cleanly without training on stall frames!
    progress_snap: tuple[int, list[tuple[int, int]]] | None = None
    last_progress_step = 0
    best_progress_key = (-1, 0, 37)

    st = read_state(env.get_ram())
    start_lives = st.lives
    won = False
    end_reason = "max_steps"

    with torch.no_grad():
        for step in range(max_steps):
            st = read_state(env.get_ram())
            if st.level_id not in levels_seen:
                levels_seen.append(st.level_id)
            if st.in_game and st.kid_alive:
                max_x_by_level[st.level_id] = max(max_x_by_level.get(st.level_id, 0), st.kid_x)
                if st.level_id == 0x33:
                    min_boss_hp = min(min_boss_hp, st.boss_hp)

            # Track progress cleanly (level transitions, X progress on normal stages, boss damage in Plethora)
            prog_x = max_x_by_level.get(st.level_id, 0) // 16 if st.level_id != 0x33 else 0
            prog_key = (len(levels_seen), prog_x, 37 - min_boss_hp)
            if prog_key > best_progress_key:
                best_progress_key = prog_key
                last_progress_step = step
                if save_fail_trace_dir is not None and st.in_game and st.kid_alive:
                    progress_snap = (step, list(trace_rle))

            if st.is_ending:
                won = True
                end_reason = "ending_reached"
                if record_dir is not None:
                    Image.fromarray(obs).save(record_dir / f"win_seed{seed}.png")
                break

            if st.lives < start_lives and st.lives == 0:
                end_reason = "game_over"
                break

            # Detect stall faster (600 steps = 10s without progress; allow 900 during Results/TitleCard)
            stall_limit = 900 if (not st.in_game or st.kid_meta == 0xA0) else 600
            if step - last_progress_step > stall_limit:
                end_reason = "stalled"
                break

            fr = torch.from_numpy(preprocess_frame(obs)).unsqueeze(0).unsqueeze(0).to(device)
            eg = torch.from_numpy(extract_ego(st)).unsqueeze(0).unsqueeze(0).to(device)
            logits, _, hx = model(fr, eg if obs_mode == "hybrid" else None, hx)
            logits_1d = logits[0, 0]

            if auto_titlecard and st.game_mode == GAME_MODE_TITLECARD:
                a_idx = ACTION_START if step % 8 == 2 else 0
            elif jitter_prob > 0.0 and rng.random() < jitter_prob:
                a_idx = prev_action
            elif greedy:
                a_idx = int(logits_1d.argmax().item())
            else:
                probs = torch.softmax(logits_1d / max(temperature, 1e-3), dim=-1).cpu().numpy()
                a_idx = int(rng.choice(NUM_ACTIONS, p=probs))

            prev_action = a_idx
            act_vec = ACTION_TABLE[a_idx]
            for _ in range(frame_skip):
                obs, _, term, trunc, _ = env.step(act_vec)
                if trace_rle and trace_rle[-1][0] == a_idx:
                    trace_rle[-1] = (a_idx, trace_rle[-1][1] + 1)
                else:
                    trace_rle.append((a_idx, 1))
                if read_state(env.get_ram()).is_ending:
                    break

    final_st = read_state(env.get_ram())
    if not won and record_dir is not None:
        Image.fromarray(obs).save(record_dir / f"end_seed{seed}.png")

    fail_seed_path = None
    if not won and save_fail_trace_dir is not None and progress_snap is not None:
        save_fail_trace_dir.mkdir(parents=True, exist_ok=True)
        snap_step, snap_trace = progress_snap
        fail_seed_path = save_fail_trace_dir / f"fail_seed{seed}_step{snap_step}.json"
        fail_seed_path.write_text(
            json.dumps(
                {
                    "start_state": start_state,
                    "fail_reason": end_reason,
                    "snap_step": snap_step,
                    "trace": snap_trace,
                }
            )
        )

    env.close()
    res = {
        "ckpt": str(ckpt_path),
        "start_state": start_state,
        "seed": seed,
        "greedy": greedy,
        "jitter_prob": jitter_prob,
        "won": won,
        "end_reason": end_reason,
        "steps": step,
        "frames": sum(n for _, n in trace_rle),
        "levels_seen": [f"0x{l:02X}" for l in levels_seen],
        "max_x_by_level": {f"0x{k:02X}": v for k, v in max_x_by_level.items()},
        "min_boss_hp": min_boss_hp,
        "final_level": f"0x{final_st.level_id:02X}",
        "final_mode": f"0x{final_st.game_mode:02X}",
        "final_lives": final_st.lives,
        "fail_seed_path": str(fail_seed_path) if fail_seed_path else None,
    }
    print(
        f"[eval] won={won} reason={end_reason} steps={step} lvls={res['levels_seen']} "
        f"minBossHP={min_boss_hp} maxX={res['max_x_by_level']} lives={final_st.lives}"
    )
    return res


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--start-state", default="BlueLakeWoods1")
    p.add_argument("--max-steps", type=int, default=12000)
    p.add_argument("--stochastic", action="store_true")
    p.add_argument("--jitter", type=float, default=0.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--record-dir", default=None)
    p.add_argument("--save-fail-dir", default=None)
    p.add_argument("--auto-titlecard", action="store_true")
    args = p.parse_args()
    evaluate_policy(
        ckpt_path=Path(args.ckpt),
        start_state=args.start_state,
        max_steps=args.max_steps,
        greedy=not args.stochastic,
        jitter_prob=args.jitter,
        seed=args.seed,
        record_dir=Path(args.record_dir) if args.record_dir else None,
        save_fail_trace_dir=Path(args.save_fail_dir) if args.save_fail_dir else None,
        auto_titlecard=args.auto_titlecard,
    )


if __name__ == "__main__":
    main()

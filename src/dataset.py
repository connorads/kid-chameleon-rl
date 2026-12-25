"""Build 30 Hz (frameskip=2) trajectory datasets from Go-Explore traces + recovery rollouts."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import stable_retro as retro

from src.actions import ACTION_TABLE
from src.kc_ram import read_state
from src.obs import EGO_DIM, OBS_H, OBS_W, extract_ego, preprocess_frame


def expand_rle(trace: list[list[int] | tuple[int, int]]) -> list[int]:
    out: list[int] = []
    for a, n in trace:
        out.extend([int(a)] * int(n))
    return out


def record_trace_dataset(
    trace_paths: list[Path],
    out_npz: Path,
    frame_skip: int = 2,
    verify_replay: bool = True,
) -> dict:
    """Replay traces on real Genesis Plus GX and pack (frames, egos, actions, ep_ends)."""
    all_frames: list[np.ndarray] = []
    all_egos: list[np.ndarray] = []
    all_actions: list[int] = []
    ep_starts: list[int] = []
    ep_lengths: list[int] = []
    ep_meta: list[dict] = []

    for tp in trace_paths:
        d = json.loads(tp.read_text())
        start_state = d["start_state"]
        flat_actions = expand_rle(d["trace"])
        record_from = int(d.get("record_from_frame", 0))

        env = retro.make("KidChameleon-Genesis-v0", state=start_state, render_mode=None)
        obs, _ = env.reset()
        ep_starts.append(len(all_actions))
        step_count = 0

        # Step at exact `frame_skip` cadence; replay prefix silently if record_from > 0
        n_frames = len(flat_actions)
        for i in range(0, n_frames, frame_skip):
            window = flat_actions[i : min(i + frame_skip, n_frames)]
            if i >= record_from:
                st = read_state(env.get_ram())
                a_idx = window[0]
                if len(window) > 1 and window[0] == 0 and window[1] != 0:
                    a_idx = window[1]

                all_frames.append(preprocess_frame(obs))
                all_egos.append(extract_ego(st))
                all_actions.append(a_idx)
                step_count += 1

            # Step the real emulator with the EXACT original per-frame trace so state stays bit-exact
            for orig_a in window:
                obs, _, _, _, _ = env.step(ACTION_TABLE[orig_a])

        final_st = read_state(env.get_ram())
        env.close()

        ep_lengths.append(step_count)
        ep_meta.append(
            {
                "path": str(tp),
                "start_state": start_state,
                "steps": step_count,
                "final_level": f"0x{final_st.level_id:02X}",
                "final_mode": f"0x{final_st.game_mode:02X}",
                "boss_hp": final_st.boss_hp,
                "is_ending": final_st.is_ending,
            }
        )
        print(
            f"[dataset] {tp.name}: {step_count} steps (fs={frame_skip}) -> "
            f"lvl=0x{final_st.level_id:02X} mode=0x{final_st.game_mode:02X} "
            f"bossHP={final_st.boss_hp} ending={final_st.is_ending}"
        )

    frames_arr = np.stack(all_frames, axis=0)  # (N, 3, 84, 84) uint8
    egos_arr = np.stack(all_egos, axis=0)      # (N, 18) float32
    actions_arr = np.asarray(all_actions, dtype=np.int64)
    ep_starts_arr = np.asarray(ep_starts, dtype=np.int64)
    ep_lengths_arr = np.asarray(ep_lengths, dtype=np.int64)

    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_npz,
        frames=frames_arr,
        egos=egos_arr,
        actions=actions_arr,
        ep_starts=ep_starts_arr,
        ep_lengths=ep_lengths_arr,
        frame_skip=np.int64(frame_skip),
    )
    info = {
        "out_npz": str(out_npz),
        "total_steps": int(len(actions_arr)),
        "size_mb": out_npz.stat().st_size / (1024 * 1024),
        "episodes": ep_meta,
    }
    print(f"[dataset] Saved {out_npz} ({info['total_steps']} steps, {info['size_mb']:.2f} MiB)")
    return info


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--traces", nargs="+", required=True)
    p.add_argument("--out", default="datasets/bc_dataset.npz")
    p.add_argument("--frame-skip", type=int, default=2)
    args = p.parse_args()
    record_trace_dataset([Path(t) for t in args.traces], Path(args.out), frame_skip=args.frame_skip)


if __name__ == "__main__":
    main()

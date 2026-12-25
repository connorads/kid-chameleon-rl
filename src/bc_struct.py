"""Ultra-fast Structured-State BC warm-starter for StructKidPolicy (~578k ResMLP-GRU).

Replays Go-Explore winning traces through real Genesis Plus GX, extracts 439-float
ego-centric 68k WRAM observations at `frame_skip=3` (20 Hz), maps actions onto the
12-action PPO space, and trains StructKidPolicy via weighted BPTT in ~20 seconds
on Apple M5 CPU so on-policy Moving-KL PPO starts right inside the winning basin.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import stable_retro as retro
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.actions import ACTION_NAMES, ACTION_TABLE
from src.kc_ram import LEVEL_BLW1, LEVEL_BLW2, LEVEL_PLETHORA, read_state
from src.struct_model import StructKidPolicy
from src.struct_obs import NUM_PPO_ACTIONS, PPO_ACTION_INDICES, STRUCT_OBS_DIM, extract_struct_obs

# Map every one of the 22 Go-Explore actions cleanly to its closest 12-action PPO equivalent
_FULL_TO_PPO: dict[int, int] = {}
for _ppo_i, _full_i in enumerate(PPO_ACTION_INDICES):
    _FULL_TO_PPO[_full_i] = _ppo_i
# Sensible fallbacks for non-run walk / up / special variants
_FALLBACK_MAP = {
    1: 1,   # RIGHT -> RIGHT+A
    2: 2,   # LEFT -> LEFT+A
    6: 4,   # RIGHT+B -> RIGHT+A+B
    7: 5,   # LEFT+B -> LEFT+A+B
    14: 10, # C -> RIGHT+C
    17: 0,  # UP -> NOOP
    18: 3,  # UP+B -> B
    19: 4,  # RIGHT+B+C -> RIGHT+A+B
    20: 5,  # LEFT+B+C -> LEFT+A+B
    21: 0,  # START -> NOOP (handled by _ff_transition)
}
for _k, _v in _FALLBACK_MAP.items():
    _FULL_TO_PPO.setdefault(_k, _v)


def extract_struct_bc_data(
    trace_path: Path,
    frame_skip: int = 3,
    task_filter: str = "full_anypct",
) -> tuple[np.ndarray, np.ndarray]:
    """Replay winning trace and return (obs [N, 439], ppo_actions [N]) for active gameplay frames."""
    d = json.loads(trace_path.read_text())
    flat = [a for a, n in d["trace"] for _ in range(n)]
    env = retro.make("KidChameleon-Genesis-v0", state=d["start_state"], render_mode=None)
    env.reset()

    obs_list: list[np.ndarray] = []
    act_list: list[int] = []
    n = len(flat)
    for i in range(0, n, frame_skip):
        window = flat[i : min(i + frame_skip, n)]
        ram = env.get_ram()
        st = read_state(ram)
        keep = st.in_game and st.kid_alive and not st.is_level_clear
        if keep:
            if task_filter == "blw1" and st.level_id != LEVEL_BLW1:
                keep = False
            elif task_filter == "blw2_warp" and st.level_id != LEVEL_BLW2:
                keep = False
            elif task_filter == "plethora" and st.level_id != LEVEL_PLETHORA:
                keep = False
        if keep:
            # Prefer non-NOOP / warp action inside the skip window
            chosen_full = window[0]
            for wa in window:
                if wa == 13:  # DOWN+B warp trigger always wins!
                    chosen_full = 13
                    break
                if chosen_full == 0 and wa != 0:
                    chosen_full = wa
            obs_list.append(extract_struct_obs(ram, st, mode="any_percent"))
            act_list.append(_FULL_TO_PPO.get(chosen_full, 0))
        for wa in window:
            env.step(ACTION_TABLE[wa])

    env.close()
    obs_arr = np.stack(obs_list, axis=0)
    act_arr = np.asarray(act_list, dtype=np.int64)
    print(f"[bc_struct] Extracted {len(act_arr)} active steps (fs={frame_skip}, task={task_filter})", flush=True)
    return obs_arr, act_arr


def train_struct_bc(
    trace_path: Path,
    out_dir: Path,
    task: str = "full_anypct",
    frame_skip: int = 3,
    steps: int = 800,
    batch_size: int = 32,
    seq_len: int = 64,
    lr: float = 1e-3,
) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    obs_arr, act_arr = extract_struct_bc_data(trace_path, frame_skip=frame_skip, task_filter=task)
    N = len(act_arr)
    device = torch.device("cpu")
    model = StructKidPolicy(obs_dim=STRUCT_OBS_DIM, num_actions=NUM_PPO_ACTIONS).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.1)

    counts = np.bincount(act_arr, minlength=NUM_PPO_ACTIONS).astype(np.float64)
    cls_w = np.where(counts > 0, (counts.sum() / np.maximum(counts, 1.0)) ** 0.3, 1.0)
    cls_w = np.clip(cls_w, 0.5, 4.0)
    step_w = cls_w[act_arr].astype(np.float32)

    rng = np.random.default_rng(42)
    t0 = time.perf_counter()
    best_loss = float("inf")
    max_start = max(1, N - seq_len)

    model.train()
    for step in range(1, steps + 1):
        starts = rng.integers(0, max_start, size=batch_size)
        T = min(seq_len, N)
        b_obs = np.stack([obs_arr[s : s + T] for s in starts], axis=0)
        b_act = np.stack([act_arr[s : s + T] for s in starts], axis=0)
        b_w = np.stack([step_w[s : s + T] for s in starts], axis=0)

        t_obs = torch.from_numpy(b_obs).to(device)
        if step < int(steps * 0.85):
            # Mild observation noise improves closed-loop robustness off the single trace
            t_obs = t_obs + torch.randn_like(t_obs) * 0.015
        t_act = torch.from_numpy(b_act).to(device)
        t_w = torch.from_numpy(b_w).to(device)
        hx0 = torch.randn(2, batch_size, model.gru_dim, device=device) * (0.1 if step % 2 == 0 else 0.0)

        logits, _, _ = model(t_obs, hx0)
        ce = F.cross_entropy(logits.reshape(-1, NUM_PPO_ACTIONS), t_act.reshape(-1), reduction="none").reshape(b_act.shape)
        loss = (ce * t_w).sum() / t_w.sum().clamp_min(1.0)

        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()

        if step % max(1, steps // 8) == 0 or step == steps:
            with torch.no_grad():
                acc = (logits.argmax(dim=-1) == t_act).float().mean().item()
            dt = time.perf_counter() - t0
            print(f"[bc_struct {step:4d}/{steps}] loss={loss.item():.4f} acc={acc*100:5.1f}% t={dt:.1f}s", flush=True)
            if loss.item() < best_loss:
                best_loss = float(loss.item())
                tmp = out_dir / "bc_init.pt.tmp"
                torch.save(
                    {
                        "model": model.state_dict(),
                        "task": task,
                        "frame_skip": frame_skip,
                        "obs_dim": STRUCT_OBS_DIM,
                        "num_actions": NUM_PPO_ACTIONS,
                        "bc_loss": best_loss,
                    },
                    tmp,
                )
                os.replace(tmp, out_dir / "bc_init.pt")

    return out_dir / "bc_init.pt"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--trace", default="archives/plethora_boss_run5/best_trace.json")
    p.add_argument("--out-dir", default="checkpoints/bc_struct")
    p.add_argument("--task", choices=("blw1", "blw2_warp", "plethora", "full_anypct"), default="full_anypct")
    p.add_argument("--frame-skip", type=int, default=3)
    p.add_argument("--steps", type=int, default=800)
    args = p.parse_args()
    train_struct_bc(Path(args.trace), Path(args.out_dir), task=args.task, frame_skip=args.frame_skip, steps=args.steps)


if __name__ == "__main__":
    main()

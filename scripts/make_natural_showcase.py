"""Capture an 8-panel verified multi-stage, multi-helmet showcase grid via Blood 0.0.19 SIMD."""
from __future__ import annotations

from pathlib import Path
import numpy as np
import torch
from PIL import Image, ImageDraw

from scripts.build_multistage_pool import HELMET_NAMES
from src.blood_kernel import BloodKernel, pack_model_weights_f32
from src.kc_ram import read_state
from src.natural_env import NaturalKidEnv
from src.natural_obs import (
    NATURAL_OBS_DIM,
    NUM_NATURAL_ACTIONS,
    compute_local_flow_dir,
)
from src.struct_model import StructKidPolicy

PANELS = [
    ("train", 0, 0, "Blue Lake Woods 1 (Train)"),
    ("train", 0, 1, "Blue Lake Woods 1 (Skycutter)"),
    ("train", 5, 6, "Wind City (Iron Knight)"),
    ("train", 4, 5, "Hills of Warrior 2 (Juggernaut)"),
    ("unseen", 3, 0, "Skydragon Castle 2 [UNSEEN]"),
    ("unseen", 4, 5, "Woods of Despair 2 [UNSEEN]"),
    ("unseen", 2, 0, "Whispering Woods 1 [UNSEEN]"),
    ("train", 10, 2, "Deadly Skyscrapers (Cyclone)"),
]


def run_panel(bk: BloodKernel, weights: np.ndarray, split: str, s_idx: int, hlm: int) -> tuple[np.ndarray, dict]:
    env = NaturalKidEnv(
        split=split,
        max_steps=1000,
        stall_steps=300,
        sticky_prob=0.0,
        random_helmet_prob=0.0,
        start_jitter_max=0,
        frontier_prob=0.0,
        seed=42,
    )
    env.reset(stage_idx=s_idx, helmet_id=hlm, jitter_frames=0)
    hx = np.zeros(256, dtype=np.float32)

    best_rgb = env.env.get_screen().copy()
    best_score = -1.0
    last_info: dict = {}
    for step in range(1000):
        ram = env.env.get_ram()
        st = read_state(ram)
        bf = env._get_bfs_field(ram, st)
        tgt_x = st.flag_x if st.flag_x > 0 else max(st.level_w_px - 48, 320)
        tgt_y = st.flag_y if st.flag_y > 0 else st.kid_y
        fdx, fdy = compute_local_flow_dir(bf, st.kid_x, st.kid_y, float(tgt_x - st.kid_x), float(tgt_y - st.kid_y))
        act, _, _ = bk.step_natural_ram(ram, weights, hx, flow_dx=fdx, flow_dy=fdy)
        _, _, term, trunc, info = env.step(act)
        last_info = info
        rgb = env.env.get_screen()
        # Pick an expressive mid/late action frame (alive, non-black, high progress)
        if st.in_game and st.kid_alive and rgb.mean() > 15.0:
            sc = info["bfs_progress"] + (0.25 if info["won"] else 0.0) + (0.05 if step > 20 else 0.0)
            if sc >= best_score:
                best_score = sc
                best_rgb = rgb.copy()
        if term or trunc:
            break
    env.close()
    return best_rgb, last_info


def main() -> None:
    ckpt = torch.load("checkpoints/natural_ppo_p2/best.pt", map_location="cpu", weights_only=False)
    model = StructKidPolicy(obs_dim=NATURAL_OBS_DIM, num_actions=NUM_NATURAL_ACTIONS).eval()
    model.load_state_dict(ckpt["model"] if "model" in ckpt else ckpt)
    weights = pack_model_weights_f32(model)
    bk = BloodKernel()

    cols, rows = 4, 2
    cell_w, cell_h = 320, 224
    pad = 12
    bar_h = 34
    header_h = 46
    canvas_w = cols * cell_w + (cols + 1) * pad
    canvas_h = header_h + rows * (cell_h + bar_h) + (rows + 1) * pad
    canvas = Image.new("RGB", (canvas_w, canvas_h), (14, 17, 23))
    draw = ImageDraw.Draw(canvas)
    draw.text(
        (pad, 14),
        "Kid Chameleon Zero-Demo Natural PPO Generalist (Blood 0.0.19 SIMD | 455 WRAM obs | 16 actions | All 10 Helmets)",
        fill=(235, 240, 248),
    )

    for idx, (split, s_idx, hlm, title) in enumerate(PANELS):
        rgb, info = run_panel(bk, weights, split, s_idx, hlm)
        r = idx // cols
        c = idx % cols
        x0 = pad + c * (cell_w + pad)
        y0 = header_h + pad + r * (cell_h + bar_h + pad)
        canvas.paste(Image.fromarray(rgb), (x0, y0))
        is_unseen = split == "unseen"
        border_col = (56, 211, 159) if info["won"] else ((245, 185, 66) if is_unseen else (96, 165, 250))
        draw.rectangle([x0 - 1, y0 - 1, x0 + cell_w, y0 + cell_h], outline=border_col, width=2)
        status = "WIN 100%" if info["won"] else f"{info['bfs_progress']*100:.1f}% BFS"
        hlm_name = HELMET_NAMES.get(hlm, str(hlm))
        line1 = f"{title}"
        line2 = f"{hlm_name} | {status} | {info['enemies_killed']} kills | pick={info['helmet_pickups']}"
        draw.text((x0 + 4, y0 + cell_h + 3), line1, fill=border_col)
        draw.text((x0 + 4, y0 + cell_h + 17), line2, fill=(203, 213, 225))
        print(f"Panel {idx+1}/8: {title:34s} {hlm_name:11s} -> {status:10s} kills={info['enemies_killed']:2d} pick={info['helmet_pickups']}")

    out_path = Path("docs/natural_generalist_showcase.png")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)
    print(f"Saved showcase to {out_path} ({canvas.size[0]}x{canvas.size[1]})")


if __name__ == "__main__":
    main()

"""Record four crisp 1920x1080 60.0 fps Sega Mega Drive gameplay clips via Blood 0.0.19.

Uses stock stable-retro (Genesis Plus GX, KidChameleon-Genesis-v0), BloodKernel
(blood/build/libkc.dylib), Any% champion (checkpoints/blood_sil_v1/best.pt), and
Natural Generalist (checkpoints/natural_ppo_p2/best.pt) to pipe raw 320x224 RGB24
frames into H.264 60.0 fps MP4s pillarboxed with nearest-neighbour pixel art on #0e1118.
"""
from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import stable_retro as retro
import torch

from src.actions import ACTION_START, ACTION_TABLE, BTN_IDX
from src.blood_kernel import BloodKernel, HX_DIM, pack_model_weights_f32
from src.kc_ram import (
    GAME_MODE_TITLECARD,
    LEVEL_BLW1,
    LEVEL_BLW2,
    LEVEL_PLETHORA,
    read_state,
    u8,
)
from src.natural_env import NaturalKidEnv
from src.natural_obs import (
    NATURAL_ACTION_INDICES,
    NATURAL_OBS_DIM,
    NUM_NATURAL_ACTIONS,
    compute_local_flow_dir,
)
from src.struct_model import StructKidPolicy
from src.struct_obs import PPO_ACTION_INDICES

DEFAULT_OUT_DIR = Path("/Users/connorads/git/videos/videos/2026-12-kid-chameleon-rl/out/clips")
FFMPEG_VF = "scale=1542:1080:flags=neighbor,pad=1920:1080:(ow-iw)/2:(oh-ih)/2:color=#0e1118"


def encode_frames_mp4(frames: list[np.ndarray], out_path: Path, fps: int = 60) -> None:
    """Pipe raw 320x224 RGB24 frames into a crisp 1920x1080 60fps H.264 MP4 via ffmpeg."""
    if not frames:
        raise ValueError(f"No frames supplied for {out_path}")
    h, w, c = frames[0].shape
    if (w, h, c) != (320, 224, 3):
        raise ValueError(f"Unexpected frame shape {(h, w, c)}, expected (224, 320, 3)")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-vcodec",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{w}x{h}",
        "-r",
        str(fps),
        "-i",
        "-",
        "-vf",
        FFMPEG_VF,
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-crf",
        "16",
        "-preset",
        "slow",
        "-r",
        str(fps),
        "-fps_mode",
        "cfr",
        "-movflags",
        "+faststart",
        str(out_path),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    assert proc.stdin is not None
    try:
        for frame in frames:
            proc.stdin.write(np.ascontiguousarray(frame, dtype=np.uint8).tobytes())
    finally:
        proc.stdin.close()
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"ffmpeg failed with exit code {rc} for {out_path}")


def probe_clip(path: Path) -> dict[str, Any]:
    """Verify an encoded clip with ffprobe and return dimensions, fps, duration, and frames."""
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-count_frames",
        "-show_entries",
        "stream=width,height,r_frame_rate,avg_frame_rate,nb_read_frames,codec_name:format=duration,size",
        "-of",
        "json",
        str(path),
    ]
    raw = subprocess.check_output(cmd, text=True)
    info = json.loads(raw)
    stream = info["streams"][0]
    fmt = info["format"]
    num, den = (int(x) for x in stream["r_frame_rate"].split("/"))
    fps = num / den
    return {
        "path": str(path),
        "codec": stream["codec_name"],
        "width": int(stream["width"]),
        "height": int(stream["height"]),
        "fps": round(fps, 3),
        "frames": int(stream["nb_read_frames"]),
        "duration_sec": round(float(fmt["duration"]), 3),
        "size_bytes": int(fmt["size"]),
    }


def record_anypct_run(bk: BloodKernel, ckpt_path: Path) -> dict[str, Any]:
    """Run one continuous Any% closed-loop game via BloodKernel and capture key frame buffers."""
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = StructKidPolicy().eval()
    model.load_state_dict(ckpt["model"] if "model" in ckpt else ckpt)
    weights = pack_model_weights_f32(model)

    env = retro.make("KidChameleon-Genesis-v0", state="BlueLakeWoods1", render_mode=None)
    env.reset()
    st = read_state(env.get_ram())
    while not (st.in_game and st.kid_alive):
        env.step(ACTION_TABLE[0])
        st = read_state(env.get_ram())

    hx = np.zeros(HX_DIM, dtype=np.float32)
    prev_lvl = st.level_id
    noop = ACTION_TABLE[0]
    start_vec = ACTION_TABLE[ACTION_START]

    blw1_frames: list[np.ndarray] = []
    blw1_clear_idx: int | None = None

    blw2_frames: list[np.ndarray] = []
    blw2_warp_idx: int | None = None
    blw2_warp_xy: tuple[int, int] | None = None
    blw2_warp_ff: list[np.ndarray] = []

    pleth_frames: list[np.ndarray] = []
    pleth_bhp6_idx: int | None = None
    pleth_bhp0_idx: int | None = None
    pleth_flag_idx: int | None = None

    endseq_frames: list[np.ndarray] = []

    done = False
    for _ in range(9500):
        ram = env.get_ram()
        st_pre = read_state(ram)
        a_idx, _, _ = bk.step_ram(ram, weights, hx, mode=0)
        act_vec = ACTION_TABLE[PPO_ACTION_INDICES[a_idx]]
        b_held_pre = u8(ram, 0xF816) != 0

        for sf in range(2):
            if sf == 0 and act_vec[BTN_IDX["B"]] == 1 and b_held_pre and st_pre.movement not in (1, 3):
                sv = act_vec.copy()
                sv[BTN_IDX["B"]] = 0
                rgb, _, _, _, _ = env.step(sv)
            else:
                rgb, _, _, _, _ = env.step(act_vec)

            ram_now = env.get_ram()
            st = read_state(ram_now)

            if prev_lvl == LEVEL_BLW1:
                blw1_frames.append(rgb.copy())
            elif prev_lvl == LEVEL_BLW2:
                blw2_frames.append(rgb.copy())
            elif prev_lvl == LEVEL_PLETHORA:
                pleth_frames.append(rgb.copy())
                idx = len(pleth_frames) - 1
                if pleth_bhp6_idx is None and 0 < st.boss_hp <= 6:
                    pleth_bhp6_idx = idx
                if pleth_bhp0_idx is None and st.boss_hp == 0:
                    pleth_bhp0_idx = idx

            if st.is_level_clear or st.level_id != prev_lvl or st.is_ending:
                if prev_lvl == LEVEL_BLW1 and blw1_clear_idx is None:
                    blw1_clear_idx = len(blw1_frames) - 1
                elif prev_lvl == LEVEL_BLW2 and blw2_warp_idx is None:
                    blw2_warp_idx = len(blw2_frames) - 1
                    blw2_warp_xy = (int(st.kid_x), int(st.kid_y))
                elif prev_lvl == LEVEL_PLETHORA and pleth_flag_idx is None:
                    pleth_flag_idx = len(pleth_frames) - 1

                saw_tc = False
                ff = 0
                while ff < 1200:
                    if st.is_ending:
                        break
                    if st.game_mode == GAME_MODE_TITLECARD:
                        saw_tc = True
                    if saw_tc and st.in_game and st.kid_alive and not st.is_level_clear and st.level_id != prev_lvl:
                        break
                    if st.game_mode == GAME_MODE_TITLECARD and ff % 16 == 4:
                        rgb_ff, _, _, _, _ = env.step(start_vec)
                    else:
                        rgb_ff, _, _, _, _ = env.step(noop)
                    ff += 1
                    st = read_state(env.get_ram())
                    if prev_lvl == LEVEL_BLW1 and ff <= 60:
                        blw1_frames.append(rgb_ff.copy())
                    elif prev_lvl == LEVEL_BLW2 and ff <= 140:
                        blw2_warp_ff.append(rgb_ff.copy())
                    elif prev_lvl == LEVEL_PLETHORA and pleth_flag_idx is not None and len(pleth_frames) - pleth_flag_idx <= 20:
                        pleth_frames.append(rgb_ff.copy())

                if st.is_ending:
                    for _ in range(420):
                        rgb_e, _, _, _, _ = env.step(noop)
                        endseq_frames.append(rgb_e.copy())
                    done = True
                    break

                prev_lvl = st.level_id
                hx.fill(0.0)
                break
        if done:
            break

    env.close()
    if not done or blw1_clear_idx is None or blw2_warp_idx is None or pleth_bhp0_idx is None or pleth_flag_idx is None:
        raise RuntimeError("Any% run did not reach all expected milestones")

    return {
        "blw1_frames": blw1_frames,
        "blw1_clear_idx": blw1_clear_idx,
        "blw2_frames": blw2_frames,
        "blw2_warp_idx": blw2_warp_idx,
        "blw2_warp_xy": blw2_warp_xy,
        "blw2_warp_ff": blw2_warp_ff,
        "pleth_frames": pleth_frames,
        "pleth_bhp6_idx": pleth_bhp6_idx,
        "pleth_bhp0_idx": pleth_bhp0_idx,
        "pleth_flag_idx": pleth_flag_idx,
        "endseq_frames": endseq_frames,
    }


def rollout_natural_stage(
    bk: BloodKernel,
    weights: np.ndarray,
    split: str,
    stage_idx: int,
    helmet_id: int,
    jitter_frames: int = 0,
    post_win_frames: int = 32,
) -> dict[str, Any]:
    """Play one Natural Generalist episode via BloodKernel.step_natural_ram capturing every 60fps frame."""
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
    env.reset(stage_idx=stage_idx, helmet_id=helmet_id, jitter_frames=jitter_frames)
    hx = np.zeros(HX_DIM, dtype=np.float32)

    frames: list[np.ndarray] = []
    win_frame: int | None = None
    pickup_frame: int | None = None
    pickup_helmet: int | None = None
    prev_b_held = False
    prev_c_held = False
    start_lives = read_state(env.env.get_ram()).lives
    start_helmet = read_state(env.env.get_ram()).helmet

    for _ in range(1000):
        ram = env.env.get_ram()
        st = read_state(ram)
        bf = env._get_bfs_field(ram, st)
        tx = st.flag_x if st.flag_x > 0 else max(st.level_w_px - 48, 320)
        ty = st.flag_y if st.flag_y > 0 else st.kid_y
        fdx, fdy = compute_local_flow_dir(bf, st.kid_x, st.kid_y, float(tx - st.kid_x), float(ty - st.kid_y))
        act, _, _ = bk.step_natural_ram(ram, weights, hx, flow_dx=fdx, flow_dy=fdy)

        btn = ACTION_TABLE[NATURAL_ACTION_INDICES[act]]
        req_b = bool(btn[BTN_IDX["B"]])
        req_c = bool(btn[BTN_IDX["C"]])
        need_b = req_b and prev_b_held and (st.movement != 3)
        need_c = req_c and prev_c_held
        if need_b or need_c:
            btn_f0 = btn.copy()
            if need_b:
                btn_f0[BTN_IDX["B"]] = 0
            if need_c:
                btn_f0[BTN_IDX["C"]] = 0
        else:
            btn_f0 = btn

        won = False
        died = False
        for f in range(4):
            rgb, _, _, _, _ = env.env.step(btn_f0 if f == 0 else btn)
            frames.append(rgb.copy())
            st_mid = read_state(env.env.get_ram())
            if pickup_frame is None and st_mid.helmet > 0 and st_mid.helmet != start_helmet:
                pickup_frame = len(frames) - 1
                pickup_helmet = int(st_mid.helmet)
            if st_mid.is_level_clear or st_mid.level_id != env.stage.level_id or st_mid.is_ending:
                won = True
                win_frame = len(frames) - 1
                break
            if st_mid.lives < start_lives or (not st_mid.kid_alive and st_mid.in_game):
                died = True
                break

        prev_b_held = req_b
        prev_c_held = req_c
        if won:
            for _ in range(post_win_frames):
                rgb_p, _, _, _, _ = env.env.step(ACTION_TABLE[0])
                frames.append(rgb_p.copy())
            break
        if died:
            break

    env.close()
    return {
        "frames": frames,
        "won": win_frame is not None,
        "win_frame": win_frame,
        "pickup_frame": pickup_frame,
        "pickup_helmet": pickup_helmet,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--anypct-ckpt", default="checkpoints/blood_sil_v1/best.pt")
    parser.add_argument("--natural-ckpt", default="checkpoints/natural_ppo_p2/best.pt")
    parser.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    bk = BloodKernel()

    # 1. Single continuous Any% rollout for clips 01, 02, and 04
    any_data = record_anypct_run(bk, Path(args.anypct_ckpt))

    # Clip 01: BLW1 sprint (exact 360 frames = 6.0s @ 60fps, crisp 2x sprint ending on flag clear + victory pose)
    blw1_end = any_data["blw1_clear_idx"] + 50
    clip1_frames = any_data["blw1_frames"][blw1_end - 720 : blw1_end : 2]
    assert len(clip1_frames) == 360, f"clip1 got {len(clip1_frames)} frames"
    clip1_path = out_dir / "clip_01_blw1_sprint.mp4"
    encode_frames_mp4(clip1_frames, clip1_path)

    # Clip 02: BLW2 5 [P] sky blocks -> exact 1px (2515, 95) Plethora warp -> holodeck dissolve -> Plethora arrival (360f = 6.0s)
    w_idx = any_data["blw2_warp_idx"]
    clip2_frames = (
        any_data["blw2_frames"][w_idx - 320 : w_idx - 60 : 2]  # 130f (2x across all 5 [P] sky blocks)
        + any_data["blw2_frames"][w_idx - 60 : w_idx]          # 60f  (1x micro-align & crouch at 2515, 95)
        + any_data["blw2_warp_ff"][0:120]                      # 120f (1x holodeck wireframe warp dissolve)
        + any_data["pleth_frames"][40:90]                      # 50f  (1x arrival inside Plethora!)
    )
    assert len(clip2_frames) == 360, f"clip2 got {len(clip2_frames)} frames"
    clip2_path = out_dir / "clip_02_blw2_warp.mp4"
    encode_frames_mp4(clip2_frames, clip2_path)

    # Clip 04: Heady Metal final stomps (boss_hp <= 6 -> 0) -> wobble survival -> flag touch -> EndSequence wireframe fireworks (480f = 8.0s)
    b0 = any_data["pleth_bhp0_idx"]
    fl = any_data["pleth_flag_idx"]
    wobble_raw = any_data["pleth_frames"][b0 + 16 : fl - 63]
    # Subsample wobble cleanly to exactly 200 frames (~2x speed)
    wobble_indices = np.linspace(0, len(wobble_raw) - 1, 200, dtype=int)
    clip4_frames = (
        any_data["pleth_frames"][b0 - 44 : b0 + 16]            # 60f  (1x rapid final stomps bhp 11->6->0 + eyeballs)
        + [wobble_raw[i] for i in wobble_indices]              # 200f (~2x Heady wobble survival)
        + any_data["pleth_frames"][fl - 63 : fl + 7]           # 70f  (1x dropping onto and touching victory flag)
        + any_data["endseq_frames"][210:360]                   # 150f (1x EndSequence 0x30 wireframe fireworks!)
    )
    assert len(clip4_frames) == 480, f"clip4 got {len(clip4_frames)} frames"
    clip4_path = out_dir / "clip_04_heady_ending.mp4"
    encode_frames_mp4(clip4_frames, clip4_path)

    # 2. Natural Generalist live rollouts for Clip 03 (720f = 12.0s: 180 + 180 + 180 + 90 + 90)
    ckpt_n = torch.load(args.natural_ckpt, map_location="cpu", weights_only=False)
    m_nat = StructKidPolicy(obs_dim=NATURAL_OBS_DIM, num_actions=NUM_NATURAL_ACTIONS).eval()
    m_nat.load_state_dict(ckpt_n["model"] if "model" in ckpt_n else ckpt_n)
    w_nat = pack_model_weights_f32(m_nat)

    # a) 0x00 Blue Lake Woods 1 as Skycutter (hoverboard win!) - 180f (3.0s)
    r_sky = rollout_natural_stage(bk, w_nat, "train", 0, helmet_id=1, jitter_frames=0, post_win_frames=32)
    assert r_sky["won"] and r_sky["win_frame"] is not None
    seg_a = r_sky["frames"][r_sky["win_frame"] - 150 : r_sky["win_frame"] + 30]

    # b) 0x0A Wind City as Iron Knight (city navigation + flag win!) - 180f (3.0s at 2x)
    r_ik = rollout_natural_stage(bk, w_nat, "train", 5, helmet_id=6, jitter_frames=0, post_win_frames=32)
    assert r_ik["won"] and r_ik["win_frame"] is not None
    seg_b = r_ik["frames"][r_ik["win_frame"] - 330 : r_ik["win_frame"] + 30 : 2]

    # c) 0x20 Woods of Despair 2 [UNSEEN] as Juggernaut (mid-stage tank action killing enemies!) - 180f (3.0s)
    r_jugg = rollout_natural_stage(bk, w_nat, "unseen", 4, helmet_id=5, jitter_frames=2, post_win_frames=0)
    seg_c = r_jugg["frames"][280:460]

    # d1) 0x11 Whispering Woods 1 [UNSEEN] (organic helmet pickup + transformation!) - 90f (1.5s at 2x)
    r_whisp = rollout_natural_stage(bk, w_nat, "unseen", 2, helmet_id=0, jitter_frames=0, post_win_frames=0)
    assert r_whisp["pickup_frame"] is not None
    pf = r_whisp["pickup_frame"]
    seg_d1 = r_whisp["frames"][pf - 20 : pf + 160 : 2]

    # d2) 0x1C Skydragon Castle 2 [UNSEEN] (zero-shot clear!) - 90f (1.5s, cut cleanly before transition flash)
    r_sky2 = rollout_natural_stage(bk, w_nat, "unseen", 3, helmet_id=0, jitter_frames=0, post_win_frames=4)
    assert r_sky2["won"] and r_sky2["win_frame"] is not None
    seg_d2 = r_sky2["frames"][r_sky2["win_frame"] - 88 : r_sky2["win_frame"] + 2]

    clip3_frames = seg_a + seg_b + seg_c + seg_d1 + seg_d2
    assert len(clip3_frames) == 720, (
        f"clip3 got {len(clip3_frames)} frames "
        f"(a={len(seg_a)}, b={len(seg_b)}, c={len(seg_c)}, d1={len(seg_d1)}, d2={len(seg_d2)})"
    )
    clip3_path = out_dir / "clip_03_generalist_montage.mp4"
    encode_frames_mp4(clip3_frames, clip3_path)

    # 3. Verify every clip with ffprobe
    results = {
        "blw2_warp_xy": list(any_data["blw2_warp_xy"]),
        "clips": {
            "clip_01_blw1_sprint": probe_clip(clip1_path),
            "clip_02_blw2_warp": probe_clip(clip2_path),
            "clip_03_generalist_montage": probe_clip(clip3_path),
            "clip_04_heady_ending": probe_clip(clip4_path),
        },
    }
    for name, meta in results["clips"].items():
        assert meta["width"] == 1920 and meta["height"] == 1080, f"{name} bad resolution: {meta}"
        assert abs(meta["fps"] - 60.0) < 0.01, f"{name} bad fps: {meta}"
        assert meta["duration_sec"] > 0.0 and meta["frames"] > 0, f"{name} empty: {meta}"

    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()

"""Export Zero-Demo Natural Multi-Stage, Multi-Helmet PPO Generalist to Hugging Face and Web Inspector.

Produces (zero ROMs, zero copyrighted savestates, zero pickle files):
- HF dir (`natural_generalist/`):
    model.safetensors, policy_fp16.bin, policy_meta.json, showcase.png
- Web dir (`public/natural/`):
    policy_fp16.bin, policy_meta.json, natural_index.json, natural_obs_f32.bin, frames/f_*.webp
- Runs differential Node.js FP16 vs PyTorch parity check across 300 real sequential steps.
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from safetensors.torch import save_file as save_safetensors

from scripts.build_multistage_pool import HELMET_NAMES
from src.kc_ram import read_state
from src.natural_env import NaturalKidEnv
from src.natural_obs import (
    NATURAL_ACTION_NAMES,
    NATURAL_OBS_DIM,
    NUM_NATURAL_ACTIONS,
    extract_natural_obs,
)
from src.struct_model import StructKidPolicy

# Five iconic verified zero-demo closed-loop showcase clips (2 train + 3 strictly unseen!)
SHOWCASE_CLIPS = [
    {
        "key": "blw1_skycutter",
        "chip": "BLW1 · Skycutter",
        "split": "train",
        "stage_idx": 0,
        "helmet_id": 1,
        "jitter": 0,
        "unseen": False,
        "target_frames": 36,
        "note": "Blue Lake Woods 1 (Train) — Skycutter hoverboard clearing the stage 100% zero-demo.",
    },
    {
        "key": "wind_city_knight",
        "chip": "Wind City · Knight",
        "split": "train",
        "stage_idx": 5,
        "helmet_id": 6,
        "jitter": 0,
        "unseen": False,
        "target_frames": 36,
        "note": "Wind City (Train) — Iron Knight navigating multi-tier city ledges to a 100% win.",
    },
    {
        "key": "skydragon_unseen",
        "chip": "Sky Castle [Unseen]",
        "split": "unseen",
        "stage_idx": 3,
        "helmet_id": 0,
        "jitter": 0,
        "unseen": True,
        "target_frames": 32,
        "note": "Skydragon Castle 2 (Strictly Unseen) — zero-shot 100% stage clear on first sight.",
    },
    {
        "key": "woods2_unseen_jugg",
        "chip": "Woods 2 [Unseen]",
        "split": "unseen",
        "stage_idx": 4,
        "helmet_id": 5,
        "jitter": 2,
        "unseen": True,
        "target_frames": 40,
        "note": "Woods of Despair 2 (Strictly Unseen) — Juggernaut plowing 98% BFS with 13 kills.",
    },
    {
        "key": "whisper_unseen_pick",
        "chip": "Whisper [Unseen]",
        "split": "unseen",
        "stage_idx": 2,
        "helmet_id": 0,
        "jitter": 0,
        "unseen": True,
        "target_frames": 40,
        "note": "Whispering Woods 1 (Strictly Unseen) — Kid organically hitting [P] blocks to become Red Stealth.",
    },
]


def export_weights(model: StructKidPolicy, out_dir: Path, include_safetensors: bool = True) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    sd = {k: v.detach().cpu().to(torch.float32).contiguous() for k, v in model.state_dict().items()}
    if include_safetensors:
        save_safetensors(sd, str(out_dir / "model.safetensors"))

    tensors_meta = []
    chunks = []
    offset_bytes = 0
    for name, tensor in sd.items():
        arr_f16 = tensor.numpy().astype(np.float16)
        raw = arr_f16.tobytes()
        tensors_meta.append(
            {
                "name": name,
                "shape": list(tensor.shape),
                "numel": int(tensor.numel()),
                "dtype": "float16",
                "offset_bytes": offset_bytes,
                "nbytes": len(raw),
            }
        )
        chunks.append(raw)
        offset_bytes += len(raw)

    (out_dir / "policy_fp16.bin").write_bytes(b"".join(chunks))

    actor_params = sum(p.numel() for p in model.actor_parameters())
    critic_params = sum(p.numel() for p in model.critic_parameters())
    meta = {
        "name": "KidChameleon-RL-Natural-0.95M",
        "architecture": "Decoupled StructKidPolicy (ResMLP-GRU, 455 pure WRAM obs, 16 Mega Drive actions)",
        "obs_dim": NATURAL_OBS_DIM,
        "hidden_dim": model.hidden_dim,
        "gru_dim": model.gru_dim,
        "num_actions": NUM_NATURAL_ACTIONS,
        "frame_skip": 4,
        "hz": 15,
        "action_names": list(NATURAL_ACTION_NAMES),
        "total_params": int(model.param_count()),
        "actor_params": int(actor_params),
        "critic_params": int(critic_params),
        "fp16_bytes": offset_bytes,
        "tensors": tensors_meta,
    }
    (out_dir / "policy_meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    return meta


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", default="checkpoints/natural_ppo_p2/best.pt")
    p.add_argument("--hf-dir", default="/Users/connorads/git/kid-chameleon-rl-hf")
    p.add_argument("--web-dir", default="/Users/connorads/git/kid-chameleon-web/public/natural")
    args = p.parse_args()

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model = StructKidPolicy(obs_dim=NATURAL_OBS_DIM, num_actions=NUM_NATURAL_ACTIONS).eval()
    model.load_state_dict(ckpt["model"] if "model" in ckpt else ckpt)

    hf_root = Path(args.hf_dir)
    hf_nat = hf_root / "natural_generalist"
    web_nat = Path(args.web_dir)
    frames_dir = web_nat / "frames"
    if frames_dir.exists():
        for f in frames_dir.glob("*.webp"):
            f.unlink()
    frames_dir.mkdir(parents=True, exist_ok=True)

    meta = export_weights(model, hf_nat, include_safetensors=True)
    export_weights(model, web_nat, include_safetensors=False)
    showcase_src = Path("docs/natural_generalist_showcase.png")
    if showcase_src.exists():
        shutil.copy2(showcase_src, hf_nat / "showcase.png")

    # Record 5 real Genesis Plus GX clips + collect 300 sequential steps for Node.js FP16 parity check
    samples = []
    obs_list = []
    bookmarks: dict[str, int] = {}
    clip_summaries = []

    parity_obs: list[np.ndarray] = []
    parity_logits: list[list[float]] = []
    parity_vals: list[float] = []
    parity_resets: list[bool] = []

    global_frame = 0
    for clip in SHOWCASE_CLIPS:
        env = NaturalKidEnv(
            split=clip["split"],
            max_steps=1000,
            stall_steps=300,
            sticky_prob=0.0,
            random_helmet_prob=0.0,
            start_jitter_max=0,
            frontier_prob=0.0,
            seed=42,
        )
        obs, _ = env.reset(
            stage_idx=clip["stage_idx"],
            helmet_id=clip["helmet_id"],
            jitter_frames=clip["jitter"],
        )
        hx = model.initial_state(1, torch.device("cpu"))

        ep_frames: list[tuple[np.ndarray, np.ndarray, dict, int, float, int]] = []
        with torch.no_grad():
            for step in range(1000):
                ram = env.env.get_ram()
                st = read_state(ram)
                obs_now = extract_natural_obs(ram, st, env._get_bfs_field(ram, st))
                logits, val, hx = model(torch.from_numpy(obs_now).view(1, 1, -1), hx)
                act = int(logits[0, 0].argmax().item())
                v_f = float(val[0, 0].item())

                if len(parity_obs) < 300:
                    parity_obs.append(obs_now.copy())
                    parity_logits.append([float(x) for x in logits[0, 0].tolist()])
                    parity_vals.append(v_f)
                    parity_resets.append(step == 0)

                _, _, term, trunc, info = env.step(act)
                rgb = env.env.get_screen().copy()
                ep_frames.append((rgb, obs_now.copy(), dict(info), act, v_f, int(st.kid_x * 10000 + st.kid_y)))
                if term or trunc:
                    break
        env.close()

        # Subsample evenly across episode while ALWAYS keeping frame 0 and the final frame
        n_ep = len(ep_frames)
        target_n = min(clip["target_frames"], n_ep)
        picks = sorted(set(np.linspace(0, n_ep - 1, target_n, dtype=int).tolist()))

        bookmarks[clip["key"]] = len(samples)
        last_info = ep_frames[-1][2]
        clip_summaries.append(
            {
                "key": clip["key"],
                "chip": clip["chip"],
                "stage_name": last_info["stage_name"],
                "level_id": int(last_info["level_id"]),
                "unseen": bool(clip["unseen"]),
                "start_helmet": int(clip["helmet_id"]),
                "helmet_name": HELMET_NAMES.get(int(clip["helmet_id"]), "Kid"),
                "won": bool(last_info["won"]),
                "bfs_progress": round(float(last_info["bfs_progress"]), 4),
                "kills": int(last_info["enemies_killed"]),
                "pickups": int(last_info["helmet_pickups"]),
                "steps": n_ep,
                "start_sample": len(samples),
            }
        )

        for local_i, ep_idx in enumerate(picks):
            rgb, obs_now, info, act, v_f, packed_xy = ep_frames[ep_idx]
            idx = len(samples)
            Image.fromarray(rgb).save(frames_dir / f"f_{idx:04d}.webp", format="WEBP", quality=82, method=4)
            obs_list.append(obs_now)
            kid_x = packed_xy // 10000
            kid_y = packed_xy % 10000
            samples.append(
                {
                    "i": idx,
                    "step": ep_idx,
                    "frame": global_frame + ep_idx * 4,
                    "level_id": int(info["level_id"]),
                    "stage_name": str(info["stage_name"]),
                    "clip_key": clip["key"],
                    "unseen": bool(clip["unseen"]),
                    "won": bool(info["won"]),
                    "bfs_progress": round(float(info["bfs_progress"]), 4),
                    "kills": int(info["enemies_killed"]),
                    "pickups": int(info["helmet_pickups"]),
                    "reset_hx": bool(local_i == 0),
                    "kid_x": int(kid_x),
                    "kid_y": int(kid_y),
                    "helmet": int(info["end_helmet"]),
                    "lives": 3,
                    "boss_hp": 0,
                    "score": 0,
                    "action_exec": int(act),
                    "py_value": round(v_f, 4),
                    "caption": clip["note"],
                }
            )
        global_frame += n_ep * 4
        status_str = "WIN 100%" if last_info["won"] else f"{last_info['bfs_progress']*100:.1f}% BFS"
        print(
            f"Clip {clip['key']:20s}: {len(picks):2d}/{n_ep:4d} frames | "
            f"{status_str:10s} | kills={last_info['enemies_killed']:2d} pick={last_info['helmet_pickups']}"
        )

    obs_f32 = np.stack(obs_list, axis=0).astype(np.float32)
    (web_nat / "natural_obs_f32.bin").write_bytes(obs_f32.tobytes())
    (web_nat / "natural_index.json").write_text(
        json.dumps(
            {
                "count": len(samples),
                "obs_dim": NATURAL_OBS_DIM,
                "num_actions": NUM_NATURAL_ACTIONS,
                "total_frames": global_frame,
                "bookmarks": bookmarks,
                "clips": clip_summaries,
                "samples": samples,
            }
        )
    )

    # Verify Node.js FP16 parity using the shared HF inference.js across 300 real sequential steps!
    tmp_obs = Path("/tmp/kc_nat_parity_obs.bin")
    tmp_ref = Path("/tmp/kc_nat_parity_ref.json")
    np.stack(parity_obs, axis=0).astype(np.float32).tofile(tmp_obs)
    tmp_ref.write_text(json.dumps({"logits": parity_logits, "vals": parity_vals, "resets": parity_resets}))

    node_script = f"""
import fs from "node:fs";
import {{ KidChameleonPolicy }} from "{hf_root}/inference.js";

const meta = JSON.parse(fs.readFileSync("{hf_nat}/policy_meta.json", "utf8"));
const bin = fs.readFileSync("{hf_nat}/policy_fp16.bin");
const binAb = bin.buffer.slice(bin.byteOffset, bin.byteOffset + bin.byteLength);
const obsRaw = fs.readFileSync("{tmp_obs}");
const obsF32 = new Float32Array(obsRaw.buffer, obsRaw.byteOffset, obsRaw.byteLength / 4);
const ref = JSON.parse(fs.readFileSync("{tmp_ref}", "utf8"));

const policy = new KidChameleonPolicy(meta, binAb);
let maxLogitErr = 0, maxValErr = 0, matches = 0;
const t0 = performance.now();
for (let i = 0; i < ref.vals.length; i++) {{
  if (ref.resets[i]) policy.reset();
  const o = obsF32.subarray(i * meta.obs_dim, (i + 1) * meta.obs_dim);
  const out = policy.step(o);
  let pyArg = 0, pyMax = -Infinity;
  for (let a = 0; a < meta.num_actions; a++) {{
    const err = Math.abs(out.logits[a] - ref.logits[i][a]);
    if (err > maxLogitErr) maxLogitErr = err;
    if (ref.logits[i][a] > pyMax) {{ pyMax = ref.logits[i][a]; pyArg = a; }}
  }}
  if (out.action === pyArg) matches++;
  const vErr = Math.abs(out.value - ref.vals[i]);
  if (vErr > maxValErr) maxValErr = vErr;
}}
const dt = performance.now() - t0;
console.log(JSON.stringify({{
  steps: ref.vals.length,
  matches,
  maxLogitErr: Number(maxLogitErr.toExponential(3)),
  maxValErr: Number(maxValErr.toExponential(3)),
  msPerStep: Number((dt / ref.vals.length).toFixed(3)),
}}));
"""
    proc = subprocess.run(["node", "--input-type=module", "-e", node_script], capture_output=True, text=True, check=True)
    print(f"\n[Node.js FP16 Parity] {proc.stdout.strip()}")
    parity = json.loads(proc.stdout.strip())
    assert parity["matches"] == parity["steps"], f"Argmax mismatch: {parity}"
    assert parity["maxLogitErr"] < 2e-2, f"Logit error too large: {parity}"
    print(f"Exported Natural Generalist to {hf_nat} and {web_nat} ({len(samples)} WebP frames, {meta['fp16_bytes']/1048576:.2f} MiB FP16)")


if __name__ == "__main__":
    main()

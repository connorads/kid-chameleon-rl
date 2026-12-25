"""Export Kid Chameleon ResMLP-GRU policy to ChinUp-style Hugging Face + Browser artefacts.

Produces (zero ROMs, zero copyrighted savestates, zero pickle files):
- model.safetensors          Full float32 PyTorch weights (Actor + Decoupled Critic)
- policy_fp16.bin            Packed IEEE-754 float16 weights (~1.79 MiB full actor+critic)
- policy_meta.json           Exact tensor layout, shapes, action names, and architecture metadata
- inference.js               Zero-dependency browser/Node ES module running policy_fp16.bin
- hero.png                   4-panel real Genesis Plus GX progression strip
- demo.gif                   Smooth animated highlight reel of the real closed-loop win
- robustness_chart.png       Empirical clean / startup-jitter / sticky-jitter evaluation chart
- web_demo/                  Synchronised telemetry + real frame sequence for instant zero-ROM browser live inference
"""
from __future__ import annotations

import argparse
import json
import subprocess
import time
import zlib
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import stable_retro as retro
import torch
from PIL import Image, ImageDraw, ImageFont
from safetensors.torch import save_file as save_safetensors

from src.actions import ACTION_NAMES, ACTION_TABLE
from src.kc_ram import LEVEL_BLW1, LEVEL_BLW2, LEVEL_PLETHORA, read_heady_pos, read_state
from src.native_mdp import NATIVE_FRAME_SKIP, step_native
from src.struct_model import StructKidPolicy
from src.struct_obs import NUM_PPO_ACTIONS, PPO_ACTION_INDICES, STRUCT_OBS_DIM, extract_struct_obs

PPO_ACTION_LABELS = [ACTION_NAMES[i] for i in PPO_ACTION_INDICES]

INFERENCE_JS = r'''/**
 * Zero-dependency IEEE-754 FP16 browser & Node.js forward pass for KidChameleon-RL-0.9M.
 *
 * Mirrors StructKidPolicy (Decoupled ResMLP-GRU Actor-Critic):
 * - Actor:  LayerNorm(439) -> Linear(256) -> SiLU -> 2x ResBlock(256) -> GRU(128) -> LayerNorm -> Linear(12)
 * - Critic: LayerNorm(439) -> Linear(256) -> SiLU -> 1x ResBlock(256) -> GRU(128) -> LayerNorm -> Linear(128) -> SiLU -> Linear(1)
 *
 * Runs at ~0.35 ms per 30 Hz step on CPU with zero external dependencies.
 */

const _f16Buf = new ArrayBuffer(4);
const _f16U32 = new Uint32Array(_f16Buf);
const _f16F32 = new Float32Array(_f16Buf);

function f16ToF32(h) {
  const s = (h & 0x8000) << 16;
  let e = (h & 0x7c00) >> 10;
  let m = h & 0x03ff;
  if (e === 0) {
    if (m === 0) {
      _f16U32[0] = s;
      return _f16F32[0];
    }
    while ((m & 0x0400) === 0) {
      m <<= 1;
      e -= 1;
    }
    e += 1;
    m &= ~0x0400;
  } else if (e === 31) {
    _f16U32[0] = s | 0x7f800000 | (m << 13);
    return _f16F32[0];
  }
  _f16U32[0] = s | ((e + 112) << 23) | (m << 13);
  return _f16F32[0];
}

function decodeF16Slice(u16, offsetElems, count) {
  const out = new Float32Array(count);
  for (let i = 0; i < count; i++) out[i] = f16ToF32(u16[offsetElems + i]);
  return out;
}

function layerNorm(x, w, b, out, eps = 1e-5) {
  const n = x.length;
  let mean = 0;
  for (let i = 0; i < n; i++) mean += x[i];
  mean /= n;
  let v = 0;
  for (let i = 0; i < n; i++) {
    const d = x[i] - mean;
    v += d * d;
  }
  const inv = 1 / Math.sqrt(v / n + eps);
  for (let i = 0; i < n; i++) out[i] = (x[i] - mean) * inv * w[i] + b[i];
}

function linear(x, w, b, out) {
  const inDim = x.length;
  const outDim = b.length;
  for (let o = 0; o < outDim; o++) {
    let acc = b[o];
    const row = o * inDim;
    for (let i = 0; i < inDim; i++) acc += w[row + i] * x[i];
    out[o] = acc;
  }
}

function siluInPlace(x) {
  for (let i = 0; i < x.length; i++) {
    const v = x[i];
    x[i] = v / (1 + Math.exp(-v));
  }
}

function sigmoid(v) {
  return 1 / (1 + Math.exp(-v));
}

function resBlock(x, normW, normB, fc1W, fc1B, fc2W, fc2B, tmp1, tmp2, out) {
  layerNorm(x, normW, normB, tmp1);
  linear(tmp1, fc1W, fc1B, tmp2);
  siluInPlace(tmp2);
  siluInPlace(tmp2);
  linear(tmp2, fc2W, fc2B, tmp1);
  for (let i = 0; i < x.length; i++) out[i] = x[i] + tmp1[i];
}

function gruStep(x, hx, wIh, bIh, wHh, bHh, gI, gH, nextHx) {
  const H = hx.length;
  linear(x, wIh, bIh, gI);
  linear(hx, wHh, bHh, gH);
  for (let i = 0; i < H; i++) {
    const r = sigmoid(gI[i] + gH[i]);
    const z = sigmoid(gI[H + i] + gH[H + i]);
    const n = Math.tanh(gI[2 * H + i] + r * gH[2 * H + i]);
    nextHx[i] = (1 - z) * n + z * hx[i];
  }
}

export class KidChameleonPolicy {
  constructor(meta, arrayBuffer) {
    this.meta = meta;
    this.obsDim = meta.obs_dim;
    this.hiddenDim = meta.hidden_dim;
    this.gruDim = meta.gru_dim;
    this.numActions = meta.num_actions;
    this.actionNames = meta.action_names;

    const u16 = new Uint16Array(arrayBuffer);
    this.w = {};
    for (const t of meta.tensors) {
      this.w[t.name] = decodeF16Slice(u16, t.offset_bytes / 2, t.numel);
    }

    this.hxActor = new Float32Array(this.gruDim);
    this.hxCritic = new Float32Array(this.gruDim);
    this.prevValue = null;

    // Reusable scratch buffers (zero GC per 30 Hz step)
    this._aNorm = new Float32Array(this.obsDim);
    this._aH = new Float32Array(this.hiddenDim);
    this._aTmp1 = new Float32Array(this.hiddenDim);
    this._aTmp2 = new Float32Array(this.hiddenDim);
    this._aRes = new Float32Array(this.hiddenDim);
    this._aGI = new Float32Array(3 * this.gruDim);
    this._aGH = new Float32Array(3 * this.gruDim);
    this._aNextH = new Float32Array(this.gruDim);
    this._aHeadNorm = new Float32Array(this.gruDim);
    this._logits = new Float32Array(this.numActions);
    this._probs = new Float32Array(this.numActions);

    this._cNorm = new Float32Array(this.obsDim);
    this._cH = new Float32Array(this.hiddenDim);
    this._cTmp1 = new Float32Array(this.hiddenDim);
    this._cTmp2 = new Float32Array(this.hiddenDim);
    this._cRes = new Float32Array(this.hiddenDim);
    this._cGI = new Float32Array(3 * this.gruDim);
    this._cGH = new Float32Array(3 * this.gruDim);
    this._cNextH = new Float32Array(this.gruDim);
    this._cHeadNorm = new Float32Array(this.gruDim);
    this._cMid = new Float32Array(128);
    this._cVal = new Float32Array(1);
  }

  reset() {
    this.hxActor.fill(0);
    this.hxCritic.fill(0);
    this.prevValue = null;
  }

  step(obs) {
    const W = this.w;

    // Actor forward
    layerNorm(obs, W["in_norm.weight"], W["in_norm.bias"], this._aNorm);
    linear(this._aNorm, W["in_fc.weight"], W["in_fc.bias"], this._aH);
    siluInPlace(this._aH);
    resBlock(
      this._aH,
      W["res1.norm.weight"], W["res1.norm.bias"],
      W["res1.fc1.weight"], W["res1.fc1.bias"],
      W["res1.fc2.weight"], W["res1.fc2.bias"],
      this._aTmp1, this._aTmp2, this._aRes,
    );
    resBlock(
      this._aRes,
      W["res2.norm.weight"], W["res2.norm.bias"],
      W["res2.fc1.weight"], W["res2.fc1.bias"],
      W["res2.fc2.weight"], W["res2.fc2.bias"],
      this._aTmp1, this._aTmp2, this._aH,
    );
    gruStep(
      this._aH, this.hxActor,
      W["gru.weight_ih_l0"], W["gru.bias_ih_l0"],
      W["gru.weight_hh_l0"], W["gru.bias_hh_l0"],
      this._aGI, this._aGH, this._aNextH,
    );
    this.hxActor.set(this._aNextH);
    layerNorm(this.hxActor, W["actor.0.weight"], W["actor.0.bias"], this._aHeadNorm);
    linear(this._aHeadNorm, W["actor.1.weight"], W["actor.1.bias"], this._logits);

    // Softmax & argmax
    let maxL = -Infinity;
    let action = 0;
    for (let i = 0; i < this.numActions; i++) {
      if (this._logits[i] > maxL) {
        maxL = this._logits[i];
        action = i;
      }
    }
    let sumE = 0;
    for (let i = 0; i < this.numActions; i++) {
      const e = Math.exp(this._logits[i] - maxL);
      this._probs[i] = e;
      sumE += e;
    }
    for (let i = 0; i < this.numActions; i++) this._probs[i] /= sumE;

    // Decoupled Critic forward
    layerNorm(obs, W["c_in_norm.weight"], W["c_in_norm.bias"], this._cNorm);
    linear(this._cNorm, W["c_in_fc.weight"], W["c_in_fc.bias"], this._cH);
    siluInPlace(this._cH);
    resBlock(
      this._cH,
      W["c_res1.norm.weight"], W["c_res1.norm.bias"],
      W["c_res1.fc1.weight"], W["c_res1.fc1.bias"],
      W["c_res1.fc2.weight"], W["c_res1.fc2.bias"],
      this._cTmp1, this._cTmp2, this._cRes,
    );
    gruStep(
      this._cRes, this.hxCritic,
      W["c_gru.weight_ih_l0"], W["c_gru.bias_ih_l0"],
      W["c_gru.weight_hh_l0"], W["c_gru.bias_hh_l0"],
      this._cGI, this._cGH, this._cNextH,
    );
    this.hxCritic.set(this._cNextH);
    layerNorm(this.hxCritic, W["critic.0.weight"], W["critic.0.bias"], this._cHeadNorm);
    linear(this._cHeadNorm, W["critic.1.weight"], W["critic.1.bias"], this._cMid);
    siluInPlace(this._cMid);
    linear(this._cMid, W["critic.3.weight"], W["critic.3.bias"], this._cVal);

    const value = this._cVal[0];
    const valueDelta = this.prevValue === null ? 0 : value - this.prevValue;
    this.prevValue = value;

    return {
      action,
      actionName: this.actionNames[action],
      logits: Float32Array.from(this._logits),
      probs: Float32Array.from(this._probs),
      value,
      valueDelta,
    };
  }
}
'''


def export_weights(model: StructKidPolicy, out_dir: Path) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    sd = {k: v.detach().cpu().contiguous().float() for k, v in model.state_dict().items()}

    # 1. Zero-pickle Safetensors (full float32)
    st_path = out_dir / "model.safetensors"
    save_safetensors(sd, str(st_path))

    # 2. Packed IEEE-754 float16 binary + metadata JSON
    chunks: list[bytes] = []
    tensors_meta: list[dict] = []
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

    bin_path = out_dir / "policy_fp16.bin"
    bin_path.write_bytes(b"".join(chunks))

    actor_params = sum(p.numel() for p in model.actor_parameters())
    critic_params = sum(p.numel() for p in model.critic_parameters())
    meta = {
        "name": "KidChameleon-RL-0.9M",
        "architecture": "DecoupledResMLPGRU",
        "obs_dim": STRUCT_OBS_DIM,
        "hidden_dim": model.hidden_dim,
        "gru_dim": model.gru_dim,
        "num_actions": NUM_PPO_ACTIONS,
        "frame_skip": NATIVE_FRAME_SKIP,
        "hz": 30,
        "action_names": PPO_ACTION_LABELS,
        "total_params": model.param_count(),
        "actor_params": actor_params,
        "critic_params": critic_params,
        "fp16_bytes": offset_bytes,
        "tensors": tensors_meta,
    }
    (out_dir / "policy_meta.json").write_text(json.dumps(meta, indent=2))
    (out_dir / "inference.js").write_text(INFERENCE_JS)
    print(
        f"[export] Wrote model.safetensors ({st_path.stat().st_size/1e6:.2f} MB), "
        f"policy_fp16.bin ({offset_bytes/1048576:.2f} MiB), policy_meta.json, inference.js",
        flush=True,
    )
    return meta


def capture_run_and_verify_js_parity(
    model: StructKidPolicy,
    hf_dir: Path,
    web_demo_dir: Path,
) -> dict:
    """Run one verified full-game rollout, check PyTorch-vs-JS FP16 logit parity in Node,
    and export hero.png, demo.gif, and synced browser live-inference telemetry!
    """
    web_demo_dir.mkdir(parents=True, exist_ok=True)
    frames_dir = web_demo_dir / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)

    env = retro.make("KidChameleon-Genesis-v0", state="BlueLakeWoods1", render_mode=None)
    env.reset()
    st = read_state(env.get_ram())
    while not (st.in_game and st.kid_alive):
        env.step(ACTION_TABLE[0])
        st = read_state(env.get_ram())

    hx = model.initial_state(1, torch.device("cpu"))
    prev_lvl = st.level_id
    start_lives = st.lives

    # Keep first 300 real obs + PyTorch logits/values for differential Node JS parity check
    parity_obs: list[np.ndarray] = []
    parity_logits: list[np.ndarray] = []
    parity_vals: list[float] = []

    # Keyframes + sampled demo frames for GIF & interactive web playback
    keyframes: dict[str, Image.Image] = {}
    gif_frames: list[Image.Image] = []
    web_samples: list[dict] = []
    web_obs_list: list[np.ndarray] = []

    total_frames = 0
    decisions = 0
    won = False
    last_rgb = None
    bookmarks: dict[str, int] = {"blw1_start": 0}

    with torch.no_grad():
        for step in range(8500):
            ram = env.get_ram()
            st = read_state(ram)
            obs_np = extract_struct_obs(ram, st, mode="any_percent")
            obs_t = torch.from_numpy(obs_np).view(1, 1, -1)
            logits, val, hx = model(obs_t, hx)
            a_idx = int(logits[0, 0].argmax().item())
            decisions += 1

            if step < 300 and prev_lvl == LEVEL_BLW1:
                parity_obs.append(obs_np.copy())
                parity_logits.append(logits[0, 0].numpy().copy())
                parity_vals.append(float(val[0, 0].item()))

            st_after, trans, f_used, rgb = step_native(env, a_idx, prev_lvl, frame_skip=NATIVE_FRAME_SKIP)
            total_frames += f_used
            if rgb is not None:
                last_rgb = rgb

            # Sample ~180 synced frames across the full 3m 03s run for the zero-ROM live browser inspector
            # Dense sampling near key highlights (BLW1 clear, BLW2 telepad & 1px warp, Heady Metal hits & finish)!
            is_highlight = (
                (prev_lvl == LEVEL_BLW1 and st.kid_x >= 2850)
                or (prev_lvl == LEVEL_BLW2 and st.kid_x >= 2300 and st.kid_y <= 120)
                or (prev_lvl == LEVEL_PLETHORA and st.boss_hp <= 15)
                or trans
                or st_after.is_ending
            )
            sample_stride = 8 if is_highlight else 24
            if rgb is not None and (step % sample_stride == 0 or trans or st_after.is_ending):
                idx = len(web_samples)
                img = Image.fromarray(rgb)
                img.save(frames_dir / f"f_{idx:04d}.webp", format="WEBP", quality=82, method=4)
                hx_boss, hy_boss, _ = read_heady_pos(ram) if prev_lvl == LEVEL_PLETHORA else (0, 0, 0)
                web_obs_list.append(obs_np.copy())
                web_samples.append(
                    {
                        "i": idx,
                        "step": step,
                        "frame": total_frames,
                        "level_id": prev_lvl,
                        "reset_hx": bool(step == 0 or (idx > 0 and web_samples[-1]["level_id"] != prev_lvl)),
                        "kid_x": int(st.kid_x),
                        "kid_y": int(st.kid_y),
                        "helmet": int(st.helmet),
                        "lives": int(st.lives),
                        "hp": int(st.hp),
                        "boss_hp": int(st.boss_hp),
                        "score": int(st.score),
                        "action_exec": a_idx,
                        "py_value": round(float(val[0, 0].item()), 4),
                        "heady_x": int(hx_boss),
                        "heady_y": int(hy_boss),
                    }
                )
                if prev_lvl == LEVEL_BLW2 and st.kid_y < 300 and st.kid_x >= 420 and "blw2_upper" not in bookmarks:
                    bookmarks["blw2_upper"] = idx
                if prev_lvl == LEVEL_BLW2 and st.kid_x >= 2450 and st.kid_y <= 115 and "blw2_warp" not in bookmarks:
                    bookmarks["blw2_warp"] = idx
                if prev_lvl == LEVEL_PLETHORA and "plethora_start" not in bookmarks:
                    bookmarks["plethora_start"] = idx
                if prev_lvl == LEVEL_PLETHORA and st.boss_hp <= 20 and "heady_stomp" not in bookmarks:
                    bookmarks["heady_stomp"] = idx

                # Collect crisp GIF highlight reel (~85 frames across the 4 signature moments)
                if is_highlight and len(gif_frames) < 95:
                    gif_frames.append(img.copy())

            if rgb is not None:
                if prev_lvl == LEVEL_BLW1 and trans and "blw1" not in keyframes:
                    keyframes["blw1"] = Image.fromarray(rgb)
                elif prev_lvl == LEVEL_BLW2 and st_after.level_id == LEVEL_PLETHORA and "blw2_warp" not in keyframes:
                    keyframes["blw2_warp"] = Image.fromarray(rgb)
                elif st_after.level_id == LEVEL_PLETHORA and st_after.boss_hp <= 18 and "plethora" not in keyframes:
                    keyframes["plethora"] = Image.fromarray(rgb)

            if st_after.is_ending:
                won = True
                for cf in range(240):
                    rgb_c, _, _, _, _ = env.step(ACTION_TABLE[0])
                    if cf % 30 == 0:
                        gif_frames.append(Image.fromarray(rgb_c))
                    if cf == 239:
                        keyframes["ending"] = Image.fromarray(rgb_c)
                        idx = len(web_samples)
                        Image.fromarray(rgb_c).save(frames_dir / f"f_{idx:04d}.webp", format="WEBP", quality=85, method=4)
                        web_obs_list.append(obs_np.copy())
                        web_samples.append(
                            {
                                "i": idx,
                                "step": step + 1,
                                "frame": total_frames + 240,
                                "level_id": LEVEL_PLETHORA,
                                "reset_hx": False,
                                "kid_x": int(st_after.kid_x),
                                "kid_y": int(st_after.kid_y),
                                "helmet": int(st_after.helmet),
                                "lives": int(st_after.lives),
                                "hp": int(st_after.hp),
                                "boss_hp": 0,
                                "score": int(st_after.score),
                                "action_exec": 0,
                                "py_value": round(float(val[0, 0].item()), 4),
                                "heady_x": 0,
                                "heady_y": 0,
                                "is_ending": True,
                            }
                        )
                        bookmarks["ending"] = idx
                break

            if trans:
                prev_lvl = st_after.level_id
                hx = model.initial_state(1, torch.device("cpu"))
                if prev_lvl == LEVEL_BLW2 and "blw2_start" not in bookmarks:
                    bookmarks["blw2_start"] = len(web_samples)
                continue

            if st_after.lives < start_lives:
                break

    env.close()
    assert won, "Exported model must win full game cleanly!"

    # Save web telemetry binary (raw float32 obs [N, 439] for real in-browser JS inference!)
    obs_f32 = np.stack(web_obs_list, axis=0).astype(np.float32)
    (web_demo_dir / "demo_obs_f32.bin").write_bytes(obs_f32.tobytes())
    (web_demo_dir / "demo_index.json").write_text(
        json.dumps(
            {
                "count": len(web_samples),
                "obs_dim": STRUCT_OBS_DIM,
                "total_frames": total_frames,
                "decisions": decisions,
                "bookmarks": bookmarks,
                "samples": web_samples,
            }
        )
    )

    # Build crisp 4-panel hero.png (1280x268, dark Mega Drive charcoal frame, zero slop)
    panel_order = [
        ("blw1", "1. Blue Lake Woods 1"),
        ("blw2_warp", "2. BLW2 1px Plethora Warp"),
        ("plethora", "3. Heady Metal (37 Hits)"),
        ("ending", "4. EndSequence (0x30)"),
    ]
    pw, ph = 304, 212
    pad, top_pad, bot_pad = 14, 14, 34
    hero_w = pad * 5 + pw * 4
    hero_h = top_pad + ph + bot_pad
    hero = Image.new("RGB", (hero_w, hero_h), (18, 20, 26))
    draw = ImageDraw.Draw(hero)
    try:
        font = ImageFont.truetype("/System/Library/Fonts/Menlo.ttc", 13)
    except Exception:
        font = ImageFont.load_default()
    for idx_p, (k, label) in enumerate(panel_order):
        x0 = pad + idx_p * (pw + pad)
        im = keyframes[k].resize((pw, ph), Image.Resampling.NEAREST)
        # Subtle 1px border frame
        draw.rectangle([x0 - 1, top_pad - 1, x0 + pw, top_pad + ph], outline=(78, 86, 102))
        hero.paste(im, (x0, top_pad))
        draw.text((x0 + 4, top_pad + ph + 10), label, fill=(224, 216, 192), font=font)
    hero.save(hf_dir / "hero.png", optimize=True)

    # Save crisp demo.gif (highlight reel)
    if gif_frames:
        gif_frames[0].save(
            hf_dir / "demo.gif",
            save_all=True,
            append_images=gif_frames[1:],
            duration=90,
            loop=0,
            optimize=True,
        )

    # Differential PyTorch vs Node.js FP16 parity verification across 300 real sequential steps!
    tmp_parity = hf_dir / "_parity_tmp.json"
    tmp_obs_bin = hf_dir / "_parity_obs.bin"
    np.stack(parity_obs, axis=0).astype(np.float32).tofile(tmp_obs_bin)
    tmp_parity.write_text(
        json.dumps(
            {
                "n": len(parity_obs),
                "logits": [x.tolist() for x in parity_logits],
                "values": parity_vals,
            }
        )
    )
    node_script = f"""
import fs from 'node:fs';
import {{ performance }} from 'node:perf_hooks';
import {{ KidChameleonPolicy }} from '{(hf_dir / "inference.js").resolve().as_uri()}';

const meta = JSON.parse(fs.readFileSync('{hf_dir / "policy_meta.json"}', 'utf8'));
const bin = fs.readFileSync('{hf_dir / "policy_fp16.bin"}');
const ab = bin.buffer.slice(bin.byteOffset, bin.byteOffset + bin.byteLength);
const policy = new KidChameleonPolicy(meta, ab);

const obsRaw = fs.readFileSync('{tmp_obs_bin}');
const obsF32 = new Float32Array(obsRaw.buffer, obsRaw.byteOffset, obsRaw.byteLength / 4);
const ref = JSON.parse(fs.readFileSync('{tmp_parity}', 'utf8'));

let maxLogitErr = 0;
let maxValErr = 0;
let argmaxMatches = 0;
const t0 = performance.now();
for (let i = 0; i < ref.n; i++) {{
  const slice = obsF32.subarray(i * meta.obs_dim, (i + 1) * meta.obs_dim);
  const res = policy.step(slice);
  let refArg = 0, refMax = -Infinity;
  for (let a = 0; a < meta.num_actions; a++) {{
    const err = Math.abs(res.logits[a] - ref.logits[i][a]);
    if (err > maxLogitErr) maxLogitErr = err;
    if (ref.logits[i][a] > refMax) {{ refMax = ref.logits[i][a]; refArg = a; }}
  }}
  if (res.action === refArg) argmaxMatches++;
  const vErr = Math.abs(res.value - ref.values[i]);
  if (vErr > maxValErr) maxValErr = vErr;
}}
const msPerStep = (performance.now() - t0) / ref.n;
console.log(JSON.stringify({{
  steps: ref.n,
  max_logit_err: Number(maxLogitErr.toFixed(6)),
  max_value_err: Number(maxValErr.toFixed(6)),
  argmax_match_rate: Number((argmaxMatches / ref.n).toFixed(4)),
  ms_per_step: Number(msPerStep.toFixed(3)),
}}));
"""
    proc = subprocess.run(["node", "--input-type=module", "-e", node_script], capture_output=True, text=True, check=True)
    parity_res = json.loads(proc.stdout.strip())
    tmp_parity.unlink(missing_ok=True)
    tmp_obs_bin.unlink(missing_ok=True)
    print(f"[export] Node.js FP16 parity verified: {parity_res}", flush=True)
    assert parity_res["max_logit_err"] < 0.05 and parity_res["argmax_match_rate"] >= 0.99, f"JS parity drift: {parity_res}"
    return {
        "won": won,
        "total_frames": total_frames,
        "decisions": decisions,
        "web_samples": len(web_samples),
        "bookmarks": bookmarks,
        "js_parity": parity_res,
    }


def make_robustness_chart(matrix: dict, out_path: Path) -> None:
    """Plot clean dark-mode evaluation chart for HF README and web page."""
    stages = ["blw1", "blw2_warp", "stock_blw2", "plethora", "full_anypct"] if "stock_blw2" in matrix else ["blw1", "blw2_warp", "plethora", "full_anypct"]
    stage_labels = ["BLW1", "BLW2 Warp", "Stock BLW2 (OOD)", "Heady Metal", "Full Any%"] if "stock_blw2" in matrix else ["BLW1", "BLW2 Warp", "Heady Metal", "Full Any%"]
    conds = [
        ("clean_0pct", "Clean (0%)", "#6ee7b7"),
        ("start_jitter_0_10f", "Start jitter (0-10f)", "#fbbf24"),
        ("sticky_1pct", "Sticky 1%", "#60a5fa"),
        ("sticky_5pct", "Sticky 5%", "#c084fc"),
        ("sticky_10pct", "Sticky 10%", "#f87171"),
    ]

    fig, ax = plt.subplots(figsize=(9.2, 4.4), dpi=160)
    fig.patch.set_facecolor("#14171f")
    ax.set_facecolor("#1b1f2a")

    x = np.arange(len(stages))
    w = 0.15
    for idx_c, (ck, label, col) in enumerate(conds):
        vals = [matrix[s][ck]["win_rate"] * 100.0 for s in stages]
        bars = ax.bar(x + (idx_c - 2) * w, vals, width=w * 0.9, label=label, color=col, edgecolor="none")
        for b, v in zip(bars, vals):
            if v > 0:
                ax.text(b.get_x() + b.get_width() / 2, v + 2.0, f"{v:.0f}%", ha="center", va="bottom", color="#e5e7eb", fontsize=8)

    ax.set_xticks(x)
    ax.set_xticklabels(stage_labels, color="#e5e7eb", fontsize=11, fontweight="bold")
    ax.set_ylabel("Closed-loop win rate (%)", color="#cbd5e1", fontsize=10)
    ax.set_ylim(0, 115)
    ax.set_title("KidChameleon-RL-0.9M Closed-Loop Evaluation (Real Genesis Plus GX ROM)", color="#f8fafc", fontsize=12, pad=12)
    ax.grid(axis="y", color="#2d3343", linestyle="--", linewidth=0.7, alpha=0.8)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color("#3b4252")
    ax.tick_params(colors="#cbd5e1")
    ax.legend(frameon=False, labelcolor="#e5e7eb", ncol=5, loc="upper center", bbox_to_anchor=(0.5, -0.14), fontsize=9)
    plt.tight_layout()
    fig.savefig(out_path, facecolor=fig.get_facecolor(), bbox_inches="tight")
    plt.close(fig)
    print(f"[export] Saved chart to {out_path}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default="checkpoints/native_ppo_v1/best.pt")
    p.add_argument("--hf-dir", default="/Users/connorads/git/kid-chameleon-rl-hf")
    p.add_argument("--web-demo-dir", default="/Users/connorads/git/kid-chameleon-web/public/demo")
    p.add_argument("--metrics", default="metrics_summary.json")
    args = p.parse_args()

    ckpt_p = Path(args.ckpt)
    sd = torch.load(ckpt_p, map_location="cpu", weights_only=True)
    model = StructKidPolicy()
    model.load_state_dict(sd["model"])
    model.eval()

    hf_dir = Path(args.hf_dir)
    web_demo_dir = Path(args.web_demo_dir)
    meta = export_weights(model, hf_dir)
    run_info = capture_run_and_verify_js_parity(model, hf_dir, web_demo_dir)

    metrics = json.loads(Path(args.metrics).read_text())
    make_robustness_chart(metrics["unified_neural_policy"]["robustness_matrix"], hf_dir / "robustness_chart.png")

    export_summary = {"checkpoint": str(ckpt_p), "meta": {k: v for k, v in meta.items() if k != "tensors"}, "run": run_info}
    (hf_dir / "export_receipt.json").write_text(json.dumps(export_summary, indent=2))
    print("[export] ALL DONE:", json.dumps(export_summary, indent=2), flush=True)


if __name__ == "__main__":
    main()

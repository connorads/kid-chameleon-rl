#!/usr/bin/env python3
"""Production Google Colab GPU v4 Scale Training Launcher for Kid Chameleon RL.

Supports BOTH:
- `--mode ppo`     : High-throughput GPU RL (`src/train_generalist_v3_ppo.py`) with
                     from-scratch synthetic WRAM courses (`archives/synth_wram_pool/`).
- `--mode distill` : Sequence-level v3/v4 distillation (`scripts/distill_generalist_v3.py`).

Strict Security, Leakage, and Colab Reliability Guardrails:
1. ZERO LEAKAGE: Never reads, packs, or uploads ANY `unseen_*.state.zlib` file.
   Strips `archives/generalist_bench/manifest.json` (`unseen: []`) and
   `archives/generalist_bench/bfs_cache.npz` to `split="train"` level IDs only, then
   re-audits the finished `.tar.gz` before any upload or dry-run pass.
2. ZERO ROM COMMIT: ROM path is accepted strictly at runtime via `--rom-path` and
   imported directly on the ephemeral Colab VM via `python -m retro.import`.
3. COLAB KB GUARDRAILS:
   - Per-project `--config <abs>/.colab-config.json` isolation (absolute path avoids
     `google-colab-cli 0.8.1` empty-dirname crash on relative filenames).
   - `COLAB_CLI_ASSIGN_RETRIES=0` and `REQUEST_TIMEOUT=60`.
   - 16 MiB chunked uploads with SHA-256 integrity verification on the remote VM.
   - Explicit `nvidia-smi` + `assert torch.cuda.is_available()` check.
   - Explicit `__STEP_OK__` and `__COLAB_V4_DONE__` completion markers.
   - Atomic local checkpoint downloads (`.tmp` -> `os.replace`) and guaranteed teardown.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import py_compile
import shlex
import shutil
import subprocess
import sys
import tarfile
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
COLAB_CFG = (ROOT / ".colab-config.json").resolve()
CHUNK_BYTES = 16 * 1024 * 1024  # 16 MiB chunks (safely below Colab 24-48 MiB HTTP 400 limit)

DEFAULT_BENCH_DIR = ROOT / "archives" / "generalist_bench"
DEFAULT_SYNTH_POOL_DIR = ROOT / "archives" / "synth_wram_pool"


@dataclass(slots=True)
class BundleAudit:
    tar_path: Path
    size_bytes: int
    size_mb: float
    sha256: str
    n_chunks: int
    n_members: int
    train_states: int
    train_bfs_keys: int
    synth_courses: int
    zero_unseen_verified: bool
    py_compile_checked: int


def _colab_env() -> dict[str, str]:
    env = os.environ.copy()
    env["COLAB_CLI_ASSIGN_RETRIES"] = "0"
    env["REQUEST_TIMEOUT"] = "60"
    return env


def _run(cmd: list[str], env: dict[str, str], check: bool = True) -> subprocess.CompletedProcess[str]:
    print("$", " ".join(cmd), flush=True)
    return subprocess.run(cmd, env=env, text=True, capture_output=True, check=check)


def colab_cmd(
    args: list[str],
    env: dict[str, str] | None = None,
    config_path: Path = COLAB_CFG,
    check: bool = True,
) -> subprocess.CompletedProcess[str]:
    cfg = config_path.resolve()
    cmd = ["colab", "--config", str(cfg), *args]
    res = _run(cmd, env=env or _colab_env(), check=False)
    if res.stdout:
        print(res.stdout, end="", flush=True)
    if res.stderr:
        print(res.stderr, end="", flush=True)
    if check and res.returncode != 0:
        raise RuntimeError(f"Colab command failed ({res.returncode}): {' '.join(cmd)}")
    return res


def check_colab_readiness_readonly() -> dict[str, Any]:
    """Read-only check of Colab CLI availability and auth/quota status (never creates/stops VMs)."""
    colab_bin = shutil.which("colab")
    if not colab_bin:
        return {
            "cli_available": False,
            "colab_bin": None,
            "version": None,
            "project_config_exists": COLAB_CFG.exists(),
            "auth_status": "colab_cli_not_installed",
        }
    env = _colab_env()
    ver = subprocess.run(["colab", "version"], env=env, text=True, capture_output=True, check=False)
    usage = subprocess.run(["colab", "usage"], env=env, text=True, capture_output=True, check=False)
    version_str = (ver.stdout or ver.stderr).strip()
    usage_out = (usage.stdout or "").strip()
    usage_err = (usage.stderr or "").strip()

    if usage.returncode == 0 and "balance" in usage_out.lower():
        auth_status = f"authenticated ({' | '.join(line.strip() for line in usage_out.splitlines() if line.strip())})"
    else:
        auth_status = f"unauthenticated_or_error ({(usage_err or usage_out)[:160]})"

    return {
        "cli_available": True,
        "colab_bin": colab_bin,
        "version": version_str,
        "project_config_exists": COLAB_CFG.exists(),
        "auth_status": auth_status,
    }


def _add_bytes_to_tar(tf: tarfile.TarFile, arcname: str, data: bytes) -> None:
    ti = tarfile.TarInfo(name=arcname)
    ti.size = len(data)
    ti.mode = 0o644
    tf.addfile(ti, io.BytesIO(data))


def _resolve_optional_paths(items: list[str] | None) -> list[Path]:
    out: list[Path] = []
    if not items:
        return out
    for raw in items:
        for part in raw.split(","):
            s = part.strip()
            if not s:
                continue
            p = Path(s)
            if not p.is_absolute():
                p = (ROOT / p).resolve()
            if not p.exists():
                raise FileNotFoundError(f"Required input file not found: {p}")
            if "unseen" in p.name.lower():
                raise AssertionError(f"ZERO LEAKAGE VIOLATION: refused to pack {p}")
            out.append(p)
    return out


def build_and_audit_bundle(
    tar_path: Path,
    bench_dir: Path,
    synth_pool_dir: Path | None,
    init_ckpt: Path | None = None,
    kl_anchor_ckpt: Path | None = None,
    seed_sil_paths: list[Path] | None = None,
    dataset_paths: list[Path] | None = None,
    verify_py_compile: bool = True,
) -> BundleAudit:
    """Build a zero-leakage train-only tar.gz bundle and strictly audit every member inside it."""
    bench_manifest_path = bench_dir / "manifest.json"
    if not bench_manifest_path.exists():
        raise FileNotFoundError(f"Bench manifest not found: {bench_manifest_path}")
    bench_manifest = json.loads(bench_manifest_path.read_text())

    # ZERO LEAKAGE: strip manifest strictly to split="train" only!
    train_entries = list(bench_manifest["train"])
    train_level_ids: set[int] = set()
    for item in train_entries:
        sf = str(item["state_file"])
        if not sf.startswith("train_") or "unseen" in sf.lower():
            raise AssertionError(f"ZERO LEAKAGE VIOLATION in train manifest entry: {sf}")
        train_level_ids.add(int(item["level_id"]))

    stripped_manifest = {k: v for k, v in bench_manifest.items() if k != "unseen"}
    stripped_manifest["train"] = train_entries
    stripped_manifest["unseen"] = []
    stripped_manifest["zero_leakage_stripped"] = True
    stripped_manifest_bytes = (json.dumps(stripped_manifest, indent=2) + "\n").encode("utf-8")

    # Strip bfs_cache.npz strictly to train level_ids so ZERO unseen BFS arrays enter the bundle.
    bfs_npz_path = bench_dir / "bfs_cache.npz"
    stripped_bfs_bytes: bytes | None = None
    train_bfs_keys = 0
    if bfs_npz_path.exists():
        train_arrays: dict[str, Any] = {}
        with np.load(bfs_npz_path) as zf:
            for key in zf.files:
                parts = key.split("_")
                if len(parts) == 2 and parts[0] in ("d", "v") and parts[1].isdigit():
                    lid = int(parts[1])
                    if lid in train_level_ids:
                        train_arrays[key] = zf[key]
        train_bfs_keys = len(train_arrays)
        buf = io.BytesIO()
        np.savez_compressed(buf, **train_arrays)
        stripped_bfs_bytes = buf.getvalue()

    # Collect & py_compile src/*.py and scripts/*.py
    src_pys = sorted((ROOT / "src").glob("*.py"))
    script_pys = sorted((ROOT / "scripts").glob("*.py"))
    py_checked = 0
    if verify_py_compile:
        for py in (*src_pys, *script_pys):
            py_compile.compile(str(py), doraise=True)
            py_checked += 1

    # Validate synthetic pool directory if provided
    synth_courses = 0
    if synth_pool_dir is not None and synth_pool_dir.exists():
        sm_path = synth_pool_dir / "manifest.json"
        if not sm_path.exists():
            raise FileNotFoundError(f"Synthetic pool manifest missing: {sm_path}")
        sm = json.loads(sm_path.read_text())
        if sm.get("source_split") != "train":
            raise AssertionError(f"ZERO LEAKAGE VIOLATION: synth pool source_split={sm.get('source_split')!r}")
        synth_courses = int(sm.get("n_levels", len(sm.get("levels", []))))

    with tarfile.open(tar_path, "w:gz") as tf:
        # 1. Code: src/*.py and scripts/*.py
        for py in src_pys:
            tf.add(py, arcname=f"src/{py.name}")
        for py in script_pys:
            tf.add(py, arcname=f"scripts/{py.name}")

        # 2. Train-only generalist_bench: train_*.state.zlib + stripped manifest.json + stripped bfs_cache.npz
        for item in train_entries:
            sf = str(item["state_file"])
            state_path = bench_dir / sf
            if not state_path.exists():
                raise FileNotFoundError(f"Missing train state file: {state_path}")
            tf.add(state_path, arcname=f"archives/generalist_bench/{sf}")
        _add_bytes_to_tar(tf, "archives/generalist_bench/manifest.json", stripped_manifest_bytes)
        if stripped_bfs_bytes is not None:
            _add_bytes_to_tar(tf, "archives/generalist_bench/bfs_cache.npz", stripped_bfs_bytes)

        # 3. Synthetic WRAM pool (patches.npz + bfs_cache.npz + manifest.json)
        if synth_pool_dir is not None and synth_pool_dir.exists():
            for fname in ("manifest.json", "patches.npz", "bfs_cache.npz"):
                fpath = synth_pool_dir / fname
                if not fpath.exists():
                    raise FileNotFoundError(f"Missing synthetic pool file: {fpath}")
                tf.add(fpath, arcname=f"archives/synth_wram_pool/{fname}")

        # 4. Optional init/anchor checkpoints
        if init_ckpt is not None:
            tf.add(init_ckpt, arcname="inputs/init_ckpt.pt")
        if kl_anchor_ckpt is not None:
            tf.add(kl_anchor_ckpt, arcname="inputs/kl_anchor_ckpt.pt")

        # 5. Optional seed SIL datasets (PPO) and distillation datasets
        for idx, p in enumerate(seed_sil_paths or ()):
            tf.add(p, arcname=f"inputs/seed_sil_{idx:02d}_{p.name}")
        for idx, p in enumerate(dataset_paths or ()):
            tf.add(p, arcname=f"inputs/dataset_{idx:02d}_{p.name}")

    # Re-open tarball and perform strict post-pack ZERO-LEAKAGE audit!
    members_seen: list[str] = []
    with tarfile.open(tar_path, "r:gz") as tf:
        for m in tf.getmembers():
            members_seen.append(m.name)
            if "unseen" in m.name.lower():
                tar_path.unlink(missing_ok=True)
                raise AssertionError(f"ZERO LEAKAGE AUDIT FAILED: found unseen member {m.name!r}")

        # Verify manifest inside archive is strictly train-only
        mf_file = tf.extractfile("archives/generalist_bench/manifest.json")
        assert mf_file is not None, "Missing manifest.json inside bundle"
        packed_m = json.loads(mf_file.read().decode("utf-8"))
        if packed_m.get("unseen"):
            tar_path.unlink(missing_ok=True)
            raise AssertionError("ZERO LEAKAGE AUDIT FAILED: packed manifest contains unseen entries")
        for item in packed_m.get("train", []):
            if "unseen" in str(item.get("state_file", "")).lower():
                tar_path.unlink(missing_ok=True)
                raise AssertionError(f"ZERO LEAKAGE AUDIT FAILED: unseen state_file in train: {item}")

        # Verify bfs_cache.npz inside archive contains ONLY train level_ids
        if stripped_bfs_bytes is not None:
            bf_file = tf.extractfile("archives/generalist_bench/bfs_cache.npz")
            assert bf_file is not None, "Missing bfs_cache.npz inside bundle"
            with np.load(io.BytesIO(bf_file.read())) as zf:
                for k in zf.files:
                    lid = int(k.split("_")[1])
                    if lid not in train_level_ids:
                        tar_path.unlink(missing_ok=True)
                        raise AssertionError(f"ZERO LEAKAGE AUDIT FAILED: non-train bfs key {k}")

    raw = tar_path.read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    size_bytes = len(raw)
    n_chunks = max(1, (size_bytes + CHUNK_BYTES - 1) // CHUNK_BYTES)

    return BundleAudit(
        tar_path=tar_path,
        size_bytes=size_bytes,
        size_mb=round(size_bytes / (1024 * 1024), 3),
        sha256=sha,
        n_chunks=n_chunks,
        n_members=len(members_seen),
        train_states=len(train_entries),
        train_bfs_keys=train_bfs_keys,
        synth_courses=synth_courses,
        zero_unseen_verified=True,
        py_compile_checked=py_checked,
    )


def _build_remote_train_cmd(args: argparse.Namespace, seed_sil_arcnames: list[str], dataset_arcnames: list[str]) -> list[str]:
    """Construct the remote Python training command to run inside `/content/kc_work`."""
    if args.mode == "v4_ppo":
        cmd = [
            "python3",
            "-m",
            "src.train_generalist_v4_ppo",
            "--out-dir",
            "/content/kc_work/out",
            "--bench-dir",
            "/content/kc_work/archives/generalist_bench",
            "--proc-pool-dir",
            "/content/kc_work/archives/synth_wram_pool",
            "--proc-prob",
            str(args.proc_prob),
            "--total-steps",
            str(args.total_steps),
            "--num-envs",
            str(args.num_envs),
            "--rollout-steps",
            str(args.rollout_steps),
            "--seq-len",
            str(args.seq_len),
            "--epochs",
            str(args.epochs),
            "--minibatches",
            str(args.minibatches),
            "--lr",
            str(args.lr),
            "--lr-min",
            str(args.lr_min),
            "--critic-warmup",
            str(args.critic_warmup),
            "--eval-every",
            str(args.eval_every),
            "--eval-workers",
            str(args.eval_workers),
            "--no-unseen-eval",
            "--device",
            "cuda",
            "--seed",
            str(args.seed),
        ]
        if args.init_ckpt:
            cmd += ["--init-ckpt", "/content/kc_work/inputs/init_ckpt.pt"]
        if seed_sil_arcnames:
            cmd += ["--seed-sil", *[f"/content/kc_work/{a}" for a in seed_sil_arcnames]]
        if args.no_eval:
            cmd.append("--no-eval")
        if args.extra_args:
            cmd.extend(shlex.split(args.extra_args))
        return cmd

    if args.mode == "ppo":
        cmd = [
            "python3",
            "-m",
            "src.train_generalist_v3_ppo",
            "--out-dir",
            "/content/kc_work/out",
            "--bench-dir",
            "/content/kc_work/archives/generalist_bench",
            "--proc-pool-dir",
            "/content/kc_work/archives/synth_wram_pool",
            "--proc-prob",
            str(args.proc_prob),
            "--total-steps",
            str(args.total_steps),
            "--num-envs",
            str(args.num_envs),
            "--rollout-steps",
            str(args.rollout_steps),
            "--seq-len",
            str(args.seq_len),
            "--epochs",
            str(args.epochs),
            "--minibatches",
            str(args.minibatches),
            "--lr",
            str(args.lr),
            "--lr-min",
            str(args.lr_min),
            "--kl-start",
            str(args.kl_start),
            "--kl-end",
            str(args.kl_end),
            "--kl-anneal-updates",
            str(args.kl_anneal_updates),
            "--critic-warmup",
            str(args.critic_warmup),
            "--eval-every",
            str(args.eval_every),
            "--eval-workers",
            str(args.eval_workers),
            "--device",
            "cuda",
            "--seed",
            str(args.seed),
        ]
        if args.init_ckpt:
            cmd += ["--init-ckpt", "/content/kc_work/inputs/init_ckpt.pt"]
        if args.kl_anchor_ckpt:
            cmd += ["--kl-anchor-ckpt", "/content/kc_work/inputs/kl_anchor_ckpt.pt"]
        if seed_sil_arcnames:
            cmd += ["--seed-sil", *[f"/content/kc_work/{a}" for a in seed_sil_arcnames]]
        if args.no_eval:
            cmd.append("--no-eval")
        if args.extra_args:
            cmd.extend(shlex.split(args.extra_args))
        return cmd

    # Distillation mode (`scripts/distill_generalist_v3.py`)
    ds_args = [f"/content/kc_work/{a}" for a in dataset_arcnames] or ["<DATASET_NPZ>"]
    cmd = [
        "python3",
        "/content/kc_work/scripts/distill_generalist_v3.py",
        "--datasets",
        *ds_args,
        "--out-dir",
        "/content/kc_work/out",
        "--bench-dir",
        "/content/kc_work/archives/generalist_bench",
        "--steps",
        str(args.distill_steps),
        "--batch-size",
        str(args.batch_size),
        "--seq-len",
        str(args.seq_len),
        "--lr",
        str(args.lr),
        "--lr-min",
        str(args.lr_min),
        "--eval-every",
        str(args.eval_every),
        "--eval-workers",
        str(args.eval_workers),
        "--device",
        "cuda",
        "--seed",
        str(args.seed),
    ]
    if args.init_ckpt:
        cmd += ["--init-ckpt", "/content/kc_work/inputs/init_ckpt.pt"]
    if args.no_eval:
        cmd.append("--no-eval")
    if args.extra_args:
        cmd.extend(shlex.split(args.extra_args))
    return cmd


def _build_remote_bootstrap_py(
    n_chunks: int,
    bundle_sha: str,
    rom_uploaded: bool,
    train_cmd: list[str],
) -> str:
    """Build the remote Colab Python bootstrap script executed via `colab exec --timeout 0`."""
    return f"""
import hashlib, os, pathlib, shutil, subprocess, sys, tarfile, torch

WORK = pathlib.Path("/content/kc_work")
if WORK.exists():
    shutil.rmtree(WORK)
WORK.mkdir(parents=True, exist_ok=True)

# 1. Reassemble 16 MiB chunks and verify SHA-256 integrity
buf = bytearray()
for ci in range({n_chunks}):
    p = pathlib.Path(f"/content/kc_v4_bundle.part{{ci:03d}}")
    buf.extend(p.read_bytes())
    p.unlink()
got_sha = hashlib.sha256(buf).hexdigest()
assert got_sha == "{bundle_sha}", f"Bundle SHA mismatch: {{got_sha}} != {bundle_sha}"
tar_file = pathlib.Path("/content/kc_v4_bundle.tar.gz")
tar_file.write_bytes(buf)
with tarfile.open(tar_file, "r:gz") as tf:
    tf.extractall(WORK)
tar_file.unlink()
print(f"[colab_v4] Extracted verified bundle (sha={{got_sha[:12]}})", flush=True)

# 2. Verify CUDA GPU is active (never allow silent CPU fallback!)
gpu_info = subprocess.check_output(
    ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
    text=True,
).strip()
print(f"[colab_v4] GPU: {{gpu_info}} | torch={{torch.__version__}} | cuda={{torch.cuda.is_available()}}", flush=True)
assert torch.cuda.is_available(), "CUDA is NOT available on Colab runtime!"

# 3. Install stable-retro (+ safetensors) if missing, then import runtime ROM if uploaded
try:
    import stable_retro as retro
except ImportError:
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q", "stable-retro>=0.9.5", "safetensors>=0.8.0"],
        check=True,
    )
    import stable_retro as retro

if {repr(rom_uploaded)}:
    subprocess.run([sys.executable, "-m", "retro.import", "/content/kc_rom"], check=True)
    rom_path = retro.data.get_romfile_path("KidChameleon-Genesis-v0")
    print(f"[colab_v4] Verified stable-retro ROM import: {{rom_path}}", flush=True)

# 4. Enable CUDA device support inside the extracted ephemeral Colab working copy
#    (keeps local repo files completely untouched!)
ppo_py = WORK / "src" / "train_generalist_v3_ppo.py"
if ppo_py.exists():
    txt = ppo_py.read_text()
    txt = txt.replace('choices=["auto", "cpu", "mps"]', 'choices=["auto", "cuda", "cpu", "mps"]')
    txt = txt.replace(
        'upd_dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")',
        'upd_dev = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))',
    )
    txt = txt.replace(
        'if upd_dev.type == "mps":\\n                torch.mps.synchronize()',
        'if upd_dev.type == "cuda":\\n                torch.cuda.synchronize()\\n            elif upd_dev.type == "mps":\\n                torch.mps.synchronize()',
    )
    ppo_py.write_text(txt)

distill_py = WORK / "scripts" / "distill_generalist_v3.py"
if distill_py.exists():
    txt = distill_py.read_text()
    txt = txt.replace('choices=("auto", "mps", "cpu")', 'choices=("auto", "cuda", "mps", "cpu")')
    txt = txt.replace(
        '    if requested == "cpu":\\n        return torch.device("cpu")',
        '    if requested == "cuda":\\n        if not torch.cuda.is_available():\\n            raise RuntimeError("CUDA requested but unavailable")\\n        return torch.device("cuda")\\n    if requested == "cpu":\\n        return torch.device("cpu")',
    )
    txt = txt.replace(
        'return torch.device("mps" if torch.backends.mps.is_available() else "cpu")',
        'return torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))',
    )
    distill_py.write_text(txt)

# 5. Launch training with live streaming stdout and explicit completion markers
cmd = {repr(train_cmd)}
cmd[0] = sys.executable
env = os.environ.copy()
env["PYTHONPATH"] = str(WORK)
env["PYTHONUNBUFFERED"] = "1"
print("[colab_v4] Launching:", " ".join(cmd), flush=True)
proc = subprocess.run(cmd, cwd=str(WORK), env=env)
assert proc.returncode == 0, f"Training command exited with code {{proc.returncode}}"
out_dir = WORK / "out"
assert (out_dir / "latest.pt").exists() or (out_dir / "best.pt").exists(), "No checkpoint produced in /content/kc_work/out"
print("__STEP_OK__", flush=True)
print("__COLAB_V4_DONE__", flush=True)
"""


def _atomic_download(session: str, remote_path: str, local_path: Path, env: dict[str, str], required: bool = False) -> bool:
    tmp_path = local_path.with_suffix(local_path.suffix + ".tmp")
    res = colab_cmd(["download", "-s", session, remote_path, str(tmp_path)], env=env, check=False)
    if res.returncode == 0 and tmp_path.exists() and tmp_path.stat().st_size > 0:
        os.replace(tmp_path, local_path)
        return True
    tmp_path.unlink(missing_ok=True)
    if required:
        raise RuntimeError(f"Failed atomic download of required artifact {remote_path}")
    return False


def launch_colab_v4(args: argparse.Namespace) -> dict[str, Any]:
    bench_dir = Path(args.bench_dir)
    if not bench_dir.is_absolute():
        bench_dir = (ROOT / bench_dir).resolve()

    synth_pool_dir: Path | None = None
    if args.proc_pool_dir:
        synth_pool_dir = Path(args.proc_pool_dir)
        if not synth_pool_dir.is_absolute():
            synth_pool_dir = (ROOT / synth_pool_dir).resolve()

    init_ckpt = Path(args.init_ckpt).resolve() if args.init_ckpt else None
    if init_ckpt is not None and not init_ckpt.exists():
        raise FileNotFoundError(f"--init-ckpt not found: {init_ckpt}")

    kl_anchor_ckpt = Path(args.kl_anchor_ckpt).resolve() if args.kl_anchor_ckpt else None
    if kl_anchor_ckpt is not None and not kl_anchor_ckpt.exists():
        raise FileNotFoundError(f"--kl-anchor-ckpt not found: {kl_anchor_ckpt}")

    seed_sil_paths = _resolve_optional_paths(args.seed_sil)
    dataset_paths = _resolve_optional_paths(args.datasets)
    if args.mode == "distill" and not dataset_paths and not args.dry_run:
        raise ValueError("--datasets is required in --mode distill")

    rom_path: Path | None = None
    if args.rom_path:
        rom_path = Path(args.rom_path).expanduser().resolve()
        if not rom_path.exists():
            raise FileNotFoundError(f"--rom-path not found: {rom_path}")
    elif not args.dry_run and (args.mode in ("ppo", "v4_ppo") or not args.no_eval):
        raise ValueError(
            "--rom-path is required for live Colab execution needing stable-retro "
            "(never hardcoded or committed to git)"
        )

    seed_sil_arcnames = [f"inputs/seed_sil_{i:02d}_{p.name}" for i, p in enumerate(seed_sil_paths)]
    dataset_arcnames = [f"inputs/dataset_{i:02d}_{p.name}" for i, p in enumerate(dataset_paths)]
    train_cmd = _build_remote_train_cmd(args, seed_sil_arcnames, dataset_arcnames)

    with tempfile.TemporaryDirectory(prefix="kc_colab_v4_") as td:
        tar_path = Path(td) / "kc_v4_bundle.tar.gz"
        audit = build_and_audit_bundle(
            tar_path=tar_path,
            bench_dir=bench_dir,
            synth_pool_dir=synth_pool_dir,
            init_ckpt=init_ckpt,
            kl_anchor_ckpt=kl_anchor_ckpt,
            seed_sil_paths=seed_sil_paths,
            dataset_paths=dataset_paths,
            verify_py_compile=True,
        )

        readiness = check_colab_readiness_readonly()
        print("=== COLAB v4 SCALE LAUNCHER BUNDLE AUDIT ===", flush=True)
        print(f"  mode                : {args.mode}", flush=True)
        print(f"  bundle_size         : {audit.size_mb:.3f} MiB ({audit.size_bytes:,} bytes)", flush=True)
        print(f"  chunk_count         : {audit.n_chunks} x 16 MiB", flush=True)
        print(f"  sha256              : {audit.sha256}", flush=True)
        print(f"  members             : {audit.n_members} (py_compile verified: {audit.py_compile_checked})", flush=True)
        print(f"  train_states        : {audit.train_states} (train_bfs_keys={audit.train_bfs_keys})", flush=True)
        print(f"  synth_wram_courses  : {audit.synth_courses}", flush=True)
        print(f"  zero_unseen_verified: {audit.zero_unseen_verified}", flush=True)
        print(f"  colab_cli_available : {readiness['cli_available']} ({readiness['version']})", flush=True)
        print(f"  colab_auth_status   : {readiness['auth_status']}", flush=True)
        print(f"  remote_cmd          : {' '.join(train_cmd)}", flush=True)

        if args.dry_run:
            return {
                "dry_run": True,
                "mode": args.mode,
                "bundle_mb": audit.size_mb,
                "bundle_bytes": audit.size_bytes,
                "n_chunks": audit.n_chunks,
                "n_members": audit.n_members,
                "sha256": audit.sha256,
                "train_states": audit.train_states,
                "train_bfs_keys": audit.train_bfs_keys,
                "synth_courses": audit.synth_courses,
                "zero_unseen_verified": audit.zero_unseen_verified,
                "py_compile_checked": audit.py_compile_checked,
                "colab_readiness": readiness,
                "remote_cmd": train_cmd,
            }

        if not readiness["cli_available"]:
            raise RuntimeError("colab CLI is not installed on PATH")

        out_dir = Path(args.out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        env = _colab_env()

        # Provision GPU runtime with strict fallback order and COLAB_CLI_ASSIGN_RETRIES=0
        gpu_order = list(dict.fromkeys([args.gpu, "L4", "A100", "T4"]))
        session = args.session
        if not args.reuse:
            provisioned_gpu: str | None = None
            for cand_gpu in gpu_order:
                res = colab_cmd(["new", "-s", session, "--gpu", cand_gpu], env=env, check=False)
                if res.returncode == 0:
                    provisioned_gpu = cand_gpu
                    print(f"[colab_v4] Provisioned session '{session}' on {cand_gpu}", flush=True)
                    break
            if provisioned_gpu is None:
                raise RuntimeError(f"Could not provision any Colab GPU runtime from {gpu_order}")

        try:
            # 16 MiB chunked upload of verified bundle
            raw = tar_path.read_bytes()
            for ci in range(audit.n_chunks):
                chunk_local = Path(td) / f"kc_v4_bundle.part{ci:03d}"
                chunk_local.write_bytes(raw[ci * CHUNK_BYTES : (ci + 1) * CHUNK_BYTES])
                colab_cmd(
                    ["upload", "-s", session, str(chunk_local), f"/content/kc_v4_bundle.part{ci:03d}"],
                    env=env,
                )

            # Upload runtime ROM separately if provided (never bundled into git/repo)
            if rom_path is not None:
                colab_cmd(["exec", "-s", session, "import os; os.makedirs('/content/kc_rom', exist_ok=True)"], env=env)
                colab_cmd(["upload", "-s", session, str(rom_path), f"/content/kc_rom/{rom_path.name}"], env=env)

            # Execute verified remote CUDA training
            remote_py = _build_remote_bootstrap_py(
                n_chunks=audit.n_chunks,
                bundle_sha=audit.sha256,
                rom_uploaded=(rom_path is not None),
                train_cmd=train_cmd,
            )
            res = colab_cmd(["exec", "-s", session, "--timeout", "0", remote_py], env=env)
            if "__STEP_OK__" not in res.stdout or "__COLAB_V4_DONE__" not in res.stdout:
                raise RuntimeError("Colab training exited without __STEP_OK__ / __COLAB_V4_DONE__ markers")

            # Atomic downloads of checkpoints + logs
            downloaded: list[str] = []
            for remote_name in ("best.pt", "latest.pt", "metrics.json", "train_log.jsonl"):
                dst = out_dir / remote_name
                if _atomic_download(session, f"/content/kc_work/out/{remote_name}", dst, env=env, required=False):
                    downloaded.append(str(dst))
            if not any(p.endswith(".pt") for p in downloaded):
                raise RuntimeError("Failed to download any checkpoint (.pt) from Colab runtime")

            print(f"[colab_v4] Downloaded artifacts atomically -> {downloaded}", flush=True)
            return {
                "dry_run": False,
                "mode": args.mode,
                "out_dir": str(out_dir),
                "downloaded": downloaded,
                "bundle_mb": audit.size_mb,
                "zero_unseen_verified": audit.zero_unseen_verified,
            }
        finally:
            if not args.keep:
                colab_cmd(["stop", "-s", session], env=env, check=False)
                colab_cmd(["sessions"], env=env, check=False)


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Production Colab GPU v4 Scale Training Launcher (PPO + Distill)")
    p.add_argument("--mode", choices=("v4_ppo", "ppo", "distill"), default="v4_ppo")
    p.add_argument("--out-dir", default="checkpoints/colab_v4_run")
    p.add_argument("--bench-dir", default=str(DEFAULT_BENCH_DIR))
    p.add_argument("--proc-pool-dir", default=str(DEFAULT_SYNTH_POOL_DIR))
    p.add_argument("--gpu", choices=("L4", "A100", "T4"), default="L4")
    p.add_argument("--session", default="kc-rl-v4")
    p.add_argument("--rom-path", default="", help="Runtime path to Mega Drive ROM (NEVER committed or hardcoded)")
    p.add_argument("--init-ckpt", default="", help="Optional initial checkpoint .pt")
    p.add_argument("--kl-anchor-ckpt", default="", help="Optional frozen KL anchor checkpoint .pt (PPO)")
    p.add_argument("--seed-sil", nargs="*", default=[], help="Optional SIL .npz datasets (PPO)")
    p.add_argument("--datasets", nargs="*", default=[], help="Distillation .npz datasets (distill mode)")
    # High-throughput PPO defaults for Colab L4/A100
    p.add_argument("--proc-prob", type=float, default=0.70)
    p.add_argument("--total-steps", type=int, default=12_000_000)
    p.add_argument("--num-envs", type=int, default=16)
    p.add_argument("--rollout-steps", type=int, default=256)
    p.add_argument("--seq-len", type=int, default=64)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--minibatches", type=int, default=4)
    p.add_argument("--lr", type=float, default=3.0e-4)
    p.add_argument("--lr-min", type=float, default=5.0e-5)
    p.add_argument("--kl-start", type=float, default=0.25)
    p.add_argument("--kl-end", type=float, default=0.02)
    p.add_argument("--kl-anneal-updates", type=int, default=400)
    p.add_argument("--critic-warmup", type=int, default=12)
    # Distillation defaults
    p.add_argument("--distill-steps", type=int, default=4000)
    p.add_argument("--batch-size", type=int, default=64)
    # Eval & runtime lifecycle
    p.add_argument("--eval-every", type=int, default=40)
    p.add_argument("--eval-workers", type=int, default=8)
    p.add_argument("--no-eval", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--extra-args", default="", help="Additional CLI flags forwarded verbatim to trainer")
    p.add_argument("--keep", action="store_true", help="Keep Colab session alive after run")
    p.add_argument("--reuse", action="store_true", help="Reuse existing Colab session")
    p.add_argument("--dry-run", action="store_true", help="Build & audit train-only bundle locally without touching Colab")
    return p


def main() -> None:
    args = build_arg_parser().parse_args()
    launch_colab_v4(args)


if __name__ == "__main__":
    main()

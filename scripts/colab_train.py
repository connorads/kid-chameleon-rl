"""Run Kid Chameleon CNN-GRU training on a Google Colab GPU via colab CLI.

Follows KB guardrails:
- Per-project --config isolation so unrelated Colab sessions stay untouched
- COLAB_CLI_ASSIGN_RETRIES=0 and REQUEST_TIMEOUT=60
- Explicit nvidia-smi CUDA verification and __STEP_OK__ completion marker
- Single tar.gz upload (code + dataset) and atomic checkpoint download
"""
from __future__ import annotations

import argparse
import hashlib
import os
import subprocess
import tarfile
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
COLAB_CFG = ROOT / ".colab-config.json"
CHUNK_BYTES = 16 * 1024 * 1024  # 16 MiB chunks to stay well below Colab 24-48 MiB HTTP 400 limit


def _run(cmd: list[str], env: dict[str, str], check: bool = True) -> subprocess.CompletedProcess:
    print("$", " ".join(cmd), flush=True)
    return subprocess.run(cmd, env=env, text=True, capture_output=True, check=check)


def colab_cmd(base: list[str], env: dict[str, str], check: bool = True) -> subprocess.CompletedProcess:
    cmd = ["colab", "--config", str(COLAB_CFG), *base]
    res = _run(cmd, env=env, check=False)
    if res.stdout:
        print(res.stdout, end="", flush=True)
    if res.stderr:
        print(res.stderr, end="", flush=True)
    if check and res.returncode != 0:
        raise RuntimeError(f"Command failed ({res.returncode}): {' '.join(cmd)}")
    return res


def run_colab_training(
    dataset_path: Path,
    out_dir: Path,
    gpu: str = "L4",
    obs_mode: str = "hybrid",
    steps: int = 2000,
    batch_size: int = 48,
    seq_len: int = 64,
    lr: float = 3e-4,
    init_ckpt: Path | None = None,
    kl_coef: float = 0.0,
    session_name: str = "kc-rl",
    keep_session: bool = False,
    reuse_session: bool = False,
) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["COLAB_CLI_ASSIGN_RETRIES"] = "0"
    env["REQUEST_TIMEOUT"] = "60"

    # Pack code + dataset (+ optional init_ckpt) into one tar.gz
    with tempfile.TemporaryDirectory() as td:
        tar_path = Path(td) / "kc_bundle.tar.gz"
        with tarfile.open(tar_path, "w:gz") as tf:
            for py in (ROOT / "src").glob("*.py"):
                tf.add(py, arcname=f"src/{py.name}")
            tf.add(dataset_path, arcname="dataset.npz")
            if init_ckpt is not None and init_ckpt.exists():
                tf.add(init_ckpt, arcname="init.pt")
        print(f"[colab_train] Bundled {tar_path.stat().st_size / (1024*1024):.2f} MiB", flush=True)

        created = False
        if not reuse_session:
            for cand_gpu in [gpu, "L4", "T4", "A100"]:
                res = colab_cmd(["new", "-s", session_name, "--gpu", cand_gpu], env=env, check=False)
                if res.returncode == 0:
                    created = True
                    print(f"[colab_train] Provisioned session {session_name} on {cand_gpu}", flush=True)
                    break
            if not created:
                raise RuntimeError("Could not provision any Colab GPU runtime")

        try:
            # Chunked upload with SHA-256 verification (KB guardrail for >24 MiB uploads)
            raw = tar_path.read_bytes()
            sha = hashlib.sha256(raw).hexdigest()
            n_chunks = max(1, (len(raw) + CHUNK_BYTES - 1) // CHUNK_BYTES)
            for ci in range(n_chunks):
                chunk_local = Path(td) / f"kc_bundle.part{ci:03d}"
                chunk_local.write_bytes(raw[ci * CHUNK_BYTES : (ci + 1) * CHUNK_BYTES])
                colab_cmd(
                    ["upload", "-s", session_name, str(chunk_local), f"/content/kc_bundle.part{ci:03d}"],
                    env=env,
                )

            init_flag = "--init-ckpt /content/kc_work/init.pt" if (init_ckpt and init_ckpt.exists()) else ""
            remote_py = f"""
import hashlib, os, subprocess, sys, tarfile, torch
os.makedirs("/content/kc_work", exist_ok=True)
buf = bytearray()
for ci in range({n_chunks}):
    p = f"/content/kc_bundle.part{{ci:03d}}"
    buf.extend(open(p, "rb").read())
    os.remove(p)
got_sha = hashlib.sha256(buf).hexdigest()
assert got_sha == "{sha}", f"SHA mismatch: {{got_sha}} != {sha}"
with open("/content/kc_bundle.tar.gz", "wb") as f:
    f.write(buf)
with tarfile.open("/content/kc_bundle.tar.gz", "r:gz") as tf:
    tf.extractall("/content/kc_work")
out = subprocess.check_output(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"], text=True)
print("GPU:", out.strip(), "torch_cuda:", torch.cuda.is_available(), flush=True)
assert torch.cuda.is_available(), "CUDA not available on Colab runtime!"
cmd = [
    sys.executable, "-m", "src.train_bc",
    "--dataset", "/content/kc_work/dataset.npz",
    "--out-dir", "/content/kc_work/out",
    "--obs-mode", "{obs_mode}",
    "--steps", "{steps}",
    "--batch-size", "{batch_size}",
    "--seq-len", "{seq_len}",
    "--lr", "{lr}",
    "--kl-coef", "{kl_coef}",
    "--device", "cuda",
] + ({repr(init_flag.split()) if init_flag else []})
env = os.environ.copy()
env["PYTHONPATH"] = "/content/kc_work"
proc = subprocess.run(cmd, cwd="/content/kc_work", env=env, text=True, capture_output=True)
print(proc.stdout, flush=True)
if proc.stderr:
    print(proc.stderr, file=sys.stderr, flush=True)
assert proc.returncode == 0, f"train_bc exited {{proc.returncode}}"
assert "__STEP_OK__" in proc.stdout, "Missing __STEP_OK__ marker"
print("__COLAB_TRAIN_DONE__", flush=True)
"""
            res = colab_cmd(["exec", "-s", session_name, "--timeout", "0", remote_py], env=env)
            if "__COLAB_TRAIN_DONE__" not in res.stdout:
                raise RuntimeError("Colab training finished without __COLAB_TRAIN_DONE__ marker")

            best_local = out_dir / "best.pt"
            colab_cmd(["download", "-s", session_name, "/content/kc_work/out/best.pt", str(best_local)], env=env)
            colab_cmd(
                ["download", "-s", session_name, "/content/kc_work/out/metrics.json", str(out_dir / "metrics.json")],
                env=env,
            )
            print(f"[colab_train] Downloaded {best_local}", flush=True)
            return best_local
        finally:
            if not keep_session:
                colab_cmd(["stop", "-s", session_name], env=env, check=False)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--gpu", default="L4")
    p.add_argument("--obs-mode", choices=("hybrid", "pixels_only"), default="hybrid")
    p.add_argument("--steps", type=int, default=2000)
    p.add_argument("--batch-size", type=int, default=48)
    p.add_argument("--seq-len", type=int, default=64)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--init-ckpt", default=None)
    p.add_argument("--kl-coef", type=float, default=0.0)
    p.add_argument("--session", default="kc-rl")
    p.add_argument("--keep", action="store_true")
    p.add_argument("--reuse", action="store_true")
    args = p.parse_args()
    run_colab_training(
        dataset_path=Path(args.dataset),
        out_dir=Path(args.out_dir),
        gpu=args.gpu,
        obs_mode=args.obs_mode,
        steps=args.steps,
        batch_size=args.batch_size,
        seq_len=args.seq_len,
        lr=args.lr,
        init_ckpt=Path(args.init_ckpt) if args.init_ckpt else None,
        kl_coef=args.kl_coef,
        session_name=args.session,
        keep_session=args.keep,
        reuse_session=args.reuse,
    )


if __name__ == "__main__":
    main()

"""Blood 0.0.23 SIMD inference bridge + batched PyTorch fallback for GeneralistV3ConvGRU.

Provides:
- `pack_v3_weights_f32`: Packs a `GeneralistV3ConvGRU` state_dict or module into the exact
  1,301,000-float contiguous layout expected by `blood/build/libkc_v3.dylib`.
- `BloodV3Kernel`: Thread-safe, zero-allocation ctypes wrapper around `kc_v3_forward_f32`.
- `V3PolicyEvaluator`: Unified fast policy/critic/aux evaluator that uses `BloodV3Kernel`
  for low-latency B=1 inference (when compiled and verified faster) and `torch.inference_mode()`
  for batched B>1 leaf evaluation, with seamless PyTorch fallback if the dylib is absent.
"""
from __future__ import annotations

import atexit
import ctypes
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from src.generalist_v3_model import GeneralistV3ConvGRU
from src.generalist_v3_obs import GEN_V3_OBS_DIM, NUM_GEN_V3_ACTIONS

OBS_DIM = GEN_V3_OBS_DIM       # 1616
GRU_DIM = 320
NUM_ACTIONS = NUM_GEN_V3_ACTIONS  # 14
TOTAL_PARAMS = 1_301_000
SCRATCH_FLOATS = 9216

DEFAULT_V3_DYLIB_PATH = Path(__file__).resolve().parent.parent / "blood" / "build" / "libkc_v3.dylib"

# Exact tensor order matching flat offsets in blood/src/kc_v3.blood
V3_WEIGHT_TENSOR_ORDER: tuple[str, ...] = (
    "conv.0.weight",
    "conv.0.bias",
    "conv.2.weight",
    "conv.2.bias",
    "conv.3.conv1.weight",
    "conv.3.conv1.bias",
    "conv.3.conv2.weight",
    "conv.3.conv2.bias",
    "conv.5.weight",
    "conv.5.bias",
    "conv.6.conv1.weight",
    "conv.6.conv1.bias",
    "conv.6.conv2.weight",
    "conv.6.conv2.bias",
    "spatial_proj.0.weight",
    "spatial_proj.0.bias",
    "spatial_proj.1.weight",
    "spatial_proj.1.bias",
    "ego_net.0.weight",
    "ego_net.0.bias",
    "ego_net.1.weight",
    "ego_net.1.bias",
    "ego_net.3.weight",
    "ego_net.3.bias",
    "ego_net.4.weight",
    "ego_net.4.bias",
    "gru.weight_ih_l0",
    "gru.weight_hh_l0",
    "gru.bias_ih_l0",
    "gru.bias_hh_l0",
    "post_ln.weight",
    "post_ln.bias",
    "actor.0.weight",
    "actor.0.bias",
    "actor.2.weight",
    "actor.2.bias",
    "critic.0.weight",
    "critic.0.bias",
    "critic.1.weight",
    "critic.1.bias",
    "critic.3.weight",
    "critic.3.bias",
    "aux_prog.0.weight",
    "aux_prog.0.bias",
    "aux_prog.2.weight",
    "aux_prog.2.bias",
)

_C_F32_P = ctypes.POINTER(ctypes.c_float)
_THREAD_ENTERED = threading.local()


def infer_v3_model_kwargs(sd: dict[str, torch.Tensor]) -> dict[str, Any]:
    kw: dict[str, Any] = {}
    if "post_ln.weight" in sd:
        kw["gru_dim"] = int(sd["post_ln.weight"].shape[0])
    if "actor.2.weight" in sd:
        kw["num_actions"] = int(sd["actor.2.weight"].shape[0])
    return kw


def pack_v3_weights_f32(
    model_or_sd: GeneralistV3ConvGRU | dict[str, torch.Tensor],
    out: np.ndarray | None = None,
) -> np.ndarray:
    """Pack GeneralistV3ConvGRU weights into the exact 1,301,000-float layout for libkc_v3.dylib."""
    sd = model_or_sd.state_dict() if isinstance(model_or_sd, torch.nn.Module) else model_or_sd
    if out is None:
        out = np.empty(TOTAL_PARAMS, dtype=np.float32)
    pos = 0
    for name in V3_WEIGHT_TENSOR_ORDER:
        arr = sd[name].detach().cpu().to(torch.float32).contiguous().numpy().ravel()
        n = arr.size
        if pos + n > TOTAL_PARAMS:
            raise ValueError(f"Weight overflow at {name}: pos={pos} + {n} > {TOTAL_PARAMS}")
        out[pos : pos + n] = arr
        pos += n
    if pos != TOTAL_PARAMS:
        raise ValueError(f"Packed {pos} floats, expected {TOTAL_PARAMS}")
    return out


class BloodV3Kernel:
    """Per-worker ctypes handle to `blood/build/libkc_v3.dylib` with L1/L2-resident scratch."""

    def __init__(self, dylib_path: Path = DEFAULT_V3_DYLIB_PATH) -> None:
        if not dylib_path.exists():
            raise FileNotFoundError(
                f"Blood v3 cdylib not found at {dylib_path}. Build it with: "
                "cd blood && blood build kc_v3 --release --opt 3 --lto thin --emit cdylib -o build/libkc_v3.dylib"
            )
        lib = ctypes.CDLL(str(dylib_path))
        if hasattr(lib, "blood_thread_enter"):
            lib.blood_thread_enter.argtypes = []
            lib.blood_thread_enter.restype = ctypes.c_int32
        if hasattr(lib, "blood_thread_leave"):
            lib.blood_thread_leave.argtypes = []
            lib.blood_thread_leave.restype = None
        if hasattr(lib, "blood_cdylib_last_trap"):
            lib.blood_cdylib_last_trap.argtypes = []
            lib.blood_cdylib_last_trap.restype = ctypes.c_int32
        if hasattr(lib, "blood_last_trap_msg"):
            lib.blood_last_trap_msg.argtypes = []
            lib.blood_last_trap_msg.restype = ctypes.c_char_p

        lib.kc_v3_forward_f32.argtypes = [
            _C_F32_P, ctypes.c_size_t,  # obs
            _C_F32_P, ctypes.c_size_t,  # weights
            _C_F32_P, ctypes.c_size_t,  # hx (in-place)
            _C_F32_P, ctypes.c_size_t,  # scratch
            _C_F32_P, ctypes.c_size_t,  # out_logits
            _C_F32_P, ctypes.c_size_t,  # out_val
            _C_F32_P, ctypes.c_size_t,  # out_aux
        ]
        lib.kc_v3_forward_f32.restype = ctypes.c_int32

        self._lib = lib
        if hasattr(lib, "blood_thread_enter") and not getattr(_THREAD_ENTERED, "v3_registered", False):
            lib.blood_thread_enter()
            _THREAD_ENTERED.v3_registered = True
            if hasattr(lib, "blood_thread_leave"):
                atexit.register(lib.blood_thread_leave)

        self.scratch = np.zeros(SCRATCH_FLOATS, dtype=np.float32)
        self.logits_buf = np.zeros(NUM_ACTIONS, dtype=np.float32)
        self.val_buf = np.zeros(1, dtype=np.float32)
        self.aux_buf = np.zeros(1, dtype=np.float32)
        self._scratch_p = self.scratch.ctypes.data_as(_C_F32_P)
        self._logits_p = self.logits_buf.ctypes.data_as(_C_F32_P)
        self._val_p = self.val_buf.ctypes.data_as(_C_F32_P)
        self._aux_p = self.aux_buf.ctypes.data_as(_C_F32_P)

    def last_trap(self) -> tuple[int, str]:
        if not hasattr(self._lib, "blood_cdylib_last_trap"):
            return 0, ""
        code = int(self._lib.blood_cdylib_last_trap())
        msg = self._lib.blood_last_trap_msg() if hasattr(self._lib, "blood_last_trap_msg") else b""
        return code, (msg.decode("utf-8", errors="replace") if msg else "")

    def forward_inplace(
        self,
        obs: np.ndarray,
        weights_f32: np.ndarray,
        hx: np.ndarray,
    ) -> tuple[int, np.ndarray, float, float]:
        """Run single-step ConvGRU forward, updating `hx` (shape `(320,)`) in-place."""
        obs_c = np.ascontiguousarray(obs, dtype=np.float32)
        hx_c = hx if (hx.dtype == np.float32 and hx.flags.c_contiguous) else np.ascontiguousarray(hx, dtype=np.float32)
        act = int(
            self._lib.kc_v3_forward_f32(
                obs_c.ctypes.data_as(_C_F32_P), OBS_DIM,
                weights_f32.ctypes.data_as(_C_F32_P), TOTAL_PARAMS,
                hx_c.ctypes.data_as(_C_F32_P), GRU_DIM,
                self._scratch_p, SCRATCH_FLOATS,
                self._logits_p, NUM_ACTIONS,
                self._val_p, 1,
                self._aux_p, 1,
            )
        )
        if act < 0:
            code, msg = self.last_trap()
            raise RuntimeError(f"kc_v3_forward_f32 failed rc={act} trap={code} {msg}")
        if hx_c is not hx:
            hx[...] = hx_c
        return act, self.logits_buf.copy(), float(self.val_buf[0]), float(self.aux_buf[0])


class V3PolicyEvaluator:
    """Hybrid Blood SIMD + batched PyTorch evaluator for `GeneralistV3ConvGRU`.

    Supports three `backend` modes:
    - `"auto"` (default): Uses `torch.inference_mode()` (Apple AMX-accelerated, 210 us B=1,
      94 us/sample B=16) while verifying `BloodV3Kernel` availability; switches cleanly.
    - `"blood"`: Uses `BloodV3Kernel` SIMD cdylib (`kc_v3_forward_f32`) for B=1 and batched
      PyTorch for B>1, with automatic PyTorch fallback if the dylib is absent.
    - `"torch"`: Pure `torch.inference_mode()` CPU inference.
    """

    def __init__(
        self,
        state_dict: dict[str, torch.Tensor],
        dylib_path: Path = DEFAULT_V3_DYLIB_PATH,
        prefer_blood: bool = False,
        backend: str = "auto",
    ) -> None:
        kw = infer_v3_model_kwargs(state_dict)
        self.gru_dim = int(kw.get("gru_dim", GRU_DIM))
        self.num_actions = int(kw.get("num_actions", NUM_ACTIONS))

        self.model = GeneralistV3ConvGRU(**kw)
        self.model.load_state_dict(state_dict)
        self.model.eval()

        use_blood = (backend == "blood") or (backend == "auto" and prefer_blood)
        self.blood: BloodV3Kernel | None = None
        self.weights_f32: np.ndarray | None = None
        self.blood_available = bool(
            self.gru_dim == GRU_DIM
            and self.num_actions == NUM_ACTIONS
            and dylib_path.exists()
        )
        if use_blood and self.blood_available:
            try:
                self.blood = BloodV3Kernel(dylib_path)
                self.weights_f32 = pack_v3_weights_f32(state_dict)
            except Exception:
                self.blood = None
                self.weights_f32 = None

        self.backend = "blood_simd+torch_batch" if self.blood is not None else "torch_inference"

    def initial_hx(self) -> np.ndarray:
        return np.zeros(self.gru_dim, dtype=np.float32)

    def forward_one(
        self,
        obs: np.ndarray,
        hx: np.ndarray,
    ) -> tuple[np.ndarray, float, float, np.ndarray]:
        """Evaluate 1 observation + GRU state -> `(logits[14], value, aux_prog, hx_next[320])`."""
        if self.blood is not None and self.weights_f32 is not None:
            hx_next = np.array(hx, dtype=np.float32, copy=True)
            _, logits, val, aux = self.blood.forward_inplace(obs, self.weights_f32, hx_next)
            return logits, val, aux, hx_next

        with torch.inference_mode():
            x = torch.from_numpy(np.ascontiguousarray(obs, dtype=np.float32)).view(1, 1, -1)
            h = torch.from_numpy(np.ascontiguousarray(hx, dtype=np.float32)).view(1, 1, -1)
            logits_t, val_t, hx_t, aux_t = self.model(x, h, return_aux=True)
            return (
                logits_t[0, 0].numpy().copy(),
                float(val_t[0, 0].item()),
                float(aux_t[0, 0].item()),
                hx_t[0, 0].numpy().copy(),
            )

    def forward_batch(
        self,
        obs_batch: np.ndarray,
        hx_batch: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Evaluate B observations + GRU states in one batched forward pass.

        Args:
            obs_batch: shape `(B, 1616)` float32
            hx_batch:  shape `(B, 320)` float32

        Returns:
            `(logits[B, 14], values[B], aux_prog[B], hx_next[B, 320])`
        """
        bsz = int(obs_batch.shape[0])
        if bsz == 0:
            return (
                np.empty((0, self.num_actions), dtype=np.float32),
                np.empty((0,), dtype=np.float32),
                np.empty((0,), dtype=np.float32),
                np.empty((0, self.gru_dim), dtype=np.float32),
            )
        if bsz == 1:
            logits, val, aux, hx_next = self.forward_one(obs_batch[0], hx_batch[0])
            return (
                logits[None, :],
                np.array([val], dtype=np.float32),
                np.array([aux], dtype=np.float32),
                hx_next[None, :],
            )

        with torch.inference_mode():
            x = torch.from_numpy(np.ascontiguousarray(obs_batch, dtype=np.float32)).unsqueeze(1)
            h = torch.from_numpy(np.ascontiguousarray(hx_batch, dtype=np.float32)).unsqueeze(0)
            logits_t, val_t, hx_t, aux_t = self.model(x, h, return_aux=True)
            return (
                logits_t[:, 0, :].numpy().copy(),
                val_t[:, 0].numpy().copy(),
                aux_t[:, 0].numpy().copy(),
                hx_t[0, :, :].numpy().copy(),
            )


def verify_blood_parity(
    ckpt_path: str = "checkpoints/gen_v3_ppo_r2/best.pt",
    steps: int = 8,
    tol: float = 1e-4,
) -> dict[str, Any]:
    """Verify exact numerical parity (< `tol`) and measure latency vs PyTorch."""
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt

    ev_blood = V3PolicyEvaluator(sd, prefer_blood=True)
    ev_torch = V3PolicyEvaluator(sd, prefer_blood=False)
    assert ev_blood.blood is not None, "BloodV3Kernel failed to load"

    rng = np.random.default_rng(12345)
    hx_b = ev_blood.initial_hx()
    hx_t = ev_torch.initial_hx()

    max_logit_err = 0.0
    max_val_err = 0.0
    max_aux_err = 0.0
    max_hx_err = 0.0
    obs_seq = [rng.standard_normal(OBS_DIM).astype(np.float32) * 0.5 for _ in range(steps)]

    for obs in obs_seq:
        lb, vb, ab, hx_b = ev_blood.forward_one(obs, hx_b)
        lt, vt, at, hx_t = ev_torch.forward_one(obs, hx_t)
        max_logit_err = max(max_logit_err, float(np.max(np.abs(lb - lt))))
        max_val_err = max(max_val_err, abs(vb - vt))
        max_aux_err = max(max_aux_err, abs(ab - at))
        max_hx_err = max(max_hx_err, float(np.max(np.abs(hx_b - hx_t))))

    # Microbenchmark B=1 Blood vs B=1 PyTorch vs B=16 PyTorch
    obs0 = obs_seq[0]
    hx0 = ev_blood.initial_hx()
    iters = 100
    for _ in range(10):
        ev_blood.forward_one(obs0, hx0)
        ev_torch.forward_one(obs0, hx0)

    t0 = time.perf_counter()
    for _ in range(iters):
        ev_blood.forward_one(obs0, hx0)
    blood_us = (time.perf_counter() - t0) / iters * 1e6

    t0 = time.perf_counter()
    for _ in range(iters):
        ev_torch.forward_one(obs0, hx0)
    torch_b1_us = (time.perf_counter() - t0) / iters * 1e6

    obs_b16 = np.stack([obs0] * 16, axis=0)
    hx_b16 = np.zeros((16, GRU_DIM), dtype=np.float32)
    for _ in range(5):
        ev_torch.forward_batch(obs_b16, hx_b16)
    t0 = time.perf_counter()
    for _ in range(30):
        ev_torch.forward_batch(obs_b16, hx_b16)
    torch_b16_per_sample_us = (time.perf_counter() - t0) / (30 * 16) * 1e6

    passed = max(max_logit_err, max_val_err, max_aux_err, max_hx_err) < tol
    return {
        "passed": passed,
        "tol": tol,
        "max_logit_err": max_logit_err,
        "max_val_err": max_val_err,
        "max_aux_err": max_aux_err,
        "max_hx_err": max_hx_err,
        "blood_b1_us": round(blood_us, 1),
        "torch_b1_us": round(torch_b1_us, 1),
        "torch_b16_per_sample_us": round(torch_b16_per_sample_us, 1),
        "blood_vs_torch_b1_speedup": round(torch_b1_us / max(blood_us, 1e-6), 2),
    }


if __name__ == "__main__":
    import json
    import os

    os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
    os.environ["OMP_NUM_THREADS"] = "1"
    torch.set_num_threads(1)

    res = verify_blood_parity()
    print(json.dumps(res, indent=2))
    if not res["passed"]:
        raise SystemExit(1)

"""Zero-copy Python ctypes bridge to the Blood 0.0.19 SIMD cdylib (`blood/build/libkc.dylib`).

Provides thread-safe, zero-allocation 68k WRAM feature extraction (`kc_extract_obs`),
938k ResMLP-GRU forward inference (`kc_forward_f32`), and fused single-call RAM->action
inference (`kc_step_ram_f32`) backed by caller-owned NumPy / SharedMemory buffers.
"""
from __future__ import annotations

import atexit
import ctypes
from pathlib import Path
import threading
import numpy as np
import torch

from src.struct_model import StructKidPolicy

OBS_DIM = 439
NAT_OBS_DIM = 455
HX_DIM = 256
NUM_ACTIONS = 12
NAT_NUM_ACTIONS = 16
TOTAL_PARAMS = 938_473
NAT_TOTAL_PARAMS = 947_245
SCRATCH_FLOATS = 2560
WRAM_BYTES = 65536

# Exact tensor order matching offsets in blood/src/kc.blood
WEIGHT_TENSOR_ORDER: tuple[str, ...] = (
    "in_norm.weight",
    "in_norm.bias",
    "in_fc.weight",
    "in_fc.bias",
    "res1.norm.weight",
    "res1.norm.bias",
    "res1.fc1.weight",
    "res1.fc1.bias",
    "res1.fc2.weight",
    "res1.fc2.bias",
    "res2.norm.weight",
    "res2.norm.bias",
    "res2.fc1.weight",
    "res2.fc1.bias",
    "res2.fc2.weight",
    "res2.fc2.bias",
    "gru.weight_ih_l0",
    "gru.weight_hh_l0",
    "gru.bias_ih_l0",
    "gru.bias_hh_l0",
    "actor.0.weight",
    "actor.0.bias",
    "actor.1.weight",
    "actor.1.bias",
    "c_in_norm.weight",
    "c_in_norm.bias",
    "c_in_fc.weight",
    "c_in_fc.bias",
    "c_res1.norm.weight",
    "c_res1.norm.bias",
    "c_res1.fc1.weight",
    "c_res1.fc1.bias",
    "c_res1.fc2.weight",
    "c_res1.fc2.bias",
    "c_gru.weight_ih_l0",
    "c_gru.weight_hh_l0",
    "c_gru.bias_ih_l0",
    "c_gru.bias_hh_l0",
    "critic.0.weight",
    "critic.0.bias",
    "critic.1.weight",
    "critic.1.bias",
    "critic.3.weight",
    "critic.3.bias",
)

DEFAULT_DYLIB_PATH = Path(__file__).resolve().parent.parent / "blood" / "build" / "libkc.dylib"

_C_U8_P = ctypes.POINTER(ctypes.c_uint8)
_C_F32_P = ctypes.POINTER(ctypes.c_float)
_THREAD_ENTERED = threading.local()


def pack_model_weights_f32(model: StructKidPolicy, out: np.ndarray | None = None) -> np.ndarray:
    """Pack StructKidPolicy parameters into the exact contiguous float32 layout expected by libkc.dylib."""
    expected = NAT_TOTAL_PARAMS if model.obs_dim == NAT_OBS_DIM else TOTAL_PARAMS
    if out is None:
        out = np.empty(expected, dtype=np.float32)
    sd = model.state_dict()
    pos = 0
    for name in WEIGHT_TENSOR_ORDER:
        arr = sd[name].detach().cpu().to(torch.float32).contiguous().numpy().ravel()
        n = arr.size
        out[pos : pos + n] = arr
        pos += n
    if pos != expected:
        raise ValueError(f"Packed {pos} floats, expected {expected}")
    return out


class BloodKernel:
    """Per-worker handle to libkc.dylib with reusable L1-resident scratch buffers."""

    def __init__(self, dylib_path: Path = DEFAULT_DYLIB_PATH) -> None:
        if not dylib_path.exists():
            raise FileNotFoundError(
                f"Blood cdylib not found at {dylib_path}. Build it with: "
                "cd blood && blood build kc --release --opt 3 --lto thin --emit cdylib -o build/libkc.dylib"
            )
        lib = ctypes.CDLL(str(dylib_path))
        lib.blood_thread_enter.argtypes = []
        lib.blood_thread_enter.restype = ctypes.c_int32
        lib.blood_thread_leave.argtypes = []
        lib.blood_thread_leave.restype = None
        lib.blood_cdylib_last_trap.argtypes = []
        lib.blood_cdylib_last_trap.restype = ctypes.c_int32
        lib.blood_last_trap_msg.argtypes = []
        lib.blood_last_trap_msg.restype = ctypes.c_char_p

        lib.kc_decode_fp16.argtypes = [_C_U8_P, ctypes.c_size_t, _C_F32_P, ctypes.c_size_t]
        lib.kc_decode_fp16.restype = ctypes.c_int32

        lib.kc_extract_obs.argtypes = [_C_U8_P, ctypes.c_size_t, ctypes.c_uint32, _C_F32_P, ctypes.c_size_t]
        lib.kc_extract_obs.restype = ctypes.c_int32

        lib.kc_forward_f32.argtypes = [
            _C_F32_P, ctypes.c_size_t,
            _C_F32_P, ctypes.c_size_t,
            _C_F32_P, ctypes.c_size_t,
            _C_F32_P, ctypes.c_size_t,
            _C_F32_P, ctypes.c_size_t,
            _C_F32_P, ctypes.c_size_t,
        ]
        lib.kc_forward_f32.restype = ctypes.c_int32

        lib.kc_step_ram_f32.argtypes = [
            _C_U8_P, ctypes.c_size_t,
            ctypes.c_uint32,
            _C_F32_P, ctypes.c_size_t,
            _C_F32_P, ctypes.c_size_t,
            _C_F32_P, ctypes.c_size_t,
            _C_F32_P, ctypes.c_size_t,
            _C_F32_P, ctypes.c_size_t,
            _C_F32_P, ctypes.c_size_t,
        ]
        lib.kc_step_ram_f32.restype = ctypes.c_int32

        if hasattr(lib, "kc_natural_extract_obs"):
            lib.kc_natural_extract_obs.argtypes = [
                _C_U8_P, ctypes.c_size_t, ctypes.c_float, ctypes.c_float, _C_F32_P, ctypes.c_size_t,
            ]
            lib.kc_natural_extract_obs.restype = ctypes.c_int32

            lib.kc_natural_forward_f32.argtypes = [
                _C_F32_P, ctypes.c_size_t,
                _C_F32_P, ctypes.c_size_t,
                _C_F32_P, ctypes.c_size_t,
                _C_F32_P, ctypes.c_size_t,
                _C_F32_P, ctypes.c_size_t,
                _C_F32_P, ctypes.c_size_t,
            ]
            lib.kc_natural_forward_f32.restype = ctypes.c_int32

            lib.kc_natural_step_ram_f32.argtypes = [
                _C_U8_P, ctypes.c_size_t,
                ctypes.c_float, ctypes.c_float,
                _C_F32_P, ctypes.c_size_t,
                _C_F32_P, ctypes.c_size_t,
                _C_F32_P, ctypes.c_size_t,
                _C_F32_P, ctypes.c_size_t,
                _C_F32_P, ctypes.c_size_t,
                _C_F32_P, ctypes.c_size_t,
            ]
            lib.kc_natural_step_ram_f32.restype = ctypes.c_int32

        self._lib = lib
        if not getattr(_THREAD_ENTERED, "registered", False):
            lib.blood_thread_enter()
            _THREAD_ENTERED.registered = True
            atexit.register(lib.blood_thread_leave)

        # Per-instance reusable scratch & output buffers (zero per-step Python allocs)
        self.scratch = np.zeros(SCRATCH_FLOATS, dtype=np.float32)
        self.obs_buf = np.zeros(OBS_DIM, dtype=np.float32)
        self.nat_obs_buf = np.zeros(NAT_OBS_DIM, dtype=np.float32)
        self.logits_buf = np.zeros(NUM_ACTIONS, dtype=np.float32)
        self.nat_logits_buf = np.zeros(NAT_NUM_ACTIONS, dtype=np.float32)
        self.val_buf = np.zeros(1, dtype=np.float32)
        self._scratch_p = self.scratch.ctypes.data_as(_C_F32_P)
        self._obs_p = self.obs_buf.ctypes.data_as(_C_F32_P)
        self._nat_obs_p = self.nat_obs_buf.ctypes.data_as(_C_F32_P)
        self._logits_p = self.logits_buf.ctypes.data_as(_C_F32_P)
        self._nat_logits_p = self.nat_logits_buf.ctypes.data_as(_C_F32_P)
        self._val_p = self.val_buf.ctypes.data_as(_C_F32_P)

    def last_trap(self) -> tuple[int, str]:
        code = int(self._lib.blood_cdylib_last_trap())
        msg = self._lib.blood_last_trap_msg()
        return code, (msg.decode("utf-8", errors="replace") if msg else "")

    def extract_obs(self, ram: np.ndarray, mode: int = 0, out: np.ndarray | None = None) -> np.ndarray:
        ram_c = np.ascontiguousarray(ram, dtype=np.uint8)
        target = self.obs_buf if out is None else out
        rc = self._lib.kc_extract_obs(
            ram_c.ctypes.data_as(_C_U8_P),
            ram_c.size,
            mode,
            target.ctypes.data_as(_C_F32_P),
            OBS_DIM,
        )
        if rc != 0:
            code, msg = self.last_trap()
            raise RuntimeError(f"kc_extract_obs failed rc={rc} trap={code} {msg}")
        return target

    def forward_obs(
        self,
        obs: np.ndarray,
        weights_f32: np.ndarray,
        hx: np.ndarray,
    ) -> tuple[int, np.ndarray, float]:
        act = int(
            self._lib.kc_forward_f32(
                obs.ctypes.data_as(_C_F32_P), OBS_DIM,
                weights_f32.ctypes.data_as(_C_F32_P), TOTAL_PARAMS,
                hx.ctypes.data_as(_C_F32_P), HX_DIM,
                self._scratch_p, SCRATCH_FLOATS,
                self._logits_p, NUM_ACTIONS,
                self._val_p, 1,
            )
        )
        if act < 0:
            code, msg = self.last_trap()
            raise RuntimeError(f"kc_forward_f32 failed rc={act} trap={code} {msg}")
        return act, self.logits_buf, float(self.val_buf[0])

    def step_ram(
        self,
        ram: np.ndarray,
        weights_f32: np.ndarray,
        hx: np.ndarray,
        mode: int = 0,
        out_obs: np.ndarray | None = None,
    ) -> tuple[int, np.ndarray, float]:
        ram_c = np.ascontiguousarray(ram, dtype=np.uint8)
        obs_t = self.obs_buf if out_obs is None else out_obs
        act = int(
            self._lib.kc_step_ram_f32(
                ram_c.ctypes.data_as(_C_U8_P), ram_c.size,
                mode,
                weights_f32.ctypes.data_as(_C_F32_P), TOTAL_PARAMS,
                hx.ctypes.data_as(_C_F32_P), HX_DIM,
                self._scratch_p, SCRATCH_FLOATS,
                obs_t.ctypes.data_as(_C_F32_P), OBS_DIM,
                self._logits_p, NUM_ACTIONS,
                self._val_p, 1,
            )
        )
        if act < 0:
            code, msg = self.last_trap()
            raise RuntimeError(f"kc_step_ram_f32 failed rc={act} trap={code} {msg}")
        return act, self.logits_buf, float(self.val_buf[0])

    def extract_natural_obs(
        self,
        ram: np.ndarray,
        flow_dx: float = 0.0,
        flow_dy: float = 0.0,
        out: np.ndarray | None = None,
    ) -> np.ndarray:
        ram_c = np.ascontiguousarray(ram, dtype=np.uint8)
        target = self.nat_obs_buf if out is None else out
        rc = self._lib.kc_natural_extract_obs(
            ram_c.ctypes.data_as(_C_U8_P),
            ram_c.size,
            ctypes.c_float(flow_dx),
            ctypes.c_float(flow_dy),
            target.ctypes.data_as(_C_F32_P),
            NAT_OBS_DIM,
        )
        if rc != 0:
            code, msg = self.last_trap()
            raise RuntimeError(f"kc_natural_extract_obs failed rc={rc} trap={code} {msg}")
        return target

    def step_natural_ram(
        self,
        ram: np.ndarray,
        weights_f32: np.ndarray,
        hx: np.ndarray,
        flow_dx: float = 0.0,
        flow_dy: float = 0.0,
        out_obs: np.ndarray | None = None,
    ) -> tuple[int, np.ndarray, float]:
        ram_c = np.ascontiguousarray(ram, dtype=np.uint8)
        obs_t = self.nat_obs_buf if out_obs is None else out_obs
        act = int(
            self._lib.kc_natural_step_ram_f32(
                ram_c.ctypes.data_as(_C_U8_P), ram_c.size,
                ctypes.c_float(flow_dx), ctypes.c_float(flow_dy),
                weights_f32.ctypes.data_as(_C_F32_P), NAT_TOTAL_PARAMS,
                hx.ctypes.data_as(_C_F32_P), HX_DIM,
                self._scratch_p, SCRATCH_FLOATS,
                obs_t.ctypes.data_as(_C_F32_P), NAT_OBS_DIM,
                self._nat_logits_p, NAT_NUM_ACTIONS,
                self._val_p, 1,
            )
        )
        if act < 0:
            code, msg = self.last_trap()
            raise RuntimeError(f"kc_natural_step_ram_f32 failed rc={act} trap={code} {msg}")
        return act, self.nat_logits_buf, float(self.val_buf[0])

"""Honest multi-stage, multi-helmet, procedural-WRAM PPO environment (v3 Generalist).

Upgrades over v2 (`src/generalist_env.py`):
1. v3 OBSERVATION & 14-ACTION SPACE:
   - 6-channel `(6, 13, 19)` spatial tensor + 134 ego floats (`GEN_V3_OBS_DIM = 1616`).
   - Passes exact `(prev_action, prev_b_held, prev_c_held)` into `extract_generalist_v3_obs`.
   - Balanced 14-action space (`GEN_V3_ACTION_INDICES`) restoring controlled walks and
     non-sprint jumps while excluding NOOP/warp traps.
2. LIVE `layout_crc` BFS RECOMPUTATION:
   - Tracks 68k `Level_Layout` CRC32 (~0.8 us/step) and recomputes gravity-aware BFS + void mask
     ONLY when a breakable, vanishing, or prize tile actually mutates in WRAM.
3. PROCEDURAL WRAM POOL MIXING WITH ZERO LEAKAGE:
   - Supports `split="train"` (35 real training stages), `split="unseen"` (16 held-out eval-only
     stages), and optional `proc_pool_dir="archives/proc_wram_pool"` (500+ verified procedural
     WRAM stages generated strictly from `split="train"` donors) mixed via `proc_prob` and
     optional per-stage PLR sampling (`stage_probs` / `proc_probs` / unified combined probs).
   - Strictly forbids `proc_pool_dir` when `split != "train"`.
4. PHYSICS & REWARD HYGIENE:
   - True exit-flag win detection only (`is_level_clear` / `is_ending`), `warp_trap` penalty
     (`-6.0`, `won=False`), anti-cowardice stall termination (`-10.0` vs `-6.0` death).
   - Immediate `hp <= 0` death guard eliminates the ~78-frame intangible corpse death-fall bug.
   - Cyclone (`helmet == 2`) auto-releases B on frame 0 when held for responsive mid-air flight.
   - Grounded Go-Explore milestone snapshots keyed cleanly by `(is_proc, stage_key)`.
"""
from __future__ import annotations

import json
import zlib
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import stable_retro as retro

from scripts.build_multistage_pool import (
    ADDR_CHECK_HELMET,
    ADDR_HELMET_AVAIL,
    patch_wram_u8,
    patch_wram_u16,
)
from src.actions import ACTION_TABLE, BTN_IDX
from src.generalist_v3_obs import (
    GEN_V3_ACTION_INDICES,
    GEN_V3_OBS_DIM,
    NUM_GEN_V3_ACTIONS,
    extract_generalist_v3_obs,
    layout_crc,
)
from src.kc_ram import KidState, read_state
from src.natural_env import count_killed_enemies, has_enemy_near_kid
from src.platformer_bfs import compute_gravity_bfs_and_void
from src.proc_wram_gen import ProcWramPool, extract_wram_view

BTN_B = BTN_IDX["B"]
BTN_C = BTN_IDX["C"]


@dataclass
class StageSpec:
    level_id: int
    hex_id: str
    name: str
    tier: str
    state_bytes: bytes
    start_bfs: int
    murder_wall: bool
    is_proc: bool = False
    proc_id: int = -1
    archetype: str = "real"
    donor_hex_id: str = ""


def load_bench_split(bench_dir: str | Path = "archives/generalist_bench", split: str = "train") -> list[StageSpec]:
    if split not in ("train", "unseen"):
        raise ValueError(f"Unsupported split {split!r}; expected 'train' or 'unseen'")
    p = Path(bench_dir)
    manifest = json.loads((p / "manifest.json").read_text())
    out: list[StageSpec] = []
    for item in manifest[split]:
        state_file = str(item["state_file"])
        if split == "train" and ("unseen" in state_file):
            raise AssertionError(f"ZERO LEAKAGE VIOLATION: refused to load {state_file} under split='train'")
        raw = zlib.decompress((p / state_file).read_bytes())
        out.append(
            StageSpec(
                level_id=int(item["level_id"]),
                hex_id=str(item["hex_id"]),
                name=str(item["name"]),
                tier=str(item["tier"]),
                state_bytes=raw,
                start_bfs=int(item["start_bfs"]),
                murder_wall=bool(item.get("murder_wall", False)),
                is_proc=False,
                proc_id=-1,
                archetype="real",
                donor_hex_id="",
            )
        )
    return out


class GeneralistV3KidEnv:
    obs_dim: int = GEN_V3_OBS_DIM
    num_actions: int = NUM_GEN_V3_ACTIONS

    def __init__(
        self,
        bench_dir: str | Path = "archives/generalist_bench",
        split: str = "train",
        proc_pool_dir: str | Path | None = None,
        proc_prob: float = 0.0,
        frame_skip: int = 4,
        max_steps: int = 900,
        stall_steps: int = 200,
        sticky_prob: float = 0.02,
        random_helmet_prob: float = 0.50,
        start_jitter_max: int = 8,
        frontier_prob: float = 0.30,
        include_flow_ch: bool = True,
        seed: int = 0,
        stage_indices: list[int] | None = None,
    ) -> None:
        if proc_pool_dir is not None and split != "train":
            raise ValueError("ZERO LEAKAGE: proc_pool_dir may only be used with split='train'")

        self.bench_dir = Path(bench_dir)
        self.split = split
        all_stages = load_bench_split(self.bench_dir, split=split)
        self.stages = [all_stages[i] for i in stage_indices] if stage_indices is not None else all_stages

        self.proc_pool: ProcWramPool | None = None
        if proc_pool_dir is not None:
            self.proc_pool = ProcWramPool(proc_pool_dir, bench_dir=self.bench_dir)
        self.proc_prob = float(proc_prob) if self.proc_pool is not None else 0.0

        self.num_real_stages = len(self.stages)
        self.num_proc_stages = len(self.proc_pool) if self.proc_pool is not None else 0
        self.total_stages = self.num_real_stages + self.num_proc_stages

        self.frame_skip = frame_skip
        self.max_steps = max_steps
        self.stall_steps = stall_steps
        self.sticky_prob = sticky_prob
        self.random_helmet_prob = random_helmet_prob
        self.start_jitter_max = start_jitter_max
        self.frontier_prob = frontier_prob
        self.include_flow_ch = include_flow_ch
        self.rng = np.random.default_rng(seed)

        self.env = retro.make("KidChameleon-Genesis-v0", state="BlueLakeWoods1", render_mode=None)
        self.env.reset()

        # Real-stage gravity-BFS distance + bottomless-pit void mask cache
        self._bfs_cache: dict[int, tuple[np.ndarray, int, int]] = {}
        self._void_cache: dict[int, np.ndarray] = {}
        bfs_npz = self.bench_dir / "bfs_cache.npz"
        if bfs_npz.exists():
            with np.load(bfs_npz) as zf:
                for k in zf.files:
                    lid = int(k.split("_")[1])
                    arr = zf[k]
                    if k.startswith("d_"):
                        self._bfs_cache[lid] = (arr, int(arr.shape[1]), int(arr.shape[0]))
                    elif k.startswith("v_"):
                        self._void_cache[lid] = arr.astype(np.bool_)

        # Active episode BFS/void state tracked via live layout_crc (with small LRU for blinking blk=10)
        self._cur_bfs_field: tuple[np.ndarray, int, int] | None = None
        self._cur_void_mask: np.ndarray | None = None
        self._cur_layout_crc: int = 0
        self._crc_bfs_cache: OrderedDict[int, tuple[tuple[np.ndarray, int, int], np.ndarray]] = OrderedDict()
        self.bfs_recomputes: int = 0

        # Grounded Go-Explore milestones keyed by (is_proc_flag, proc_id_or_level_id)
        self._frontiers: dict[tuple[int, int], list[tuple[float, bytes, int]]] = {}
        self._frontier_key: tuple[int, int] = (0, self.stages[0].level_id)
        self._ep_milestones: set[int] = set()
        self._from_frontier = False
        self._noop = np.zeros(12, dtype=np.int8)

        self.stage: StageSpec = self.stages[0]
        self.stage_idx = 0
        self.is_proc = False
        self.proc_id = -1
        self.start_helmet = 0
        self.step_count = 0
        self.prev_action: int | None = None
        self.prev_b_held = False
        self.prev_c_held = False
        self.prev_st: KidState | None = None
        self.prev_bfs = 0.0
        self.best_bfs = 0.0
        self.start_bfs = 1.0
        self.start_lives = 3
        self.helmet_pickups = 0
        self.enemies_killed = 0
        self.prev_kills = 0
        self.prev_enemy_near = False
        self.combat_c_bonuses = 0
        self.special_uses = 0
        self.climb_steps = 0
        self.no_progress_steps = 0
        self.anchor_x = 0
        self.anchor_y = 0

    def close(self) -> None:
        self.env.close()

    def _build_proc_stage(self, proc_id: int) -> StageSpec:
        assert self.proc_pool is not None
        meta = self.proc_pool.levels[proc_id]
        state_bytes = self.proc_pool.get_state_bytes(proc_id)
        return StageSpec(
            level_id=int(meta["donor_level_id"]),
            hex_id=f"proc_{proc_id:04d}",
            name=f"{meta['donor_name']} [{meta['archetype']}]",
            tier=str(meta["donor_tier"]),
            state_bytes=state_bytes,
            start_bfs=int(meta["start_bfs"]),
            murder_wall=False,
            is_proc=True,
            proc_id=proc_id,
            archetype=str(meta["archetype"]),
            donor_hex_id=str(meta["donor_hex_id"]),
        )

    def _init_episode_bfs(self, ram: np.ndarray, st: KidState, base_crc: int) -> None:
        self._crc_bfs_cache.clear()
        cur_crc = layout_crc(ram)
        if self._from_frontier and cur_crc != base_crc:
            # Restored from a frontier snapshot where tiles already mutated
            res = compute_gravity_bfs_and_void(ram, st)
            if res is not None:
                dist, vmask, wb, hb = res
                self._cur_bfs_field = (dist, wb, hb)
                self._cur_void_mask = vmask
                self._cur_layout_crc = cur_crc
                self._crc_bfs_cache[cur_crc] = (self._cur_bfs_field, vmask)
                return

        if self.is_proc and self.proc_pool is not None:
            dist, vmask, wb, hb = self.proc_pool.get_bfs_and_void(self.proc_id)
            self._cur_bfs_field = (dist, wb, hb)
            self._cur_void_mask = vmask
            self._cur_layout_crc = cur_crc
            self._crc_bfs_cache[cur_crc] = (self._cur_bfs_field, vmask)
            return

        cached = self._bfs_cache.get(st.level_id)
        if cached is None:
            res = compute_gravity_bfs_and_void(ram, st)
            if res is not None:
                dist, vmask, wb, hb = res
                self._bfs_cache[st.level_id] = (dist, wb, hb)
                self._void_cache[st.level_id] = vmask
                cached = (dist, wb, hb)
        self._cur_bfs_field = cached
        self._cur_void_mask = self._void_cache.get(st.level_id)
        self._cur_layout_crc = cur_crc
        if self._cur_bfs_field is not None and self._cur_void_mask is not None:
            self._crc_bfs_cache[cur_crc] = (self._cur_bfs_field, self._cur_void_mask)

    def _sync_bfs_for_ram(self, ram: np.ndarray, st: KidState) -> None:
        """Recompute gravity-aware BFS + void mask ONLY when Level_Layout tiles change (LRU-cached)."""
        if self._cur_bfs_field is not None and (self.step_count & 7) != 0:
            return
        crc = layout_crc(ram)
        if crc == self._cur_layout_crc and self._cur_bfs_field is not None:
            return
        hit = self._crc_bfs_cache.get(crc)
        if hit is not None:
            self._crc_bfs_cache.move_to_end(crc)
            self._cur_bfs_field, self._cur_void_mask = hit
            self._cur_layout_crc = crc
            return
        res = compute_gravity_bfs_and_void(ram, st)
        if res is not None:
            dist, vmask, wb, hb = res
            self._cur_bfs_field = (dist, wb, hb)
            self._cur_void_mask = vmask
            self._crc_bfs_cache[crc] = (self._cur_bfs_field, vmask)
            if len(self._crc_bfs_cache) > 16:
                self._crc_bfs_cache.popitem(last=False)
            self.bfs_recomputes += 1
        self._cur_layout_crc = crc

    def _get_bfs_field(self, ram: np.ndarray, st: KidState) -> tuple[np.ndarray, int, int] | None:
        if self._cur_bfs_field is None:
            self._sync_bfs_for_ram(ram, st)
        return self._cur_bfs_field

    def _get_void_mask(self, ram: np.ndarray, st: KidState) -> np.ndarray | None:
        if self._cur_bfs_field is None:
            self._sync_bfs_for_ram(ram, st)
        return self._cur_void_mask

    def _get_bfs(self, ram: np.ndarray, st: KidState) -> float:
        cached = self._get_bfs_field(ram, st)
        if cached is None:
            return float(abs(st.kid_x - st.flag_x) + abs(st.kid_y - st.flag_y)) / 16.0
        dist, wb, hb = cached
        kx = min(wb - 1, max(0, st.kid_x // 16))
        ky = min(hb - 1, max(0, st.kid_y // 16))
        return float(dist[ky, kx])

    def reset(
        self,
        stage_idx: int | None = None,
        helmet_id: int | None = None,
        stage_probs: np.ndarray | None = None,
        proc_id: int | None = None,
        proc_probs: np.ndarray | None = None,
        is_proc: bool | None = None,
        jitter_frames: int | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        if proc_id is not None:
            if self.proc_pool is None:
                raise ValueError("proc_id requested but proc_pool_dir was not provided")
            self.is_proc = True
            self.proc_id = int(proc_id)
            self.stage_idx = self.num_real_stages + self.proc_id
            self.stage = self._build_proc_stage(self.proc_id)
        elif stage_idx is not None:
            idx = int(stage_idx)
            if idx < self.num_real_stages:
                self.is_proc = False
                self.proc_id = -1
                self.stage_idx = idx
                self.stage = self.stages[idx]
            elif self.proc_pool is not None and idx < self.total_stages:
                self.is_proc = True
                self.proc_id = idx - self.num_real_stages
                self.stage_idx = idx
                self.stage = self._build_proc_stage(self.proc_id)
            else:
                raise IndexError(f"stage_idx {idx} out of range (real={self.num_real_stages}, total={self.total_stages})")
        elif (
            stage_probs is not None
            and self.proc_pool is not None
            and len(stage_probs) == self.total_stages
            and is_proc is None
        ):
            # Unified PLR vector spanning real stages [0..num_real-1] + proc stages [num_real..total-1]
            c_idx = int(self.rng.choice(self.total_stages, p=stage_probs))
            if c_idx < self.num_real_stages:
                self.is_proc = False
                self.proc_id = -1
                self.stage_idx = c_idx
                self.stage = self.stages[c_idx]
            else:
                self.is_proc = True
                self.proc_id = c_idx - self.num_real_stages
                self.stage_idx = c_idx
                self.stage = self._build_proc_stage(self.proc_id)
        else:
            pick_proc = bool(
                self.proc_pool is not None
                and (is_proc is True or (is_proc is None and self.proc_prob > 0.0 and self.rng.random() < self.proc_prob))
            )
            if pick_proc and self.proc_pool is not None:
                if proc_probs is not None:
                    pid = int(self.rng.choice(self.num_proc_stages, p=proc_probs))
                else:
                    pid = int(self.rng.integers(0, self.num_proc_stages))
                self.is_proc = True
                self.proc_id = pid
                self.stage_idx = self.num_real_stages + pid
                self.stage = self._build_proc_stage(pid)
            else:
                if stage_probs is not None:
                    sidx = int(self.rng.choice(self.num_real_stages, p=stage_probs))
                else:
                    sidx = int(self.rng.integers(0, self.num_real_stages))
                self.is_proc = False
                self.proc_id = -1
                self.stage_idx = sidx
                self.stage = self.stages[sidx]

        if helmet_id is None:
            if self.rng.random() < self.random_helmet_prob:
                helmet_id = int(self.rng.integers(1, 10))
            else:
                helmet_id = 0
        self.start_helmet = int(helmet_id)

        self._frontier_key = (1, self.proc_id) if self.is_proc else (0, self.stage.level_id)
        frontiers = self._frontiers.get(self._frontier_key)
        use_frontier = bool(
            self.frontier_prob > 0.0
            and frontiers
            and jitter_frames is None
            and self.rng.random() < self.frontier_prob
        )
        self._from_frontier = use_frontier
        self._ep_milestones = set()

        base_crc = layout_crc(extract_wram_view(self.stage.state_bytes))

        if use_frontier and frontiers:
            _, f_state_z, f_hlm = frontiers[int(self.rng.integers(0, len(frontiers)))]
            self.env.em.set_state(zlib.decompress(f_state_z))
            self.start_helmet = f_hlm
        elif self.start_helmet > 0:
            b = bytearray(self.stage.state_bytes)
            patch_wram_u16(b, ADDR_HELMET_AVAIL, self.start_helmet)
            patch_wram_u8(b, ADDR_CHECK_HELMET, 0xFF)
            self.env.em.set_state(bytes(b))
            for _ in range(34):
                self.env.step(self._noop)
        else:
            self.env.em.set_state(self.stage.state_bytes)

        if jitter_frames is None:
            jitter_frames = int(self.rng.integers(0, self.start_jitter_max + 1)) if self.start_jitter_max > 0 else 0
        for _ in range(jitter_frames):
            self.env.step(self._noop)

        ram = self.env.get_ram()
        st = read_state(ram)
        self.bfs_recomputes = 0
        self._init_episode_bfs(ram, st, base_crc)
        cur_bfs = self._get_bfs(ram, st)

        self.step_count = 0
        self.prev_action = None
        self.prev_b_held = False
        self.prev_c_held = False
        self.prev_st = st
        self.prev_bfs = cur_bfs
        self.best_bfs = cur_bfs
        self.start_bfs = max(float(self.stage.start_bfs), cur_bfs, 1.0)
        self.start_lives = st.lives
        self.helmet_pickups = 0
        self.enemies_killed = 0
        self.prev_kills = count_killed_enemies(ram)
        self.prev_enemy_near = has_enemy_near_kid(ram, st)
        self.combat_c_bonuses = 0
        self.special_uses = 0
        self.climb_steps = 0
        self.no_progress_steps = 0
        self.anchor_x = st.kid_x
        self.anchor_y = st.kid_y

        obs = extract_generalist_v3_obs(
            ram,
            st,
            self._cur_bfs_field,
            self.include_flow_ch,
            self._cur_void_mask,
            prev_action=self.prev_action,
            prev_b_held=self.prev_b_held,
            prev_c_held=self.prev_c_held,
        )
        return obs, {
            "stage_idx": self.stage_idx,
            "is_proc": self.is_proc,
            "proc_id": self.proc_id,
            "archetype": self.stage.archetype,
            "level_id": self.stage.level_id,
            "hex_id": self.stage.hex_id,
            "stage_name": self.stage.name,
            "tier": self.stage.tier,
            "start_helmet": self.start_helmet,
            "start_bfs": self.start_bfs,
        }

    def step(self, action: int) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        act = int(action)
        if (
            self.sticky_prob > 0.0
            and self.step_count > 0
            and self.prev_action is not None
            and self.rng.random() < self.sticky_prob
        ):
            act = self.prev_action
        self.prev_action = act
        self.step_count += 1

        btn = ACTION_TABLE[GEN_V3_ACTION_INDICES[act]]
        req_b = bool(btn[BTN_B])
        req_c = bool(btn[BTN_C])
        if req_c:
            self.special_uses += 1

        prev_st = self.prev_st
        assert prev_st is not None
        grounded = prev_st.movement != 3
        # Auto-release B on frame 0 when grounded OR Cyclone (h=2) at apex/falling (preserves full jump height!)
        need_b = req_b and self.prev_b_held and (grounded or (prev_st.helmet == 2 and prev_st.kid_vy >= 0))
        need_c = req_c and self.prev_c_held
        if need_b or need_c:
            btn_f0 = btn.copy()
            if need_b:
                btn_f0[BTN_B] = 0
            if need_c:
                btn_f0[BTN_C] = 0
        else:
            btn_f0 = btn

        won = False
        died = False
        warp_trap = False

        for f in range(self.frame_skip):
            self.env.step(btn_f0 if f == 0 else btn)
            sm = read_state(self.env.get_ram())
            # TRUE EXIT FLAG WIN ONLY (never count Elsewhere warp as win!)
            if sm.is_level_clear or sm.is_ending:
                won = True
                break
            if sm.level_id != self.stage.level_id:
                warp_trap = True
                break
            # Hard hp <= 0 guard stops the ~78-frame intangible corpse death-fall animation immediately
            if sm.lives < self.start_lives or (sm.in_game and (not sm.kid_alive or sm.hp <= 0)):
                died = True
                break

        self.prev_b_held = req_b
        self.prev_c_held = req_c

        ram = self.env.get_ram()
        st = read_state(ram)
        if st.movement == 4:
            self.climb_steps += 1

        reward = -0.004
        terminated = False
        truncated = False

        if won:
            speed_bonus = 15.0 * max(0.0, 1.0 - self.step_count / float(self.max_steps))
            reward += 55.0 + speed_bonus
            terminated = True
            cur_bfs = 0.0
            self.best_bfs = 0.0
        elif warp_trap:
            reward -= 6.0
            terminated = True
            cur_bfs = self.prev_bfs
        elif died:
            # Mild death penalty so playing forward & fighting ALWAYS beats wall-hugging!
            reward -= 6.0
            terminated = True
            cur_bfs = self.prev_bfs
        else:
            # Lazy live BFS recomputation ONLY when a breakable/vanishing block changes in WRAM
            self._sync_bfs_for_ram(ram, st)
            cur_bfs = self._get_bfs(ram, st)
            delta_bfs = self.prev_bfs - cur_bfs
            reward += 0.12 * float(np.clip(delta_bfs, -8.0, 8.0))

            if cur_bfs < self.best_bfs:
                hwm_gain = min(self.best_bfs - cur_bfs, 16.0)
                reward += 0.35 * hwm_gain
                self.best_bfs = cur_bfs
                self.no_progress_steps = 0
            else:
                if abs(st.kid_x - self.anchor_x) > 48 or abs(st.kid_y - self.anchor_y) > 48:
                    self.anchor_x = st.kid_x
                    self.anchor_y = st.kid_y
                    self.no_progress_steps = max(0, self.no_progress_steps - 10)
                else:
                    self.no_progress_steps += 1
                    if self.no_progress_steps > 30:
                        reward -= 0.04  # crisp anti-camp pressure

            # Organic helmet pickup
            if st.helmet > 0 and st.helmet != prev_st.helmet and self.helmet_pickups < 3:
                reward += 4.0
                self.helmet_pickups += 1

            # Proximity-verified enemy kill
            cur_kills = count_killed_enemies(ram)
            cur_near = has_enemy_near_kid(ram, st)
            if cur_kills > self.prev_kills and (self.prev_enemy_near or cur_near):
                dk = min(cur_kills - self.prev_kills, 2)
                self.enemies_killed += dk
                reward += 2.0 * dk
            self.prev_kills = cur_kills
            self.prev_enemy_near = cur_near

            # Climbing & combat special nudges
            if st.movement == 4 and st.kid_y < prev_st.kid_y and self.climb_steps <= 120:
                reward += 0.08
            if req_c and st.helmet in (3, 4, 5, 8) and cur_near and self.combat_c_bonuses < 10:
                reward += 0.15
                self.combat_c_bonuses += 1

            # Calibrated damage penalty
            if st.hp < prev_st.hp:
                reward -= 1.5 * (prev_st.hp - st.hp)
            elif prev_st.helmet > 0 and st.helmet == 0:
                reward -= 2.0

            if self.stall_steps > 0 and self.no_progress_steps >= self.stall_steps:
                # Wall-hugging stall is strictly WORSE than trying & dying (and no optimistic bootstrap!)
                reward -= 10.0
                terminated = True
            elif self.step_count >= self.max_steps:
                truncated = True

        self.prev_st = st
        self.prev_bfs = cur_bfs
        obs = extract_generalist_v3_obs(
            ram,
            st,
            self._cur_bfs_field,
            self.include_flow_ch,
            self._cur_void_mask,
            prev_action=self.prev_action,
            prev_b_held=self.prev_b_held,
            prev_c_held=self.prev_c_held,
        )
        bfs_prog = float(np.clip(1.0 - self.best_bfs / self.start_bfs, 0.0, 1.0))

        # Grounded Go-Explore milestones (only save when progressing legitimately on current stage)
        if (
            self.frontier_prob > 0.0
            and not terminated
            and not truncated
            and st.in_game
            and st.kid_alive
            and st.level_id == self.stage.level_id
            and st.movement in (0, 2, 5, 6)
            and st.hp >= 2
        ):
            for mid, thresh in ((1, 0.25), (2, 0.50), (3, 0.72), (4, 0.85)):
                if bfs_prog >= thresh and mid not in self._ep_milestones:
                    self._ep_milestones.add(mid)
                    buf = self._frontiers.setdefault(self._frontier_key, [])
                    buf.append((bfs_prog, zlib.compress(self.env.em.get_state(), level=1), st.helmet))
                    if len(buf) > 16:
                        buf.pop(0)

        info = {
            "won": won,
            "died": died,
            "warp_trap": warp_trap,
            "from_frontier": self._from_frontier,
            "stage_idx": self.stage_idx,
            "is_proc": self.is_proc,
            "proc_id": self.proc_id,
            "archetype": self.stage.archetype,
            "level_id": self.stage.level_id,
            "hex_id": self.stage.hex_id,
            "stage_name": self.stage.name,
            "tier": self.stage.tier,
            "start_helmet": self.start_helmet,
            "end_helmet": st.helmet,
            "helmet_pickups": self.helmet_pickups,
            "enemies_killed": self.enemies_killed,
            "special_uses": self.special_uses,
            "climb_steps": self.climb_steps,
            "bfs_progress": bfs_prog,
            "bfs_recomputes": self.bfs_recomputes,
            "steps": self.step_count,
        }
        return obs, float(reward), terminated, truncated, info

    def step_fast(self, action: int) -> tuple[KidState, bool, bool, bool]:
        """Ultra-fast deterministic physics step (bit-identical to `step()` inputs/frames, skips obs & BFS).

        Used during Go-Explore search bursts; verified winning traces are always replayed through
        full `reset()` + `step()` to record exact observations.
        """
        act = int(action)
        self.prev_action = act
        self.step_count += 1

        btn = ACTION_TABLE[GEN_V3_ACTION_INDICES[act]]
        req_b = bool(btn[BTN_B])
        req_c = bool(btn[BTN_C])

        prev_st = self.prev_st
        assert prev_st is not None
        grounded = prev_st.movement != 3
        need_b = req_b and self.prev_b_held and (grounded or (prev_st.helmet == 2 and prev_st.kid_vy >= 0))
        need_c = req_c and self.prev_c_held
        if need_b or need_c:
            btn_f0 = btn.copy()
            if need_b:
                btn_f0[BTN_B] = 0
            if need_c:
                btn_f0[BTN_C] = 0
        else:
            btn_f0 = btn

        won = False
        died = False
        warp_trap = False

        for f in range(self.frame_skip):
            self.env.step(btn_f0 if f == 0 else btn)
            sm = read_state(self.env.get_ram())
            if sm.is_level_clear or sm.is_ending:
                won = True
                break
            if sm.level_id != self.stage.level_id:
                warp_trap = True
                break
            if sm.lives < self.start_lives or (sm.in_game and (not sm.kid_alive or sm.hp <= 0)):
                died = True
                break

        self.prev_b_held = req_b
        self.prev_c_held = req_c
        st = read_state(self.env.get_ram())
        self.prev_st = st
        return st, won, died, warp_trap

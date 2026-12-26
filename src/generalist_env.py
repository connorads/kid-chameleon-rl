"""Honest multi-stage, multi-helmet zero-demo PPO environment (v2 Generalist).

Key fixes over v1 NaturalKidEnv:
1. TRUE FLAG WINS ONLY: `won` triggers ONLY on `st.is_level_clear` (or `st.is_ending`).
   Stepping onto an Elsewhere telepad (`level_id != stage.level_id` without `is_level_clear`)
   is cleanly flagged as `warp_trap=True`, `won=False` with a -5.0 penalty (zero reward hacking!).
2. GRAVITY-AWARE PLATFORMER BFS: uses `src.platformer_bfs.compute_gravity_bfs` so vertical
   climbs guide Kid along jumpable ledges & staircases instead of pointing into ceilings.
3. FULL-SCREEN 19x13x5 SPATIAL TENSOR + 94 EGO FLOATS: sees the full Mega Drive viewport.
4. CRISP 20 HZ PLATFORMING (`frame_skip=3`): sharper jump timing & enemy avoidance.
5. GO-EXPLORE SELF-FRONTIERS: saves grounded, healthy milestone snapshots (25/50/75%) per stage
   so PPO can practise late-stage rooms and still verify full-stage flag clears from spawn!
"""
from __future__ import annotations

import json
import zlib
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
from src.generalist_obs import GEN_ACTION_INDICES, extract_generalist_obs
from src.kc_ram import KidState, read_state
from src.natural_env import count_killed_enemies, has_enemy_near_kid
from src.platformer_bfs import compute_gravity_bfs_and_void

BTN_B = BTN_IDX["B"]
BTN_C = BTN_IDX["C"]


@dataclass
class BenchStage:
    level_id: int
    hex_id: str
    name: str
    tier: str
    state_bytes: bytes
    start_bfs: int
    murder_wall: bool


def load_bench_split(bench_dir: str | Path = "archives/generalist_bench", split: str = "train") -> list[BenchStage]:
    p = Path(bench_dir)
    manifest = json.loads((p / "manifest.json").read_text())
    out: list[BenchStage] = []
    for item in manifest[split]:
        raw = zlib.decompress((p / item["state_file"]).read_bytes())
        out.append(
            BenchStage(
                level_id=int(item["level_id"]),
                hex_id=str(item["hex_id"]),
                name=str(item["name"]),
                tier=str(item["tier"]),
                state_bytes=raw,
                start_bfs=int(item["start_bfs"]),
                murder_wall=bool(item.get("murder_wall", False)),
            )
        )
    return out


class GeneralistKidEnv:
    def __init__(
        self,
        bench_dir: str | Path = "archives/generalist_bench",
        split: str = "train",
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
        all_stages = load_bench_split(bench_dir, split=split)
        self.stages = [all_stages[i] for i in stage_indices] if stage_indices is not None else all_stages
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

        # Per-stage gravity-BFS distance + bottomless-pit void mask cache
        self._bfs_cache: dict[int, tuple[np.ndarray, int, int]] = {}
        self._void_cache: dict[int, np.ndarray] = {}
        bfs_npz = Path(bench_dir) / "bfs_cache.npz"
        if bfs_npz.exists():
            with np.load(bfs_npz) as zf:
                for k in zf.files:
                    lid = int(k.split("_")[1])
                    arr = zf[k]
                    if k.startswith("d_"):
                        self._bfs_cache[lid] = (arr, int(arr.shape[1]), int(arr.shape[0]))
                    elif k.startswith("v_"):
                        self._void_cache[lid] = arr.astype(np.bool_)
        self._frontiers: dict[int, list[tuple[float, bytes, int]]] = {}
        self._ep_milestones: set[int] = set()
        self._from_frontier = False
        self._noop = np.zeros(12, dtype=np.int8)

        self.stage = self.stages[0]
        self.stage_idx = 0
        self.start_helmet = 0
        self.step_count = 0
        self.prev_action = 0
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

    def _get_bfs_field(self, ram: np.ndarray, st: KidState) -> tuple[np.ndarray, int, int] | None:
        cached = self._bfs_cache.get(st.level_id)
        if cached is None:
            res = compute_gravity_bfs_and_void(ram, st)
            if res is not None:
                dist, vmask, wb, hb = res
                self._bfs_cache[st.level_id] = (dist, wb, hb)
                self._void_cache[st.level_id] = vmask
                cached = (dist, wb, hb)
        return cached

    def _get_void_mask(self, ram: np.ndarray, st: KidState) -> np.ndarray | None:
        self._get_bfs_field(ram, st)
        return self._void_cache.get(st.level_id)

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
        jitter_frames: int | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        if stage_idx is None:
            if stage_probs is not None:
                stage_idx = int(self.rng.choice(len(self.stages), p=stage_probs))
            else:
                stage_idx = int(self.rng.integers(0, len(self.stages)))
        self.stage_idx = stage_idx
        self.stage = self.stages[stage_idx]

        if helmet_id is None:
            if self.rng.random() < self.random_helmet_prob:
                helmet_id = int(self.rng.integers(1, 10))
            else:
                helmet_id = 0
        self.start_helmet = helmet_id

        frontiers = self._frontiers.get(self.stage.level_id)
        use_frontier = bool(
            self.frontier_prob > 0.0
            and frontiers
            and jitter_frames is None
            and self.rng.random() < self.frontier_prob
        )
        self._from_frontier = use_frontier
        self._ep_milestones = set()

        if use_frontier and frontiers:
            _, f_state_z, f_hlm = frontiers[int(self.rng.integers(0, len(frontiers)))]
            self.env.em.set_state(zlib.decompress(f_state_z))
            self.start_helmet = f_hlm
        elif helmet_id > 0:
            b = bytearray(self.stage.state_bytes)
            patch_wram_u16(b, ADDR_HELMET_AVAIL, helmet_id)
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
        cur_bfs = self._get_bfs(ram, st)

        self.step_count = 0
        self.prev_action = 0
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

        obs = extract_generalist_obs(ram, st, self._get_bfs_field(ram, st), self.include_flow_ch, self._get_void_mask(ram, st))
        return obs, {
            "stage_idx": stage_idx,
            "level_id": self.stage.level_id,
            "stage_name": self.stage.name,
            "tier": self.stage.tier,
            "start_helmet": self.start_helmet,
        }

    def step(self, action: int) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        act = int(action)
        if self.sticky_prob > 0.0 and self.step_count > 0 and self.rng.random() < self.sticky_prob:
            act = self.prev_action
        self.prev_action = act
        self.step_count += 1

        btn = ACTION_TABLE[GEN_ACTION_INDICES[act]]
        req_b = bool(btn[BTN_B])
        req_c = bool(btn[BTN_C])
        if req_c:
            self.special_uses += 1

        prev_st = self.prev_st
        assert prev_st is not None
        grounded = prev_st.movement != 3
        need_b = req_b and self.prev_b_held and grounded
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
            if sm.lives < self.start_lives or (not sm.kid_alive and sm.in_game):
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

            # Calibrated damage penalty (discourages sloppy hits without creating corner-hugging fear!)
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
        obs = extract_generalist_obs(ram, st, self._get_bfs_field(ram, st), self.include_flow_ch, self._get_void_mask(ram, st))
        bfs_prog = float(np.clip(1.0 - self.best_bfs / self.start_bfs, 0.0, 1.0))

        # Go-Explore grounded milestones (only save when progressing legitimately on current stage)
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
                    buf = self._frontiers.setdefault(self.stage.level_id, [])
                    buf.append((bfs_prog, zlib.compress(self.env.em.get_state(), level=1), st.helmet))
                    if len(buf) > 16:
                        buf.pop(0)

        info = {
            "won": won,
            "died": died,
            "warp_trap": warp_trap,
            "from_frontier": self._from_frontier,
            "stage_idx": self.stage_idx,
            "level_id": self.stage.level_id,
            "stage_name": self.stage.name,
            "tier": self.stage.tier,
            "start_helmet": self.start_helmet,
            "end_helmet": st.helmet,
            "helmet_pickups": self.helmet_pickups,
            "enemies_killed": self.enemies_killed,
            "special_uses": self.special_uses,
            "climb_steps": self.climb_steps,
            "bfs_progress": bfs_prog,
            "steps": self.step_count,
        }
        return obs, float(reward), terminated, truncated, info

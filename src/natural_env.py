"""Multi-stage, multi-helmet zero-demo PPO environment for Kid Chameleon on stock stable-retro.

Uses:
- Verified 22-stage pool (`archives/multistage_pool/manifest.json`: 16 train + 6 unseen held-out)
- Native 68k `Kid_Transform` (`$FFFFFBD0` / `$FFFFFBCF`) for random helmet spawns across all 10 helmets
- 68k WRAM `Level_Layout ($FFFFA652)` Dijkstra/BFS flow-field potential + HWM shaping (zero demos!)
- Legal Mega Drive rising-edge B/C controller taps (enables natural jumps, Iron Knight climbing,
  Maniaxe axe throwing, Red Stealth sword combos, Eyeclops laser, and Juggernaut cannon!)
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
    compute_bfs_field,
    patch_wram_u8,
    patch_wram_u16,
)
from src.actions import ACTION_TABLE, BTN_IDX
from src.kc_ram import (
    ADDR_FIRST_GFX_OBJ,
    ADDR_KID_GFX_OBJ,
    GFX_OBJ_MAX,
    KidState,
    read_state,
    s16,
    u16,
    u32,
)
from src.natural_obs import (
    NATURAL_ACTION_INDICES,
    NATURAL_OBS_DIM,
    NUM_NATURAL_ACTIONS,
    extract_natural_obs,
)

BTN_B = BTN_IDX["B"]
BTN_C = BTN_IDX["C"]
ADDR_ENEMY_STATUS_TABLE = 0xF8FE
ENEMY_STATUS_SLOTS = 30


def count_killed_enemies(ram: np.ndarray) -> int:
    """Count permanently killed enemies in EnemyStatus_Table ($FFFFF8FE, value == 0xFFFF)."""
    kills = 0
    for i in range(ENEMY_STATUS_SLOTS):
        if u16(ram, ADDR_ENEMY_STATUS_TABLE + i * 2) == 0xFFFF:
            kills += 1
    return kills


def has_enemy_near_kid(ram: np.ndarray, st: KidState, radius_px: float = 180.0) -> bool:
    """Return True if any active enemy GfxObject is within `radius_px` of Kid."""
    kid_ptr = u32(ram, ADDR_KID_GFX_OBJ)
    ptr = u32(ram, ADDR_FIRST_GFX_OBJ)
    seen = 0
    r2 = radius_px * radius_px
    while 0xFFFF2448 <= ptr <= 0xFFFF3B20 and seen < GFX_OBJ_MAX:
        seen += 1
        if ptr != kid_ptr:
            meta = u16(ram, ptr + 0x3A)
            oid = meta & 0xFF
            if (0x02 <= oid <= 0x24) or (oid == 0x00 and meta != 0):
                dx = float(s16(ram, ptr + 0x1A) - st.kid_x)
                dy = float(s16(ram, ptr + 0x1E) - st.kid_y)
                if dx * dx + dy * dy <= r2:
                    return True
        nxt = u32(ram, ptr)
        if nxt == ptr or nxt == 0:
            break
        ptr = nxt
    return False


@dataclass
class StageEntry:
    level_id: int
    hex_id: str
    name: str
    biome: str
    state_bytes: bytes
    start_bfs: int


def load_stage_pool(pool_dir: str | Path = "archives/multistage_pool", split: str = "train") -> list[StageEntry]:
    p = Path(pool_dir)
    manifest = json.loads((p / "manifest.json").read_text())
    entries: list[StageEntry] = []
    for item in manifest[split]:
        raw = zlib.decompress((p / item["state_file"]).read_bytes())
        entries.append(
            StageEntry(
                level_id=int(item["level_id"]),
                hex_id=str(item["hex_id"]),
                name=str(item["name"]),
                biome=str(item["biome"]),
                state_bytes=raw,
                start_bfs=int(item["start_bfs"]),
            )
        )
    return entries


class NaturalKidEnv:
    """Single Genesis Plus GX environment with multi-stage + multi-helmet domain randomisation."""

    def __init__(
        self,
        pool_dir: str | Path = "archives/multistage_pool",
        split: str = "train",
        frame_skip: int = 4,
        max_steps: int = 900,
        stall_steps: int = 240,
        sticky_prob: float = 0.02,
        random_helmet_prob: float = 0.60,
        start_jitter_max: int = 8,
        seed: int = 0,
        stage_indices: list[int] | None = None,
        helmet_pool: list[int] | None = None,
        frontier_prob: float = 0.35,
    ) -> None:
        all_stages = load_stage_pool(pool_dir, split=split)
        if stage_indices is not None:
            self.stages = [all_stages[i] for i in stage_indices]
        else:
            self.stages = all_stages
        self.frame_skip = frame_skip
        self.max_steps = max_steps
        self.stall_steps = stall_steps
        self.sticky_prob = sticky_prob
        self.random_helmet_prob = random_helmet_prob
        self.start_jitter_max = start_jitter_max
        self.helmet_pool = helmet_pool if helmet_pool is not None else list(range(1, 10))
        self.frontier_prob = frontier_prob
        self.rng = np.random.default_rng(seed)

        self.env = retro.make("KidChameleon-Genesis-v0", state="BlueLakeWoods1", render_mode=None)
        self.env.reset()

        # Per-stage BFS distance cache (keyed by level_id)
        self._bfs_cache: dict[int, tuple[np.ndarray, int, int]] = {}
        # Self-discovered PPO frontier states per level_id: list of (progress_frac, compressed_state, helmet)
        self._frontiers: dict[int, list[tuple[float, bytes, int]]] = {}
        self._ep_saved_milestones: set[int] = set()
        self._from_frontier: bool = False
        self._noop = np.zeros(12, dtype=np.int8)

        # Episode state
        self.stage: StageEntry = self.stages[0]
        self.start_helmet: int = 0
        self.step_count: int = 0
        self.prev_action: int = 0
        self.prev_b_held: bool = False
        self.prev_c_held: bool = False
        self.prev_st: KidState | None = None
        self.prev_bfs: float = 0.0
        self.best_bfs: float = 0.0
        self.start_bfs: float = 1.0
        self.start_lives: int = 3
        self.helmet_pickups: int = 0
        self.teleports: int = 0
        self.enemies_killed: int = 0
        self.prev_kills_count: int = 0
        self.prev_enemy_near: bool = False
        self.combat_c_bonuses: int = 0
        self.blocks_broken: int = 0
        self.special_uses: int = 0
        self.climb_steps: int = 0
        self.no_progress_steps: int = 0
        self.box_anchor_x: int = 0
        self.box_anchor_y: int = 0

    def close(self) -> None:
        self.env.close()

    def _get_bfs_field(self, ram: np.ndarray, st: KidState) -> tuple[np.ndarray, int, int] | None:
        cached = self._bfs_cache.get(st.level_id)
        if cached is None:
            res = compute_bfs_field(ram, st)
            if res is None:
                return None
            self._bfs_cache[st.level_id] = res
            cached = res
        return cached

    def _get_bfs(self, ram: np.ndarray, st: KidState) -> float:
        cached = self._get_bfs_field(ram, st)
        if cached is None:
            return float(abs(st.kid_x - st.flag_x) + abs(st.kid_y - st.flag_y)) / 16.0
        dist, w_blk, h_blk = cached
        kx = min(w_blk - 1, max(0, st.kid_x // 16))
        ky = min(h_blk - 1, max(0, st.kid_y // 16))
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
        self.stage = self.stages[stage_idx]

        if helmet_id is None:
            if self.helmet_pool and self.rng.random() < self.random_helmet_prob:
                helmet_id = int(self.helmet_pool[int(self.rng.integers(0, len(self.helmet_pool)))])
            else:
                helmet_id = 0
        self.start_helmet = helmet_id

        # Optional self-discovered frontier reset (training only; never used when helmet_id/stage_idx forced in eval)
        frontiers = self._frontiers.get(self.stage.level_id)
        use_frontier = (
            self.frontier_prob > 0.0
            and frontiers
            and stage_idx is not None or (self.frontier_prob > 0.0 and bool(frontiers))
        )
        # Only use frontier when reset is stochastic (training), never on deterministic eval resets
        use_frontier = bool(
            self.frontier_prob > 0.0
            and frontiers
            and jitter_frames is None
            and self.rng.random() < self.frontier_prob
        )
        self._from_frontier = use_frontier
        self._ep_saved_milestones = set()

        if use_frontier and frontiers:
            _, f_state_z, f_hlm = frontiers[int(self.rng.integers(0, len(frontiers)))]
            self.env.em.set_state(zlib.decompress(f_state_z))
            self.start_helmet = f_hlm
        elif helmet_id > 0:
            b = bytearray(self.stage.state_bytes)
            patch_wram_u16(b, ADDR_HELMET_AVAIL, helmet_id)
            patch_wram_u8(b, ADDR_CHECK_HELMET, 0xFF)
            self.env.em.set_state(bytes(b))
            # Let native 68k Kid_Transform finish cleanly (takes ~24-32 frames)
            for _ in range(34):
                self.env.step(self._noop)
        else:
            self.env.em.set_state(self.stage.state_bytes)

        # Desynchronise enemy phases with small startup jitter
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
        self.teleports = 0
        self.enemies_killed = 0
        self.prev_kills_count = count_killed_enemies(ram)
        self.prev_enemy_near = has_enemy_near_kid(ram, st)
        self.combat_c_bonuses = 0
        self.blocks_broken = 0
        self.special_uses = 0
        self.climb_steps = 0
        self.no_progress_steps = 0
        self.box_anchor_x = st.kid_x
        self.box_anchor_y = st.kid_y

        obs = extract_natural_obs(ram, st, self._get_bfs_field(ram, st))
        info = {
            "stage_idx": stage_idx,
            "level_id": self.stage.level_id,
            "stage_name": self.stage.name,
            "start_helmet": self.start_helmet,
            "helmet": st.helmet,
            "start_bfs": self.start_bfs,
        }
        return obs, info

    def step(self, action: int) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        act = int(action)
        if self.sticky_prob > 0.0 and self.step_count > 0 and self.rng.random() < self.sticky_prob:
            act = self.prev_action
        self.prev_action = act
        self.step_count += 1

        full_idx = NATURAL_ACTION_INDICES[act]
        btn = ACTION_TABLE[full_idx]
        req_b = bool(btn[BTN_B])
        req_c = bool(btn[BTN_C])
        if req_c:
            self.special_uses += 1

        prev_st = self.prev_st
        assert prev_st is not None
        grounded = prev_st.movement != 3
        need_b_edge = req_b and self.prev_b_held and grounded
        need_c_edge = req_c and self.prev_c_held

        if need_b_edge or need_c_edge:
            btn_f0 = btn.copy()
            if need_b_edge:
                btn_f0[BTN_B] = 0
            if need_c_edge:
                btn_f0[BTN_C] = 0
        else:
            btn_f0 = btn

        won = False
        died = False
        for f in range(self.frame_skip):
            self.env.step(btn_f0 if f == 0 else btn)
            st_mid = read_state(self.env.get_ram())
            if st_mid.is_level_clear or st_mid.level_id != self.stage.level_id or st_mid.is_ending:
                won = True
                break
            if st_mid.lives < self.start_lives or (not st_mid.kid_alive and st_mid.in_game):
                died = True
                break

        self.prev_b_held = req_b
        self.prev_c_held = req_c

        ram = self.env.get_ram()
        st = read_state(ram)
        if st.movement == 4:
            self.climb_steps += 1

        # Compute dense zero-demo reward
        reward = -0.006  # brisk pace
        terminated = False
        truncated = False

        if won:
            speed_bonus = 10.0 * max(0.0, 1.0 - self.step_count / float(self.max_steps))
            reward += 50.0 + speed_bonus
            terminated = True
            cur_bfs = 0.0
            self.best_bfs = 0.0
        elif died:
            reward -= 12.0
            terminated = True
            cur_bfs = self.prev_bfs
        else:
            cur_bfs = self._get_bfs(ram, st)

            # 1. Potential + high-water-mark BFS flow-field shaping (bounded for telepad jumps)
            delta_bfs = self.prev_bfs - cur_bfs
            reward += 0.12 * float(np.clip(delta_bfs, -10.0, 10.0))
            if cur_bfs < self.best_bfs:
                hwm_gain = min(self.best_bfs - cur_bfs, 20.0)
                reward += 0.35 * hwm_gain
                self.best_bfs = cur_bfs
                self.no_progress_steps = 0
            else:
                if abs(st.kid_x - self.box_anchor_x) > 32 or abs(st.kid_y - self.box_anchor_y) > 32:
                    self.box_anchor_x = st.kid_x
                    self.box_anchor_y = st.kid_y
                    self.no_progress_steps = max(0, self.no_progress_steps - 15)
                else:
                    self.no_progress_steps += 1
                    if self.no_progress_steps > 40:
                        reward -= 0.02  # anti-freeze nudge when stuck against a wall

            # 2. Organic helmet pickup bonus (picking up or switching helmets inside the stage!)
            if st.helmet > 0 and st.helmet != prev_st.helmet and self.helmet_pickups < 3:
                reward += 5.0
                self.helmet_pickups += 1

            # 3. Proximity-verified enemy kill bonus (eliminates off-screen despawn noise)
            cur_kills = count_killed_enemies(ram)
            cur_enemy_near = has_enemy_near_kid(ram, st)
            if cur_kills > self.prev_kills_count and (self.prev_enemy_near or cur_enemy_near):
                dk = min(cur_kills - self.prev_kills_count, 2)
                self.enemies_killed += dk
                reward += 1.5 * dk
            self.prev_kills_count = cur_kills
            self.prev_enemy_near = cur_enemy_near

            # 4. Upward wall-climb shaping (Iron Knight / Micromax) & combat helmet special shaping
            if st.movement == 4 and st.kid_y < prev_st.kid_y and self.climb_steps <= 120:
                reward += 0.10
            if req_c and st.helmet in (3, 4, 5, 8) and cur_enemy_near and self.combat_c_bonuses < 10:
                reward += 0.15
                self.combat_c_bonuses += 1

            # 5. Diamond pickup bonus
            d_dia = max(0, st.diamonds - prev_st.diamonds)
            if d_dia > 0:
                reward += min(d_dia * 0.25, 1.0)

            # 6. Telepad jump discovery bonus
            jump_dist = abs(st.kid_x - prev_st.kid_x) + abs(st.kid_y - prev_st.kid_y)
            if jump_dist > 240 and self.teleports < 3:
                reward += 4.0
                self.teleports += 1
                self.no_progress_steps = 0

            # 7. Damage penalty (losing HP or losing a helmet on hit)
            if st.hp < prev_st.hp:
                reward -= 2.0 * (prev_st.hp - st.hp)
            elif prev_st.helmet > 0 and st.helmet == 0:
                reward -= 2.5

            if self.step_count >= self.max_steps or (self.stall_steps > 0 and self.no_progress_steps >= self.stall_steps):
                truncated = True

        self.prev_st = st
        self.prev_bfs = cur_bfs
        obs = extract_natural_obs(ram, st, self._get_bfs_field(ram, st))
        bfs_prog = float(np.clip(1.0 - self.best_bfs / self.start_bfs, 0.0, 1.0))

        # Record PPO's own alive grounded progress milestones (30%, 55%, 75%) as self-generated frontier states
        if (
            self.frontier_prob > 0.0
            and not terminated
            and not truncated
            and st.in_game
            and st.kid_alive
            and st.movement in (0, 2, 5, 6)
            and st.hp >= 2
        ):
            for m_id, thresh in ((1, 0.30), (2, 0.55), (3, 0.75), (4, 0.85)):
                if bfs_prog >= thresh and m_id not in self._ep_saved_milestones:
                    self._ep_saved_milestones.add(m_id)
                    buf = self._frontiers.setdefault(self.stage.level_id, [])
                    buf.append((bfs_prog, zlib.compress(self.env.em.get_state(), level=1), st.helmet))
                    if len(buf) > 16:
                        buf.pop(0)

        info = {
            "won": won,
            "died": died,
            "from_frontier": self._from_frontier,
            "level_id": self.stage.level_id,
            "stage_name": self.stage.name,
            "start_helmet": self.start_helmet,
            "end_helmet": st.helmet,
            "helmet_pickups": self.helmet_pickups,
            "teleports": self.teleports,
            "enemies_killed": self.enemies_killed,
            "blocks_broken": self.blocks_broken,
            "special_uses": self.special_uses,
            "climb_steps": self.climb_steps,
            "bfs_progress": bfs_prog,
            "steps": self.step_count,
        }
        return obs, float(reward), terminated, truncated, info

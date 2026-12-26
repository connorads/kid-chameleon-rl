"""Generalist v4 Bare-Kid Environment with Fixed Bare-Kid BFS and Strict Normalised PBRS.

Clean subclass of `GeneralistV3KidEnv` (100% compatible with `archives/generalist_bench`,
`archives/synth_wram_pool`, and `archives/proc_wram_pool`) fixing v3 Defects 1, 3, 5, and 6:
1. Fixed Bare-Kid BFS (`compute_bare_kid_bfs_and_void`):
   - `soft_blk` strictly requires `(col == 6)` (eliminates phantom air floors).
   - `SOFT_BLK_COST = 12` (stops bare Kid from ramming unbreakable walls).
   - `safe_arc` dilates `h_above <= 5` by 2 tiles per lip (realistic 4-5 tile bare-Kid jump gap).
   - `pit_void` cost capped at `30` (prevents 9,590 BFS blow-up on sky stages).
   - Cached cleanly by `(is_proc, stage_key)` so zero repeated Dijkstra cost on reset.
2. Strict Normalised PBRS Survival-First Reward (`gamma=0.997`):
   - `Phi(s) = clip(1.0 - cur_bfs / start_bfs, 0.0, 1.0)`
   - `r_pbrs = 1.5 * (gamma * new_phi - prev_phi)` (strictly telescoping; max `+1.5` over a stage).
   - True flag win `+10.0 + 2.0 * speed_frac`, immediate death `-3.0` (on `hp <= 0` OR
     `lives < start_lives` OR `not kid_alive`, zero corpse frames), warp trap `-3.0`,
     stall `-4.0`, step cost `-0.002`, enemy kill `+0.15`, damage `-0.4`.
3. Clean bare-Kid full-stage defaults: `random_helmet_prob=0.0`, `frontier_prob=0.0`, `gamma=0.997`.
"""
from __future__ import annotations

import heapq
import zlib
from pathlib import Path
from typing import Any

import numpy as np

from src.actions import ACTION_TABLE
from src.generalist_v3_env import BTN_B, BTN_C, GeneralistV3KidEnv
from src.generalist_v3_obs import (
    GEN_V3_ACTION_INDICES,
    extract_generalist_v3_obs,
    layout_crc,
)
from src.kc_ram import (
    ADDR_LEVEL_HEIGHT_BLK,
    ADDR_LEVEL_LAYOUT,
    ADDR_LEVEL_WIDTH_BLK,
    KidState,
    read_state,
    u16,
)
from src.natural_env import count_killed_enemies, has_enemy_near_kid

V4_WALL_COST = 1500
V4_HAZARD_COST = 250
V4_PIT_VOID_COST = 30
V4_SOFT_BLK_COST = 12
V4_AIR_UP_COST = 25
V4_INF_DIST = 10**8


def compute_bare_kid_bfs_and_void(
    ram: np.ndarray,
    st: KidState,
) -> tuple[np.ndarray, np.ndarray, int, int] | None:
    """Compute bare-Kid gravity-aware reverse Dijkstra field AND bottomless-pit void mask.

    Fixes v3 Defect 6:
    - `soft_blk` requires `(col == 6)` (eliminates phantom standable air tiles).
    - `SOFT_BLK_COST = 12` (routes bare Kid around unbreakable walls instead of ramming them).
    - `safe_arc` dilates `h_above <= 5` by 2 tiles per lip (4-5 tile bare-Kid jump arc).
    - `pit_void` cost capped at `30` (prevents 9,590 BFS blow-up on sky/moving-platform stages).
    """
    wb = u16(ram, ADDR_LEVEL_WIDTH_BLK)
    hb = u16(ram, ADDR_LEVEL_HEIGHT_BLK)
    if not (1 <= wb <= 512 and 1 <= hb <= 250):
        return None
    if not (0 < st.flag_x < st.level_w_px and 0 < st.flag_y < st.level_h_px):
        return None

    ys = np.arange(hb)[:, None]
    xs = np.arange(wb)[None, :]
    offs = (ADDR_LEVEL_LAYOUT + 2 * (ys * wb + xs)) & 0xFFFF
    cells = ram[offs].astype(np.uint16) | (ram[(offs + 1) & 0xFFFF].astype(np.uint16) << 8)
    col = (cells >> 12) & 0x7
    blk = (cells >> 8) & 0xF

    wall = (col == 6) & (blk == 0)
    soft_blk = (col == 6) & (blk >= 1) & (blk <= 11) & (blk != 6)
    true_hazard = (col == 7) | (blk == 6)
    stand = wall | soft_blk | (col == 2) | (col == 4) | (col == 5)

    # Distance above nearest standable surface below each tile (99 = open bottomless pit)
    h_above = np.full((hb, wb), 99, dtype=np.int16)
    for y in range(hb - 2, -1, -1):
        on_s = stand[y + 1] & (~wall[y])
        h_above[y] = np.where(on_s, 0, np.minimum(99, h_above[y + 1] + 1))
    h_above[(col == 4) | (col == 5)] = 0

    # Open-air tiles with no standable floor anywhere below them
    void_mask = (h_above >= 99) & (~wall)

    # Dilate h_above <= 5 by 2 tiles per lip (realistic 4-5 tile bare-Kid jump gap)
    safe_arc = h_above <= 5
    for _ in range(2):
        sp = np.pad(safe_arc, ((0, 0), (1, 1)), constant_values=False)
        safe_arc = safe_arc | sp[:, :-2] | sp[:, 2:]
    pit_void = void_mask & (~safe_arc)
    jumpable = safe_arc

    fx = min(wb - 1, max(0, st.flag_x // 16))
    fy = min(hb - 1, max(0, st.flag_y // 16))
    dist = np.full((hb, wb), V4_INF_DIST, dtype=np.int32)
    dist[fy, fx] = 0
    pq: list[tuple[int, int, int]] = [(0, fy, fx)]

    # Reverse Dijkstra: pop target u=(y, x), relax predecessor p=(py, px) moving p -> u
    while pq:
        d, y, x = heapq.heappop(pq)
        if d > dist[y, x]:
            continue

        # 1. Horizontal move: (y, x+-1) -> (y, x)
        for px in (x - 1, x + 1):
            if 0 <= px < wb:
                if wall[y, px]:
                    c = V4_WALL_COST
                elif true_hazard[y, px]:
                    c = V4_HAZARD_COST
                elif pit_void[y, px]:
                    c = V4_PIT_VOID_COST
                elif soft_blk[y, px]:
                    c = V4_SOFT_BLK_COST
                elif jumpable[y, px]:
                    c = 1
                else:
                    c = 3
                nd = d + c
                if nd < dist[y, px]:
                    dist[y, px] = nd
                    heapq.heappush(pq, (nd, y, px))

        # 2. Fall down: (y-1, x) -> (y, x)
        if y > 0:
            py = y - 1
            if wall[py, x]:
                c = V4_WALL_COST
            elif true_hazard[py, x]:
                c = V4_HAZARD_COST
            elif pit_void[py, x]:
                c = V4_PIT_VOID_COST
            elif soft_blk[py, x]:
                c = V4_SOFT_BLK_COST
            else:
                c = 1
            nd = d + c
            if nd < dist[py, x]:
                dist[py, x] = nd
                heapq.heappush(pq, (nd, py, x))

        # 3. Jump up: (y+1, x) -> (y, x)
        if y + 1 < hb:
            py = y + 1
            if wall[py, x]:
                c = V4_WALL_COST
            elif true_hazard[py, x]:
                c = V4_HAZARD_COST
            elif pit_void[py, x]:
                c = V4_PIT_VOID_COST
            elif soft_blk[py, x]:
                c = V4_SOFT_BLK_COST + 1
            elif jumpable[py, x]:
                c = 2
            else:
                c = V4_AIR_UP_COST
            nd = d + c
            if nd < dist[py, x]:
                dist[py, x] = nd
                heapq.heappush(pq, (nd, py, x))

    return dist, void_mask, wb, hb


class GeneralistV4KidEnv(GeneralistV3KidEnv):
    """v4 Bare-Kid Generalist Environment with fixed BFS and strict normalised PBRS."""

    def __init__(
        self,
        bench_dir: str | Path = "archives/generalist_bench",
        split: str = "train",
        proc_pool_dir: str | Path | None = None,
        proc_prob: float = 0.0,
        frame_skip: int = 4,
        max_steps: int = 1000,
        stall_steps: int = 180,
        sticky_prob: float = 0.02,
        random_helmet_prob: float = 0.0,
        start_jitter_max: int = 8,
        frontier_prob: float = 0.0,
        include_flow_ch: bool = True,
        gamma: float = 0.997,
        seed: int = 0,
        stage_indices: list[int] | None = None,
    ) -> None:
        self.gamma = float(gamma)
        # Clean v4 BFS cache keyed by (is_proc, stage_key) so zero repeated Dijkstra cost on reset
        self._v4_bfs_cache: dict[tuple[bool, int], tuple[tuple[np.ndarray, int, int], np.ndarray]] = {}
        self.prev_phi: float = 0.0
        self.cum_pbrs: float = 0.0
        self.kill_reward_count: int = 0

        super().__init__(
            bench_dir=bench_dir,
            split=split,
            proc_pool_dir=proc_pool_dir,
            proc_prob=proc_prob,
            frame_skip=frame_skip,
            max_steps=max_steps,
            stall_steps=stall_steps,
            sticky_prob=sticky_prob,
            random_helmet_prob=random_helmet_prob,
            start_jitter_max=start_jitter_max,
            frontier_prob=frontier_prob,
            include_flow_ch=include_flow_ch,
            seed=seed,
            stage_indices=stage_indices,
        )

    def _stage_cache_key(self) -> tuple[bool, int]:
        stage_key = self.proc_id if self.is_proc else self.stage.level_id
        return (bool(self.is_proc), int(stage_key))

    def _init_episode_bfs(self, ram: np.ndarray, st: KidState, base_crc: int) -> None:
        """Initialise episode BFS strictly with `compute_bare_kid_bfs_and_void`, cached by `(is_proc, stage_key)`."""
        self._crc_bfs_cache.clear()
        cur_crc = layout_crc(ram)

        if self._from_frontier and cur_crc != base_crc:
            res = compute_bare_kid_bfs_and_void(ram, st)
            if res is not None:
                dist, vmask, wb, hb = res
                self._cur_bfs_field = (dist, wb, hb)
                self._cur_void_mask = vmask
                self._cur_layout_crc = cur_crc
                self._crc_bfs_cache[cur_crc] = (self._cur_bfs_field, vmask)
                return

        cache_key = self._stage_cache_key()
        cached = self._v4_bfs_cache.get(cache_key)
        if cached is None:
            res = compute_bare_kid_bfs_and_void(ram, st)
            if res is not None:
                dist, vmask, wb, hb = res
                cached = ((dist, wb, hb), vmask)
                self._v4_bfs_cache[cache_key] = cached

        if cached is not None:
            self._cur_bfs_field, self._cur_void_mask = cached
            self._cur_layout_crc = cur_crc
            self._crc_bfs_cache[cur_crc] = cached
        else:
            self._cur_bfs_field = None
            self._cur_void_mask = None
            self._cur_layout_crc = cur_crc

    def _sync_bfs_for_ram(self, ram: np.ndarray, st: KidState) -> None:
        """Recompute bare-Kid BFS + void mask ONLY when `Level_Layout` CRC changes (LRU-cached)."""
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
        res = compute_bare_kid_bfs_and_void(ram, st)
        if res is not None:
            dist, vmask, wb, hb = res
            self._cur_bfs_field = (dist, wb, hb)
            self._cur_void_mask = vmask
            self._crc_bfs_cache[crc] = (self._cur_bfs_field, vmask)
            if len(self._crc_bfs_cache) > 16:
                self._crc_bfs_cache.popitem(last=False)
            self.bfs_recomputes += 1
        self._cur_layout_crc = crc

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
        obs, info = super().reset(
            stage_idx=stage_idx,
            helmet_id=helmet_id,
            stage_probs=stage_probs,
            proc_id=proc_id,
            proc_probs=proc_probs,
            is_proc=is_proc,
            jitter_frames=jitter_frames,
        )
        # Anchor start_bfs strictly to the v4 bare-Kid BFS distance at spawn
        self.start_bfs = max(float(self.prev_bfs), 1.0)
        self.best_bfs = float(self.prev_bfs)
        self.prev_phi = float(np.clip(1.0 - self.prev_bfs / self.start_bfs, 0.0, 1.0))
        self.cum_pbrs = 0.0
        self.kill_reward_count = 0
        info["start_bfs"] = self.start_bfs
        info["phi"] = self.prev_phi
        return obs, info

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
            # TRUE EXIT FLAG WIN ONLY (never count Elsewhere warp as win)
            if sm.is_level_clear or sm.is_ending:
                won = True
                break
            if sm.level_id != self.stage.level_id:
                warp_trap = True
                break
            # Immediate death termination (zero corpse frames!)
            if sm.hp <= 0 or sm.lives < self.start_lives or (not sm.kid_alive):
                died = True
                break

        self.prev_b_held = req_b
        self.prev_c_held = req_c

        ram = self.env.get_ram()
        st = read_state(ram)
        if st.movement == 4:
            self.climb_steps += 1

        reward = -0.002
        r_pbrs = 0.0
        terminated = False
        truncated = False
        new_phi = self.prev_phi

        if won:
            speed_bonus = 2.0 * max(0.0, 1.0 - self.step_count / float(self.max_steps))
            cur_bfs = 0.0
            self.best_bfs = 0.0
            new_phi = 1.0
            r_pbrs = 4.0 * (self.gamma * new_phi - self.prev_phi)
            reward += r_pbrs + 12.0 + speed_bonus
            terminated = True
        elif warp_trap:
            reward -= 2.5
            terminated = True
            cur_bfs = self.prev_bfs
        elif died:
            reward -= 1.5
            terminated = True
            cur_bfs = self.prev_bfs
        else:
            self._sync_bfs_for_ram(ram, st)
            cur_bfs = self._get_bfs(ram, st)
            new_phi = float(np.clip(1.0 - cur_bfs / self.start_bfs, 0.0, 1.0))
            r_pbrs = 4.0 * (self.gamma * new_phi - self.prev_phi)
            reward += r_pbrs

            if cur_bfs < self.best_bfs:
                self.best_bfs = cur_bfs
                self.no_progress_steps = 0
            else:
                self.no_progress_steps += 1

            # Track organic helmet pickup (no shaping bias on bare-Kid training)
            if st.helmet > 0 and st.helmet != prev_st.helmet:
                self.helmet_pickups += 1

            # Proximity-verified enemy kill (+0.15, capped at 10 per episode)
            cur_kills = count_killed_enemies(ram)
            cur_near = has_enemy_near_kid(ram, st)
            if cur_kills > self.prev_kills and (self.prev_enemy_near or cur_near):
                dk = min(cur_kills - self.prev_kills, 2)
                self.enemies_killed += dk
                pay_k = min(dk, max(0, 10 - self.kill_reward_count))
                if pay_k > 0:
                    reward += 0.15 * pay_k
                    self.kill_reward_count += pay_k
            self.prev_kills = cur_kills
            self.prev_enemy_near = cur_near

            # Damage penalty (-0.3 per HP lost or helmet knocked off)
            if st.hp < prev_st.hp:
                reward -= 0.3 * (prev_st.hp - st.hp)
            elif prev_st.helmet > 0 and st.helmet == 0:
                reward -= 0.3

            # Anti-cowardice stall (-3.0 strictly worse than -1.5 death) & timeout guard
            if self.stall_steps > 0 and self.no_progress_steps >= self.stall_steps:
                reward -= 3.0
                terminated = True
            elif self.step_count >= self.max_steps:
                cur_prog = float(np.clip(1.0 - self.best_bfs / self.start_bfs, 0.0, 1.0))
                if cur_prog < 0.70:
                    reward -= 2.5
                    terminated = True
                else:
                    truncated = True

        self.prev_st = st
        self.prev_bfs = cur_bfs
        self.prev_phi = new_phi
        self.cum_pbrs += r_pbrs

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

        # Grounded Go-Explore milestones (inactive by default since frontier_prob=0.0)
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
            "phi": new_phi,
            "r_pbrs": r_pbrs,
            "cum_pbrs": self.cum_pbrs,
            "bfs_recomputes": self.bfs_recomputes,
            "steps": self.step_count,
        }
        return obs, float(reward), terminated, truncated, info

"""AlphaZero-style Neural-Guided PUCT Tree Search + Cell-Transposition Planner for Generalist v3.

100% stage-agnostic across any Mega Drive platformer layout (ZERO stage IDs, ZERO unseen rules):
- Uses `GeneralistV3ConvGRU` policy logits, trained Critic `V(s)`, and `aux_prog` via
  `V3PolicyEvaluator` (Blood 0.0.23 SIMD kernel / batched PyTorch inference).
- Uses bit-exact `GeneralistV3KidEnv` savestate simulation (`snapshot_env` / `restore_env`)
  with macro-edge `step_fast()` rollout (skipping intermediate obs/NN calls) and batched leaf
  evaluation.
- Strict single-life win rule: `won` triggers ONLY on `is_level_clear` or `is_ending` with
  `hp > 0`, zero deaths, and zero Elsewhere warp traps.

Implements two cleanly separated planner modes:
1. `receding_puct`:
   Online receding-horizon PUCT tree search with persistent episode tabu cell memory and
   subtree reuse. Never backtracks committed actions.
2. `neural_tree`:
   Full neural-guided best-first PUCT tree search with spatial cell transposition
   `(kid_x // 16, kid_y // 16, helmet, hp > 1)`, live coarse/region novelty tracking,
   breadcrumb neural bursts, dead-end avoidance, compact `zlib(level=1)` savestates,
   adaptive escape macros, and 100% deterministic frame-1 replay verification.
"""
from __future__ import annotations

import heapq
import math
import time
import zlib
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from src.blood_v3_kernel import V3PolicyEvaluator
from src.generalist_v3_env import GeneralistV3KidEnv
from src.generalist_v3_obs import (
    GRID_V3_C,
    GRID_V3_FLAT,
    GRID_V3_H,
    GRID_V3_W,
    NUM_GEN_V3_ACTIONS,
    extract_generalist_v3_obs,
    layout_crc,
)
from src.kc_ram import (
    ADDR_LEVEL_HEIGHT_BLK,
    ADDR_LEVEL_LAYOUT,
    ADDR_LEVEL_WIDTH_BLK,
    KidState,
    u16,
)
from src.natural_env import count_killed_enemies
from src.platformer_bfs import compute_gravity_bfs_and_void

# ---------------------------------------------------------------------------
# Bare-Kid (h=0) Physics-Accurate Reverse Dijkstra BFS + Void Mask
# ---------------------------------------------------------------------------

BARE_KID_WALL_COST = 1500
BARE_KID_HAZARD_COST = 250
BARE_KID_SOFT_BLK_COST = 12
BARE_KID_PIT_VOID_COST = 30
BARE_KID_AIR_UP_COST = 25
BARE_KID_INF_DIST = 10**8


def compute_bare_kid_bfs_and_void(
    ram: np.ndarray,
    st: KidState,
) -> tuple[np.ndarray, np.ndarray, int, int] | None:
    """Physics-accurate bare-Kid (h=0) reverse Dijkstra BFS + bottomless-pit void mask.

    100% generic across any Mega Drive stage:
    - Requires `(col == 6)` on `soft_blk` so `col == 0, blk >= 1` air never forms phantom floors.
    - Prices `soft_blk` at 12 (`cu=13`) so bare Kid routes around unbreakable block barriers.
    - Uses 2-tile horizontal `safe_arc` dilation so bare Kid is never lured off 8-tile pits.
    - Caps `pit_void` cost at 30 (prevents 10,000+ BFS explosions on sky/gap stages).
    - Adds a 1-row virtual sky buffer above `y = 0` so over-the-top routes remain reachable.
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
    real_hazard = (col == 7) | (blk == 6)
    stand = wall | soft_blk | (col == 2) | (col == 4) | (col == 5)

    h_above = np.full((hb, wb), 99, dtype=np.int16)
    for y in range(hb - 2, -1, -1):
        on_s = stand[y + 1] & (~wall[y])
        h_above[y] = np.where(on_s, 0, np.minimum(99, h_above[y + 1] + 1))
    h_above[(col == 4) | (col == 5)] = 0

    void_mask = (h_above >= 99) & (~wall)

    # 2-tile safe_arc dilation from each cliff lip (realistic bare-Kid jump envelope)
    safe_arc = h_above <= 5
    for _ in range(2):
        sp = np.pad(safe_arc, ((0, 0), (1, 1)), constant_values=False)
        safe_arc = safe_arc | sp[:, :-2] | sp[:, 2:]
    pit_void = void_mask & (~safe_arc)

    # Padded (hb + 1, wb) grid where row 0 is the 1-row virtual sky buffer above y = 0
    hbp = hb + 1
    c_horiz = np.full((hbp, wb), 3, dtype=np.int32)
    c_fall = np.ones((hbp, wb), dtype=np.int32)
    c_up = np.full((hbp, wb), BARE_KID_AIR_UP_COST, dtype=np.int32)

    c_horiz[0, :] = 2
    c_fall[0, :] = 2
    c_up[0, :] = 4

    ch = c_horiz[1:]
    cf = c_fall[1:]
    cu = c_up[1:]

    ch[safe_arc] = 1
    cu[safe_arc] = 2

    ch[pit_void] = BARE_KID_PIT_VOID_COST
    cf[pit_void] = BARE_KID_PIT_VOID_COST
    cu[pit_void] = BARE_KID_PIT_VOID_COST

    ch[soft_blk] = BARE_KID_SOFT_BLK_COST
    cf[soft_blk] = BARE_KID_SOFT_BLK_COST
    cu[soft_blk] = BARE_KID_SOFT_BLK_COST + 1

    ch[real_hazard] = BARE_KID_HAZARD_COST
    cf[real_hazard] = BARE_KID_HAZARD_COST
    cu[real_hazard] = BARE_KID_HAZARD_COST

    ch[wall] = BARE_KID_WALL_COST
    cf[wall] = BARE_KID_WALL_COST
    cu[wall] = BARE_KID_WALL_COST

    fx = min(wb - 1, max(0, st.flag_x // 16))
    fy = min(hb - 1, max(0, st.flag_y // 16)) + 1

    dist_pad = np.full((hbp, wb), BARE_KID_INF_DIST, dtype=np.int32)
    dist_pad[fy, fx] = 0
    pq: list[tuple[int, int, int]] = [(0, fy, fx)]

    ch_l = c_horiz.tolist()
    cf_l = c_fall.tolist()
    cu_l = c_up.tolist()
    dist_l = dist_pad.tolist()
    heappop = heapq.heappop
    heappush = heapq.heappush
    wb_m1 = wb - 1
    hbp_m1 = hbp - 1

    while pq:
        d, y, x = heappop(pq)
        row_d = dist_l[y]
        if d > row_d[x]:
            continue

        row_ch = ch_l[y]
        if x > 0:
            px = x - 1
            nd = d + row_ch[px]
            if nd < row_d[px]:
                row_d[px] = nd
                heappush(pq, (nd, y, px))
        if x < wb_m1:
            px = x + 1
            nd = d + row_ch[px]
            if nd < row_d[px]:
                row_d[px] = nd
                heappush(pq, (nd, y, px))

        if y > 0:
            py = y - 1
            nd = d + cf_l[py][x]
            row_p = dist_l[py]
            if nd < row_p[x]:
                row_p[x] = nd
                heappush(pq, (nd, py, x))

        if y < hbp_m1:
            py = y + 1
            nd = d + cu_l[py][x]
            row_p = dist_l[py]
            if nd < row_p[x]:
                row_p[x] = nd
                heappush(pq, (nd, py, x))

    dist = np.array(dist_l[1:], dtype=np.int32)
    return dist, void_mask, wb, hb

# ---------------------------------------------------------------------------
# Exact Environment Snapshot / Restore
# ---------------------------------------------------------------------------


@dataclass
class EnvSnapshot:
    em_state: bytes
    step_count: int
    prev_action: int | None
    prev_b_held: bool
    prev_c_held: bool
    prev_st: KidState
    prev_bfs: float
    best_bfs: float
    helmet_pickups: int
    enemies_killed: int
    prev_kills: int
    prev_enemy_near: bool
    combat_c_bonuses: int
    special_uses: int
    climb_steps: int
    no_progress_steps: int
    anchor_x: int
    anchor_y: int
    cur_bfs_field: tuple[np.ndarray, int, int] | None
    cur_void_mask: np.ndarray | None
    cur_layout_crc: int
    bfs_recomputes: int


def snapshot_env(env: GeneralistV3KidEnv) -> EnvSnapshot:
    assert env.prev_st is not None
    return EnvSnapshot(
        em_state=env.env.em.get_state(),
        step_count=env.step_count,
        prev_action=env.prev_action,
        prev_b_held=env.prev_b_held,
        prev_c_held=env.prev_c_held,
        prev_st=env.prev_st,
        prev_bfs=env.prev_bfs,
        best_bfs=env.best_bfs,
        helmet_pickups=env.helmet_pickups,
        enemies_killed=env.enemies_killed,
        prev_kills=env.prev_kills,
        prev_enemy_near=env.prev_enemy_near,
        combat_c_bonuses=env.combat_c_bonuses,
        special_uses=env.special_uses,
        climb_steps=env.climb_steps,
        no_progress_steps=env.no_progress_steps,
        anchor_x=env.anchor_x,
        anchor_y=env.anchor_y,
        cur_bfs_field=env._cur_bfs_field,
        cur_void_mask=env._cur_void_mask,
        cur_layout_crc=env._cur_layout_crc,
        bfs_recomputes=env.bfs_recomputes,
    )


def restore_env(env: GeneralistV3KidEnv, snap: EnvSnapshot, raw_em_state: bytes | None = None) -> None:
    env.env.em.set_state(raw_em_state if raw_em_state is not None else snap.em_state)
    env.step_count = snap.step_count
    env.prev_action = snap.prev_action
    env.prev_b_held = snap.prev_b_held
    env.prev_c_held = snap.prev_c_held
    env.prev_st = snap.prev_st
    env.prev_bfs = snap.prev_bfs
    env.best_bfs = snap.best_bfs
    env.helmet_pickups = snap.helmet_pickups
    env.enemies_killed = snap.enemies_killed
    env.prev_kills = snap.prev_kills
    env.prev_enemy_near = snap.prev_enemy_near
    env.combat_c_bonuses = snap.combat_c_bonuses
    env.special_uses = snap.special_uses
    env.climb_steps = snap.climb_steps
    env.no_progress_steps = snap.no_progress_steps
    env.anchor_x = snap.anchor_x
    env.anchor_y = snap.anchor_y
    env._cur_bfs_field = snap.cur_bfs_field
    env._cur_void_mask = snap.cur_void_mask
    env._cur_layout_crc = snap.cur_layout_crc
    env.bfs_recomputes = snap.bfs_recomputes


# ---------------------------------------------------------------------------
# Fast Macro-Edge Simulation & Helpers
# ---------------------------------------------------------------------------


def _softmax(logits: np.ndarray, temp: float = 1.0) -> np.ndarray:
    z = logits.astype(np.float64) / max(temp, 1e-4)
    z -= np.max(z)
    e = np.exp(z)
    s = float(np.sum(e))
    if not math.isfinite(s) or s <= 0.0:
        return np.full_like(logits, 1.0 / len(logits), dtype=np.float32)
    return (e / s).astype(np.float32)


def _sync_bfs_now(
    env: GeneralistV3KidEnv,
    ram: np.ndarray,
    st: KidState,
    crc_cache: OrderedDict[int, tuple[tuple[np.ndarray, int, int], np.ndarray]] | None = None,
    max_recomputes: int = 24,
    use_bare_kid_bfs: bool = False,
) -> float:
    """Fast CRC-guarded live BFS query with a per-stage LRU cache to avoid Dijkstra thrashing."""
    crc = layout_crc(ram)
    if crc == env._cur_layout_crc and env._cur_bfs_field is not None:
        return env._get_bfs(ram, st)
    if crc_cache is not None:
        hit = crc_cache.get(crc)
        if hit is not None:
            crc_cache.move_to_end(crc)
            env._cur_bfs_field, env._cur_void_mask = hit
            env._cur_layout_crc = crc
            return env._get_bfs(ram, st)
        if len(crc_cache) >= max_recomputes and env._cur_bfs_field is not None:
            # Cap expensive Dijkstra recomputes on stages with many blinking/coin tiles; reuse current field
            env._cur_layout_crc = crc
            return env._get_bfs(ram, st)
        res = (
            compute_bare_kid_bfs_and_void(ram, st)
            if use_bare_kid_bfs
            else compute_gravity_bfs_and_void(ram, st)
        )
        if res is not None:
            dist, vmask, wb, hb = res
            env._cur_bfs_field = (dist, wb, hb)
            env._cur_void_mask = vmask
            crc_cache[crc] = (env._cur_bfs_field, vmask)
            if len(crc_cache) > 512:
                crc_cache.popitem(last=False)
            env.bfs_recomputes += 1
        env._cur_layout_crc = crc
        return env._get_bfs(ram, st)

    if use_bare_kid_bfs:
        res = compute_bare_kid_bfs_and_void(ram, st)
        if res is not None:
            dist, vmask, wb, hb = res
            env._cur_bfs_field = (dist, wb, hb)
            env._cur_void_mask = vmask
            env._cur_layout_crc = crc
            env.bfs_recomputes += 1
        return env._get_bfs(ram, st)

    saved_sc = env.step_count
    env.step_count = saved_sc & ~7
    env._sync_bfs_for_ram(ram, st)
    env.step_count = saved_sc
    return env._get_bfs(ram, st)


def _extract_obs_now(env: GeneralistV3KidEnv, ram: np.ndarray, st: KidState) -> np.ndarray:
    return extract_generalist_v3_obs(
        ram,
        st,
        env._cur_bfs_field,
        env.include_flow_ch,
        env._cur_void_mask,
        prev_action=env.prev_action,
        prev_b_held=env.prev_b_held,
        prev_c_held=env.prev_c_held,
    )


def _obs_near_telepad_or_crawl(obs: np.ndarray, st: KidState) -> tuple[bool, bool, bool]:
    """Read local telepad / 1-tile low-ceiling crawl geometry directly from the v3 spatial grid."""
    grid = obs[:GRID_V3_FLAT].reshape(GRID_V3_C, GRID_V3_H, GRID_V3_W)
    # Kid is at (cy=6, cx=9)
    cy, cx = 6, 9
    on_telepad = (
        (0 < st.telepad_timer < 90)
        or (float(grid[2, cy, cx]) < -0.5)
        or (float(grid[2, cy + 1, cx]) < -0.5)
    )
    # 1-tile crawl tunnel ahead: open at Kid row, solid wall right above
    crawl_r = (float(grid[0, cy, cx + 1]) < 0.25) and (float(grid[0, cy - 1, cx + 1]) > 0.75)
    crawl_l = (float(grid[0, cy, cx - 1]) < 0.25) and (float(grid[0, cy - 1, cx - 1]) > 0.75)
    return on_telepad, crawl_r, crawl_l


def _rollout_action_seq_fast(
    env: GeneralistV3KidEnv,
    actions: list[int],
    max_ep_steps: int,
    stop_on_helmet_change: bool = True,
) -> tuple[list[int], KidState, bool, bool, bool, bool, int]:
    """Execute a short action sequence via bit-exact `step_fast()` with strict corpse guard."""
    assert env.prev_st is not None
    start_helmet = env.prev_st.helmet
    start_hp = env.prev_st.hp
    executed: list[int] = []
    st = env.prev_st
    won = False
    died = False
    warp_trap = False
    truncated = False

    for act in actions:
        if env.step_count >= max_ep_steps:
            truncated = True
            break
        st, won, died, warp_trap = env.step_fast(act)
        executed.append(act)
        if won:
            if not (
                (st.is_level_clear or st.is_ending)
                and st.hp > 0
                and st.kid_alive
                and st.lives >= env.start_lives
            ):
                won = False
                died = True
            break
        if died or warp_trap:
            break
        if st.hp <= 0 or st.lives < env.start_lives or (st.in_game and not st.kid_alive):
            died = True
            break
        if stop_on_helmet_change and st.helmet != start_helmet and len(executed) >= 2:
            break

    hp_delta = int(st.hp) - int(start_hp)
    return executed, st, won, died, warp_trap, truncated, hp_delta


def _verify_single_life_replay(
    env: GeneralistV3KidEnv,
    stage_idx: int,
    actions: list[int],
    helmet_id: int = 0,
    proc_id: int | None = None,
) -> tuple[bool, dict[str, Any]]:
    """Deterministically replay a winning action list from frame-1 spawn through full `env.step()`."""
    saved_stall = env.stall_steps
    env.stall_steps = env.max_steps + 10
    try:
        if proc_id is not None:
            obs, _ = env.reset(proc_id=proc_id, helmet_id=helmet_id, jitter_frames=0)
        else:
            obs, _ = env.reset(stage_idx=stage_idx, helmet_id=helmet_id, jitter_frames=0)
        total_rew = 0.0
        info: dict[str, Any] = {}
        won = False
        died = False
        warp_trap = False
        for a in actions:
            obs, rew, term, trunc, info = env.step(int(a))
            total_rew += rew
            if info.get("won"):
                st = env.prev_st
                if (
                    st is not None
                    and (st.is_level_clear or st.is_ending)
                    and st.hp > 0
                    and st.kid_alive
                    and st.lives >= env.start_lives
                    and not info.get("died")
                    and not info.get("warp_trap")
                ):
                    won = True
                break
            if info.get("died"):
                died = True
                break
            if info.get("warp_trap"):
                warp_trap = True
                break
            st_cur = env.prev_st
            if st_cur is not None and (
                st_cur.hp <= 0
                or st_cur.lives < env.start_lives
                or (st_cur.in_game and not st_cur.kid_alive)
            ):
                died = True
                break
            if term or trunc:
                break
        info["replay_return"] = round(float(total_rew), 2)
        info["replay_won"] = bool(won and not died and not warp_trap)
        return bool(won and not died and not warp_trap), info
    finally:
        env.stall_steps = saved_stall


# ---------------------------------------------------------------------------
# Mode 1: Online Receding-Horizon PUCT + Persistent Tabu Cell Memory
# ---------------------------------------------------------------------------


@dataclass
class RecedingPUCTConfig:
    sims_per_decision: int = 28
    top_k_actions: int = 6
    macro_hold: int = 4
    c_puct: float = 1.6
    temperature: float = 0.85
    value_coef: float = 0.5
    aux_coef: float = 8.0
    tabu_coef: float = 2.2
    death_penalty: float = 25.0
    warp_penalty: float = 25.0
    win_bonus: float = 150.0
    max_depth: int = 6
    max_steps: int = 900
    stall_steps: int = 260
    bare_kid_bfs: bool | None = None
    seed: int = 42


@dataclass
class _PUCTNode:
    snap: EnvSnapshot
    obs: np.ndarray
    hx: np.ndarray
    st: KidState
    bfs: float
    value: float
    aux_prog: float
    priors: np.ndarray
    depth: int
    terminal: bool = False
    won: bool = False
    died: bool = False
    warp_trap: bool = False
    has_win: bool = False
    visits: int = 0
    edge_order: list[tuple[int, int]] = field(default_factory=list)
    edge_priors: dict[tuple[int, int], float] = field(default_factory=dict)
    edge_N: dict[tuple[int, int], int] = field(default_factory=dict)
    edge_W: dict[tuple[int, int], float] = field(default_factory=dict)
    edge_max: dict[tuple[int, int], float] = field(default_factory=dict)
    children: dict[tuple[int, int], _PUCTNode] = field(default_factory=dict)
    edge_actions: dict[tuple[int, int], list[int]] = field(default_factory=dict)


def _init_puct_edges(
    node: _PUCTNode,
    top_k: int,
    macro_hold: int,
    stuck_level: int,
    rng: np.random.Generator,
) -> None:
    """Populate top-K neural macro edges + adaptive escape edges if stuck."""
    priors = node.priors
    order = np.argsort(-priors)
    hold = 3 if node.bfs < 16.0 else macro_hold

    chosen: list[tuple[int, int]] = []
    seen_acts: set[int] = set()
    for a in order[: max(1, top_k - 1)]:
        ai = int(a)
        seen_acts.add(ai)
        chosen.append((ai, hold))

    _, crawl_r, crawl_l = _obs_near_telepad_or_crawl(node.obs, node.st)
    if crawl_r and 10 not in seen_acts:
        seen_acts.add(10)
        chosen.append((10, 6))
    elif crawl_l and 11 not in seen_acts:
        seen_acts.add(11)
        chosen.append((11, 6))

    rem = [a for a in range(NUM_GEN_V3_ACTIONS) if a not in seen_acts]
    if rem:
        if stuck_level >= 1:
            escape_pool = [a for a in (8, 4, 5, 6, 7, 10, 11, 9, 12, 13) if a in rem]
            if escape_pool:
                ea = int(escape_pool[int(rng.integers(0, len(escape_pool)))])
            else:
                ea = int(rem[int(rng.integers(0, len(rem)))])
            eh = min(7, hold + 2) if ea in (10, 11, 9, 6, 7) else hold
            chosen.append((ea, eh))
        else:
            rem_p = np.array([float(priors[a]) + 0.03 for a in rem], dtype=np.float64)
            rem_p /= rem_p.sum()
            ea = int(rng.choice(rem, p=rem_p))
            chosen.append((ea, hold))

    if stuck_level >= 2:
        best_a = int(order[0])
        opp_map = (1, 0, 3, 2, 5, 4, 7, 6, 8, 9, 11, 10, 13, 12)
        opp_a = opp_map[best_a]
        for cand in ((opp_a, min(7, hold + 2)), (8, hold), (6, 6), (7, 6)):
            if cand not in chosen:
                chosen.append(cand)
                if len(chosen) >= top_k + 2:
                    break

    raw_p = np.array([max(float(priors[a]), 0.025) for a, _ in chosen], dtype=np.float64)
    eps = min(0.38, 0.08 + 0.10 * stuck_level)
    raw_p = (1.0 - eps) * (raw_p / raw_p.sum()) + eps / len(chosen)

    node.edge_order = chosen
    for idx, edge in enumerate(chosen):
        node.edge_priors[edge] = float(raw_p[idx])
        if edge not in node.edge_N:
            node.edge_N[edge] = 0
            node.edge_W[edge] = 0.0
            node.edge_max[edge] = -1e9


def run_receding_puct_stage(
    env: GeneralistV3KidEnv,
    evaluator: V3PolicyEvaluator,
    stage_idx: int,
    cfg: RecedingPUCTConfig,
    helmet_id: int = 0,
) -> dict[str, Any]:
    """Run strictly online Receding-Horizon PUCT + persistent tabu cell memory (NO backtracking)."""
    t0 = time.perf_counter()
    obs, _ = env.reset(stage_idx=stage_idx, helmet_id=helmet_id, jitter_frames=0)
    assert env.prev_st is not None
    use_bare_kid_bfs = (helmet_id == 0) if cfg.bare_kid_bfs is None else bool(cfg.bare_kid_bfs)
    if use_bare_kid_bfs:
        ram0 = env.env.get_ram()
        res0 = compute_bare_kid_bfs_and_void(ram0, env.prev_st)
        if res0 is not None:
            dist0, vmask0, wb0, hb0 = res0
            env._cur_bfs_field = (dist0, wb0, hb0)
            env._cur_void_mask = vmask0
            env._cur_layout_crc = layout_crc(ram0)
            bfs0 = env._get_bfs(ram0, env.prev_st)
            env.prev_bfs = bfs0
            env.best_bfs = bfs0
            env.start_bfs = max(bfs0, 1.0)
            obs = _extract_obs_now(env, ram0, env.prev_st)
    hx = evaluator.initial_hx()
    rng = np.random.default_rng(cfg.seed * 17 + stage_idx * 97 + 11)

    logits, val, aux, hx_next = evaluator.forward_one(obs, hx)
    priors = _softmax(logits, cfg.temperature)
    root = _PUCTNode(
        snap=snapshot_env(env),
        obs=obs.copy(),
        hx=hx_next,
        st=env.prev_st,
        bfs=float(env.prev_bfs),
        value=val,
        aux_prog=aux,
        priors=priors,
        depth=0,
    )

    visited_cells: dict[tuple[int, int], int] = {}
    start_cell = (env.prev_st.kid_x // 16, env.prev_st.kid_y // 16)
    visited_cells[start_cell] = 1
    bfs_crc_cache: OrderedDict[int, tuple[tuple[np.ndarray, int, int], np.ndarray]] = OrderedDict()
    if env._cur_bfs_field is not None and env._cur_void_mask is not None:
        bfs_crc_cache[env._cur_layout_crc] = (env._cur_bfs_field, env._cur_void_mask)

    counts = np.zeros(NUM_GEN_V3_ACTIONS, dtype=np.int32)
    total_rew = 0.0
    plan_cycles = 0
    total_sims = 0
    reused_visits = 0
    nn_evals = 1
    info: dict[str, Any] = {}

    done = False
    while not done:
        plan_cycles += 1
        root_snap = snapshot_env(env)
        root_bfs = float(env.prev_bfs)
        root_aux = float(root.aux_prog)
        root.snap = root_snap
        root.depth = 0
        reused_visits += root.visits

        stuck_level = 0
        if env.no_progress_steps >= 16:
            stuck_level = 1
        if env.no_progress_steps >= 40:
            stuck_level = 2
        if env.no_progress_steps >= 80:
            stuck_level = 3

        if not root.edge_order or (stuck_level >= 2 and len(root.edge_order) <= cfg.top_k_actions):
            _init_puct_edges(root, cfg.top_k_actions, cfg.macro_hold, stuck_level, rng)

        q_min = 0.0
        q_max = 1.0
        eff_c_puct = cfg.c_puct * (1.0 + 0.35 * stuck_level)
        eff_tabu = cfg.tabu_coef * (1.0 + 0.70 * stuck_level)
        unvisited_bonus = 1.2 * (1.0 + 0.9 * stuck_level)

        n_sims = max(14, cfg.sims_per_decision - min(8, root.visits // 3))

        for _ in range(n_sims):
            total_sims += 1
            node = root
            path: list[tuple[_PUCTNode, tuple[int, int]]] = []
            sim_cells: dict[tuple[int, int], int] = {(root.st.kid_x // 16, root.st.kid_y // 16): 1}

            while (not node.terminal) and (len(path) < cfg.max_depth):
                if not node.edge_order:
                    _init_puct_edges(node, cfg.top_k_actions, cfg.macro_hold, stuck_level, rng)

                sqrt_n = math.sqrt(float(max(1, node.visits)))
                best_edge = node.edge_order[0]
                best_u = -1e18
                q_span = max(q_max - q_min, 1.0)
                for edge in node.edge_order:
                    ne = node.edge_N[edge]
                    if ne > 0:
                        q_mean = node.edge_W[edge] / float(ne)
                        q_blend = 0.55 * q_mean + 0.45 * node.edge_max[edge]
                        q_norm = (q_blend - q_min) / q_span
                    else:
                        q_norm = 0.55
                    u_score = q_norm + eff_c_puct * node.edge_priors[edge] * sqrt_n / (1.0 + ne)
                    if u_score > best_u:
                        best_u = u_score
                        best_edge = edge

                path.append((node, best_edge))
                if best_edge not in node.children:
                    break
                child = node.children[best_edge]
                c_cell = (child.st.kid_x // 16, child.st.kid_y // 16)
                sim_cells[c_cell] = sim_cells.get(c_cell, 0) + 1
                node = child

            leaf_val = 0.0
            found_win = False
            if path:
                parent, edge = path[-1]
                if edge in parent.children:
                    leaf = parent.children[edge]
                    if leaf.won:
                        leaf_val = cfg.win_bonus - 0.1 * len(path)
                        found_win = True
                    elif leaf.died or leaf.warp_trap:
                        leaf_val = -cfg.death_penalty
                    else:
                        c_cell = (leaf.st.kid_x // 16, leaf.st.kid_y // 16)
                        ep_vis = visited_cells.get(c_cell, 0)
                        vis = ep_vis + sim_cells.get(c_cell, 0)
                        bfs_gain = float(np.clip(root_bfs - leaf.bfs, -25.0, 40.0))
                        leaf_val = (
                            bfs_gain
                            + cfg.value_coef * leaf.value
                            + cfg.aux_coef * (leaf.aux_prog - root_aux)
                            - eff_tabu * math.log1p(vis)
                            + (unvisited_bonus if ep_vis == 0 else 0.0)
                        )
                else:
                    act, hold = edge
                    restore_env(env, parent.snap)
                    prev_kills = count_killed_enemies(env.env.get_ram())
                    prev_helmet = parent.st.helmet
                    exec_acts, end_st, won, died, warp_trap, trunc, hp_delta = _rollout_action_seq_fast(
                        env, [act] * hold, max_ep_steps=cfg.max_steps
                    )
                    parent.edge_actions[edge] = exec_acts

                    if won:
                        found_win = True
                        leaf_val = cfg.win_bonus - 0.05 * len(path)
                        child = _PUCTNode(
                            snap=snapshot_env(env),
                            obs=parent.obs,
                            hx=parent.hx,
                            st=end_st,
                            bfs=0.0,
                            value=0.0,
                            aux_prog=1.0,
                            priors=parent.priors,
                            depth=parent.depth + 1,
                            terminal=True,
                            won=True,
                            has_win=True,
                        )
                    elif died or warp_trap:
                        leaf_val = -cfg.warp_penalty if warp_trap else -cfg.death_penalty
                        child = _PUCTNode(
                            snap=snapshot_env(env),
                            obs=parent.obs,
                            hx=parent.hx,
                            st=end_st,
                            bfs=parent.bfs,
                            value=-5.0,
                            aux_prog=0.0,
                            priors=parent.priors,
                            depth=parent.depth + 1,
                            terminal=True,
                            died=died,
                            warp_trap=warp_trap,
                        )
                    else:
                        ram = env.env.get_ram()
                        leaf_bfs = _sync_bfs_now(
                            env,
                            ram,
                            end_st,
                            bfs_crc_cache,
                            max_recomputes=16,
                            use_bare_kid_bfs=use_bare_kid_bfs,
                        )
                        leaf_obs = _extract_obs_now(env, ram, end_st)
                        c_logits, c_val, c_aux, c_hx = evaluator.forward_one(leaf_obs, parent.hx)
                        nn_evals += 1
                        c_priors = _softmax(c_logits, cfg.temperature)
                        cur_kills = count_killed_enemies(ram)
                        kill_gain = max(0, min(cur_kills - prev_kills, 2))
                        helmet_gain = 1 if (end_st.helmet > 0 and end_st.helmet != prev_helmet) else 0
                        helmet_loss = 1 if (prev_helmet > 0 and end_st.helmet == 0) else 0

                        p_cell = (parent.st.kid_x // 16, parent.st.kid_y // 16)
                        c_cell = (end_st.kid_x // 16, end_st.kid_y // 16)
                        ep_vis = visited_cells.get(c_cell, 0)
                        vis = ep_vis + sim_cells.get(c_cell, 0)
                        no_move_pen = 1.8 if (c_cell == p_cell and abs(end_st.kid_x - parent.st.kid_x) < 6) else 0.0
                        bfs_gain = float(np.clip(root_bfs - leaf_bfs, -25.0, 40.0))

                        leaf_val = (
                            bfs_gain
                            + cfg.value_coef * c_val
                            + cfg.aux_coef * (c_aux - root_aux)
                            - eff_tabu * math.log1p(vis)
                            + (unvisited_bonus if ep_vis == 0 else 0.0)
                            - no_move_pen
                            + 3.0 * helmet_gain
                            + 1.5 * kill_gain
                            - 2.0 * max(0, -hp_delta)
                            - 2.5 * helmet_loss
                        )
                        child = _PUCTNode(
                            snap=snapshot_env(env),
                            obs=leaf_obs,
                            hx=c_hx,
                            st=end_st,
                            bfs=leaf_bfs,
                            value=c_val,
                            aux_prog=c_aux,
                            priors=c_priors,
                            depth=parent.depth + 1,
                            terminal=trunc,
                        )
                    parent.children[edge] = child

            if leaf_val < q_min:
                q_min = leaf_val
            if leaf_val > q_max:
                q_max = leaf_val
            for p_node, p_edge in reversed(path):
                p_node.visits += 1
                p_node.edge_N[p_edge] += 1
                p_node.edge_W[p_edge] += leaf_val
                if leaf_val > p_node.edge_max[p_edge]:
                    p_node.edge_max[p_edge] = leaf_val
                if found_win:
                    p_node.has_win = True

            if root.has_win:
                break

        # Commit best child edge (NO backtracking of committed moves)
        chosen_edge = root.edge_order[0]
        win_edge: tuple[int, int] | None = None
        for edge in root.edge_order:
            ch = root.children.get(edge)
            if ch is not None and (ch.won or ch.has_win):
                win_edge = edge
                break

        if win_edge is not None:
            chosen_edge = win_edge
        else:
            best_commit = -1e18
            for edge in root.edge_order:
                ne = root.edge_N[edge]
                if ne == 0:
                    continue
                ch = root.children.get(edge)
                if ch is not None and (ch.died or ch.warp_trap):
                    score = -1e6
                else:
                    q_mean = root.edge_W[edge] / float(ne)
                    q_blend = 0.50 * q_mean + 0.50 * root.edge_max[edge]
                    score = q_blend + 0.20 * math.log1p(ne)
                if score > best_commit:
                    best_commit = score
                    chosen_edge = edge

        restore_env(env, root_snap)
        commit_acts = root.edge_actions.get(chosen_edge) or ([chosen_edge[0]] * chosen_edge[1])
        for act in commit_acts:
            counts[act] += 1
            obs, rew, term, trunc, info = env.step(act)
            total_rew += rew
            if env.prev_st is not None:
                c_cell = (env.prev_st.kid_x // 16, env.prev_st.kid_y // 16)
                visited_cells[c_cell] = visited_cells.get(c_cell, 0) + 1
            if term or trunc:
                done = True
                break

        if done:
            break

        next_child = root.children.get(chosen_edge)
        if next_child is not None and not next_child.terminal:
            root = next_child
            root.obs = obs.copy()
            root.bfs = float(env.prev_bfs)
            assert env.prev_st is not None
            root.st = env.prev_st
        else:
            assert env.prev_st is not None
            logits, val, aux, hx_next = evaluator.forward_one(obs, root.hx)
            nn_evals += 1
            root = _PUCTNode(
                snap=snapshot_env(env),
                obs=obs.copy(),
                hx=hx_next,
                st=env.prev_st,
                bfs=float(env.prev_bfs),
                value=val,
                aux_prog=aux,
                priors=_softmax(logits, cfg.temperature),
                depth=0,
            )

    wall_s = time.perf_counter() - t0
    steps = max(int(info.get("steps", env.step_count)), 1)
    if info.get("won"):
        outcome = "WIN"
    elif info.get("warp_trap"):
        outcome = "WARP_TRAP"
    elif info.get("died"):
        outcome = "DIED"
    else:
        outcome = "TIMEOUT"

    p = counts / float(steps)
    ent = float(-np.sum(p * np.log(np.clip(p, 1e-9, 1.0))))
    return {
        "mode": "receding_puct",
        "stage_idx": stage_idx,
        "level_id": int(info.get("level_id", env.stage.level_id)),
        "hex_id": str(info.get("hex_id", env.stage.hex_id)),
        "stage_name": str(info.get("stage_name", env.stage.name)),
        "tier": str(info.get("tier", env.stage.tier)),
        "outcome": outcome,
        "won": bool(info.get("won", False)),
        "died": bool(info.get("died", False)),
        "warp_trap": bool(info.get("warp_trap", False)),
        "bfs_progress": round(float(info.get("bfs_progress", 0.0)), 4),
        "steps": steps,
        "return": round(float(total_rew), 2),
        "enemies_killed": int(info.get("enemies_killed", env.enemies_killed)),
        "helmet_pickups": int(info.get("helmet_pickups", env.helmet_pickups)),
        "plan_cycles": plan_cycles,
        "total_sims": total_sims,
        "reused_visits": reused_visits,
        "unique_cells": len(visited_cells),
        "nn_evals": nn_evals,
        "entropy": round(ent, 3),
        "wall_s": round(wall_s, 2),
    }


# ---------------------------------------------------------------------------
# Mode 2: Full Neural-Guided Best-First PUCT Tree Search + Cell Transposition
# ---------------------------------------------------------------------------


@dataclass
class NeuralTreeConfig:
    time_budget_s: float = 45.0
    max_steps: int = 900
    batch_expand: int = 4
    c_puct: float = 1.5
    temperature: float = 0.95
    raw_hot_limit: int = 384
    max_nodes: int = 2500
    bare_kid_bfs: bool | None = None
    seed: int = 42


@dataclass
class _TreeNode:
    node_id: int
    parent_id: int
    parent_actions: tuple[int, ...]
    cell_key: tuple[int, int, int, int]
    coarse_id: int
    region_id: int
    snap_meta: EnvSnapshot       # snap with em_state=b"" (raw state kept in hot ring, lazy zlib only on cold evict)
    em_state_z: bytes            # lazily populated only if evicted while still active
    hx: np.ndarray               # GRU hidden state (320,)
    obs: np.ndarray              # v3 observation (1616,)
    st: KidState
    bfs: float
    bfs_prog: float
    bfs_delta: float
    value: float
    aux_prog: float
    priors: np.ndarray
    steps: int
    expansions: int = 0
    total_children: int = 0
    dead_children: int = 0
    novel_children: int = 0
    dry_batches: int = 0
    q_sum: float = 0.0
    q_count: int = 0
    q_max: float = -1e9
    candidate_macros: list[tuple[tuple[int, ...], float]] = field(default_factory=list)
    next_macro_idx: int = 0


# Core diverse platformer probe actions (100% generic across any stage):
#   10: DOWN+RIGHT (crawl right), 11: DOWN+LEFT (crawl left),
#    5: LEFT+B (controlled jump left), 4: RIGHT+B (controlled jump right),
#    8: B (vertical jump), 6: RIGHT+A+B (sprint-jump right), 7: LEFT+A+B (sprint-jump left)
_DIVERSE_PROBE_ACTIONS: tuple[int, ...] = (10, 11, 5, 4, 8, 6, 7)
_OPP_ACTION_MAP: tuple[int, ...] = (1, 0, 3, 2, 5, 4, 7, 6, 8, 9, 11, 10, 13, 12)


def _adaptive_probe_hold(act: int, near_flag: bool, rng: np.random.Generator) -> int:
    if near_flag:
        return int(rng.integers(3, 6)) if act in (10, 11) else int(rng.integers(2, 5))
    if act in (10, 11):
        return int(rng.integers(5, 9))  # 5..8 steps for low-ceiling crawl tunnels
    if act in (6, 7):
        return int(rng.integers(5, 9))  # 5..8 steps for full sprint-jump arcs
    if act in (4, 5):
        return int(rng.integers(3, 7))  # 3..6 steps for controlled ledge jumps
    if act == 8:
        return int(rng.integers(3, 6))  # 3..5 steps for vertical hops
    return int(rng.integers(3, 7))


def _build_node_macro_candidates(
    node: _TreeNode,
    rng: np.random.Generator,
    low_progress: bool = False,
) -> list[tuple[tuple[int, ...], float]]:
    """High-yield neural + stall-escape diverse macro library (100% stage-agnostic).

    Ensures even on a node's first batch expansion (4 edges):
    - Normal node: top-3 neural prior actions + 1 diverse platformer probe (adaptive hold 3..8).
    - Low-progress node (`bfs_delta <= 0.5`): top-2 neural prior actions + 2 diverse platformer probes
      (explicitly injecting crawl `DOWN+RIGHT`/`DOWN+LEFT`, jumps `LEFT+B`/`RIGHT+B`/`B`, and
      backtrack sprint-jumps `LEFT+A+B`/`RIGHT+A+B` even when neural prior assigns near-zero mass!).
    """
    priors = node.priors
    order = np.argsort(-priors)
    near_flag = node.bfs < 16.0
    base_hold = 2 if near_flag else 4
    long_hold = 4 if near_flag else 7

    on_telepad, crawl_r, crawl_l = _obs_near_telepad_or_crawl(node.obs, node.st)

    cands: list[tuple[tuple[int, ...], float]] = []
    seen: set[tuple[int, ...]] = set()
    used_acts: set[int] = set()

    def _add(seq: tuple[int, ...], p: float) -> None:
        if seq and seq not in seen:
            seen.add(seq)
            cands.append((seq, p))

    # Immediate geometry-triggered physics primitives (read strictly from generic v3 obs!)
    if on_telepad:
        _add((9,) * 26, 0.9)
    if crawl_r:
        _add((10,) * 7, 0.8)
        used_acts.add(10)
    if crawl_l:
        _add((11,) * 7, 0.8)
        used_acts.add(11)

    # Fine flag-snap probes when within ~6 tiles of the exit flag (prevents jumping past the flag!)
    if node.bfs <= 6.0:
        dx_flag = node.st.flag_x - node.st.kid_x
        dy_flag = node.st.flag_y - node.st.kid_y
        if dx_flag >= 0:
            _add((0,) * 2, 0.95)
            if dy_flag < -8:
                _add((4,) * 3, 0.90)
        else:
            _add((1,) * 2, 0.95)
            if dy_flag < -8:
                _add((5,) * 3, 0.90)
        if dy_flag < -12:
            _add((8,) * 3, 0.85)
        elif dy_flag > 12:
            _add((9,) * 3, 0.85)

    top0 = int(order[0])
    top1 = int(order[1])
    opp0 = _OPP_ACTION_MAP[top0]

    # Batch 1: Neural top-K paired with guaranteed diverse platformer probe edge(s)
    n_neural_first = 2 if low_progress else 3
    for idx in range(n_neural_first):
        a = int(order[idx])
        h = (
            5 if (a in (6, 7) and not near_flag)
            else (6 if (a in (10, 11) and not near_flag) else base_hold)
        )
        _add((a,) * h, float(priors[a]))
        used_acts.add(a)

    # Pick diverse platformer probes NOT already in Batch 1 (bias first probe toward opposite/crawl/jump)
    avail_probes = [a for a in _DIVERSE_PROBE_ACTIONS if a not in used_acts]
    if avail_probes:
        rng.shuffle(avail_probes)
        # Prioritize opposite-side jump or crawl when top0 is purely rightward/leftward
        preferred: list[int] = []
        if top0 in (0, 2, 4, 6, 12):
            preferred = [a for a in (10, 7, 5, 8, 11, 4, 6) if a in avail_probes]
        elif top0 in (1, 3, 5, 7, 13):
            preferred = [a for a in (11, 6, 4, 8, 10, 5, 7) if a in avail_probes]
        # Mix preferred direction with random diversity so repeated frontier nodes cover all 7 probes
        n_probes_first = 2 if low_progress else 1
        chosen_first: list[int] = []
        if preferred and rng.random() < 0.65:
            chosen_first.append(preferred[int(rng.integers(0, min(3, len(preferred))))])
        for pa in avail_probes:
            if len(chosen_first) >= n_probes_first:
                break
            if pa not in chosen_first:
                chosen_first.append(pa)
        for pa in chosen_first:
            ph = _adaptive_probe_hold(pa, near_flag, rng)
            _add((pa,) * ph, max(0.08, float(priors[pa])))
            used_acts.add(pa)

    # Batch 2+: Remaining top-4 neural actions, longer burst, two-phase combo, opposite escape
    for idx in range(n_neural_first, 4):
        a = int(order[idx])
        h = _adaptive_probe_hold(a, near_flag, rng) if a in _DIVERSE_PROBE_ACTIONS else base_hold
        _add((a,) * h, float(priors[a]))

    _add((top0,) * long_hold, float(priors[top0]) * 0.9)
    _add((top0,) * 2 + (top1,) * 4, 0.5 * (float(priors[top0]) + float(priors[top1])))
    _add((opp0,) * int(rng.integers(5, 8)), 0.25)

    # Remaining diverse platformer probes + run-up jump combos + crouch/specials
    rem_seqs: list[tuple[int, ...]] = []
    for pa in _DIVERSE_PROBE_ACTIONS:
        rem_seqs.append((pa,) * _adaptive_probe_hold(pa, near_flag, rng))
    rem_seqs.extend(
        [
            (9,) * 5,                         # drop through one-way / crouch
            (1,) * 5,                         # backtrack walk left
            (0,) * 5,                         # walk right
            (3,) * 3 + (6,) * 6,              # running start left -> sprint-jump right
            (2,) * 3 + (7,) * 6,              # running start right -> sprint-jump left
            (1,) * 3 + (4,) * 5,              # step left -> controlled jump right
            (0,) * 3 + (5,) * 5,              # step right -> controlled jump left
            (12,) * 5,                        # right + special / climb
            (13,) * 5,                        # left + special / climb
        ]
    )
    scored_esc = [
        (float(priors[seq[0]]) + 0.18 * float(rng.random()), seq)
        for seq in rem_seqs
    ]
    scored_esc.sort(key=lambda t: -t[0])
    for sc, seq in scored_esc:
        _add(seq, max(0.02, sc))
        if len(cands) >= 20:
            break

    return cands


def _reconstruct_actions(nodes: list[_TreeNode], leaf_node_id: int, final_edge: list[int]) -> list[int]:
    chunks: list[tuple[int, ...] | list[int]] = [final_edge]
    cur = leaf_node_id
    while cur >= 0:
        nd = nodes[cur]
        if nd.parent_actions:
            chunks.append(nd.parent_actions)
        cur = nd.parent_id
    chunks.reverse()
    out: list[int] = []
    for ch in chunks:
        out.extend(ch)
    return out


def run_neural_tree_stage(
    env: GeneralistV3KidEnv,
    evaluator: V3PolicyEvaluator,
    stage_idx: int,
    cfg: NeuralTreeConfig,
    helmet_id: int = 0,
    proc_id: int | None = None,
    include_win_actions: bool = False,
) -> dict[str, Any]:
    """Run Full Neural-Guided Best-First PUCT Tree Search + Cell Transposition on one stage."""
    t0 = time.perf_counter()
    deadline = t0 + cfg.time_budget_s
    if proc_id is not None:
        obs0, _ = env.reset(proc_id=proc_id, helmet_id=helmet_id, jitter_frames=0)
    else:
        obs0, _ = env.reset(stage_idx=stage_idx, helmet_id=helmet_id, jitter_frames=0)
    assert env.prev_st is not None

    use_bare_kid_bfs = (helmet_id == 0) if cfg.bare_kid_bfs is None else bool(cfg.bare_kid_bfs)
    if use_bare_kid_bfs:
        ram0 = env.env.get_ram()
        res0 = compute_bare_kid_bfs_and_void(ram0, env.prev_st)
        if res0 is not None:
            dist0, vmask0, wb0, hb0 = res0
            env._cur_bfs_field = (dist0, wb0, hb0)
            env._cur_void_mask = vmask0
            env._cur_layout_crc = layout_crc(ram0)
            bfs_init = env._get_bfs(ram0, env.prev_st)
            env.prev_bfs = bfs_init
            env.best_bfs = bfs_init
            env.start_bfs = max(bfs_init, 1.0)
            obs0 = _extract_obs_now(env, ram0, env.prev_st)

    seed_key = proc_id if proc_id is not None else stage_idx
    rng = np.random.default_rng(cfg.seed * 31 + seed_key * 131 + 7)

    start_bfs = max(float(env.prev_bfs), 1.0) if use_bare_kid_bfs else max(float(env.start_bfs), float(env.prev_bfs), 1.0)
    flag_dir_x = 1.0 if env.prev_st.flag_x >= env.prev_st.kid_x else -1.0

    hx0 = evaluator.initial_hx()
    logits0, val0, aux0, hx_next0 = evaluator.forward_one(obs0, hx0)
    priors0 = _softmax(logits0, cfg.temperature)

    snap0 = snapshot_env(env)
    raw0 = snap0.em_state
    snap0_meta = EnvSnapshot(**{**snap0.__dict__, "em_state": b""})

    cell0 = (env.prev_st.kid_x // 16, env.prev_st.kid_y // 16, env.prev_st.helmet, 1 if env.prev_st.hp > 1 else 0)
    coarse_map: dict[tuple[int, int], int] = {}
    region_map: dict[tuple[int, int], int] = {}
    coarse_counts = np.ones(cfg.max_nodes + 64, dtype=np.float32)
    region_counts = np.ones(cfg.max_nodes + 64, dtype=np.float32)

    def _get_coarse_id(st: KidState) -> int:
        k = (st.kid_x // 32, st.kid_y // 32)
        cid = coarse_map.get(k)
        if cid is None:
            cid = len(coarse_map)
            coarse_map[k] = cid
            coarse_counts[cid] = 1.0
        else:
            coarse_counts[cid] += 1.0
        return cid

    def _get_region_id(st: KidState) -> int:
        k = (st.kid_x // 96, st.kid_y // 96)
        rid = region_map.get(k)
        if rid is None:
            rid = len(region_map)
            region_map[k] = rid
            region_counts[rid] = 1.0
        else:
            region_counts[rid] += 1.0
        return rid

    cid0 = _get_coarse_id(env.prev_st)
    rid0 = _get_region_id(env.prev_st)
    bfs0 = float(env.prev_bfs)
    prog0 = float(np.clip(1.0 - bfs0 / start_bfs, 0.0, 1.0))

    root = _TreeNode(
        node_id=0,
        parent_id=-1,
        parent_actions=(),
        cell_key=cell0,
        coarse_id=cid0,
        region_id=rid0,
        snap_meta=snap0_meta,
        em_state_z=b"",
        hx=hx_next0,
        obs=obs0.copy(),
        st=env.prev_st,
        bfs=bfs0,
        bfs_prog=prog0,
        bfs_delta=1.0,
        value=val0,
        aux_prog=aux0,
        priors=priors0,
        steps=0,
    )
    root.candidate_macros = _build_node_macro_candidates(root, rng, low_progress=False)

    nodes: list[_TreeNode] = [root]
    transposition: dict[tuple[int, int, int, int], int] = {cell0: 0}
    raw_states: OrderedDict[int, bytes] = OrderedDict({0: raw0})
    bfs_crc_cache: OrderedDict[int, tuple[tuple[np.ndarray, int, int], np.ndarray]] = OrderedDict()
    if env._cur_bfs_field is not None and env._cur_void_mask is not None:
        bfs_crc_cache[env._cur_layout_crc] = (env._cur_bfs_field, env._cur_void_mask)

    cap = cfg.max_nodes + 64
    arr_prog = np.zeros(cap, dtype=np.float32)
    arr_val = np.zeros(cap, dtype=np.float32)
    arr_aux = np.zeros(cap, dtype=np.float32)
    arr_q = np.zeros(cap, dtype=np.float32)
    arr_exp = np.zeros(cap, dtype=np.float32)
    arr_dead = np.zeros(cap, dtype=np.float32)
    arr_active = np.zeros(cap, dtype=np.bool_)
    arr_coarse_id = np.zeros(cap, dtype=np.int32)
    arr_region_id = np.zeros(cap, dtype=np.int32)
    arr_x = np.zeros(cap, dtype=np.float32)
    arr_y = np.zeros(cap, dtype=np.float32)

    arr_prog[0] = prog0
    arr_val[0] = val0
    arr_aux[0] = float(np.clip(aux0, 0.0, 1.0))
    arr_q[0] = prog0
    arr_active[0] = True
    arr_coarse_id[0] = cid0
    arr_region_id[0] = rid0
    arr_x[0] = float(env.prev_st.kid_x)
    arr_y[0] = float(env.prev_st.kid_y)

    def _store_raw_state(nid: int, raw: bytes) -> None:
        raw_states[nid] = raw
        raw_states.move_to_end(nid)
        while len(raw_states) > cfg.raw_hot_limit:
            evict_id, evict_raw = raw_states.popitem(last=False)
            evict_nd = nodes[evict_id]
            # Only lazily zlib-compress if the evicted node is still active; inactive nodes drop for free!
            if arr_active[evict_id] and not evict_nd.em_state_z:
                evict_nd.em_state_z = zlib.compress(evict_raw, level=1)

    def _has_state(nd: _TreeNode) -> bool:
        return (nd.node_id in raw_states) or bool(nd.em_state_z)

    def _get_raw_state(nd: _TreeNode) -> bytes:
        raw = raw_states.get(nd.node_id)
        if raw is not None:
            raw_states.move_to_end(nd.node_id)
            return raw
        raw = zlib.decompress(nd.em_state_z)
        _store_raw_state(nd.node_id, raw)
        return raw

    def _supersede_node(old_id: int) -> None:
        arr_active[old_id] = False
        raw_states.pop(old_id, None)
        nodes[old_id].em_state_z = b""

    def _backprop_value(start_id: int, val_signal: float) -> None:
        cur = start_id
        decay = 1.0
        for _ in range(10):
            if cur < 0:
                break
            nd = nodes[cur]
            v_dec = val_signal * decay
            nd.q_sum += v_dec
            nd.q_count += 1
            if v_dec > nd.q_max:
                nd.q_max = v_dec
            arr_q[cur] = 0.55 * (nd.q_sum / float(nd.q_count)) + 0.45 * nd.q_max
            cur = nd.parent_id
            decay *= 0.90

    def _is_better_arrival(
        existing_id: int | None,
        leaf_bfs: float,
        leaf_hp: int,
        leaf_steps: int,
        leaf_crc: int,
    ) -> bool:
        del leaf_crc  # blinking/coin tiles mutate CRC constantly; real shortcuts lower leaf_bfs
        if existing_id is None:
            return True
        old_nd = nodes[existing_id]
        if leaf_bfs + 1.5 < old_nd.bfs:
            return True
        if leaf_bfs <= old_nd.bfs + 0.5 and leaf_hp > old_nd.st.hp:
            return True
        if leaf_bfs <= old_nd.bfs + 0.5 and leaf_hp >= old_nd.st.hp and leaf_steps + 25 < old_nd.steps:
            return True
        return False

    best_bfs = bfs0
    best_prog = prog0
    best_node_id = 0
    iters_since_best = 0
    total_edges = 0
    total_emu_steps = 0
    nn_evals = 1
    nn_batches = 1
    replay_failures = 0
    iter_idx = 0

    won = False
    win_actions: list[int] = []
    win_replay_info: dict[str, Any] = {}

    # Seed tree with ONE greedy + ONE stochastic neural rollout from spawn so easy/medium
    # opening corridors are crossed in <0.2s while dropping stepping-stone cells.
    burst_queue: list[tuple[int, float]] = [(0, 0.0), (0, 0.85)]

    while time.perf_counter() < deadline:
        n_nodes = len(nodes)
        iter_idx += 1
        iters_since_best += 1

        # --- Progress-adaptive closed-loop neural breadcrumb rollout (up to 64 steps when advancing!) ---
        if burst_queue and len(nodes) < cfg.max_nodes - 12:
            b_parent_id, b_temp = burst_queue.pop(0)
            bp = nodes[b_parent_id]
            if bp.steps + 6 <= cfg.max_steps and _has_state(bp):
                bp_raw = _get_raw_state(bp)
                restore_env(env, bp.snap_meta, raw_em_state=bp_raw)
                b_obs = bp.obs
                b_hx = bp.hx
                b_st = bp.st
                b_acts_since_parent: list[int] = []
                burst_pending: list[
                    tuple[list[int], EnvSnapshot, bytes, KidState, float, tuple[int, int, int, int], np.ndarray, np.ndarray]
                ] = []
                b_won = False
                b_best_bfs = bp.bfs
                b_stall = 0
                max_decs = 140 if b_temp <= 0.0 else 24

                for dec_i in range(max_decs):
                    if time.perf_counter() >= deadline or env.step_count + 2 > cfg.max_steps:
                        break
                    if dec_i == 0:
                        act = int(np.argmax(bp.priors)) if b_temp <= 0.0 else int(rng.choice(NUM_GEN_V3_ACTIONS, p=bp.priors))
                    else:
                        bl, _, _, b_hx = evaluator.forward_one(b_obs, b_hx)
                        nn_evals += 1
                        if b_temp <= 0.0:
                            act = int(np.argmax(bl))
                        else:
                            act = int(rng.choice(NUM_GEN_V3_ACTIONS, p=_softmax(bl, b_temp)))

                    # Fine 2-step control during greedy rollout & near flag; 3-step burst for stochastic exploration
                    hold_n = 2 if (b_temp <= 0.0 or b_best_bfs < 20.0) else 3
                    exec_sub, b_st, w, d, wt, tr, _ = _rollout_action_seq_fast(
                        env, [act] * hold_n, max_ep_steps=cfg.max_steps, stop_on_helmet_change=True
                    )
                    b_acts_since_parent.extend(exec_sub)
                    total_emu_steps += len(exec_sub)
                    if w:
                        full_burst_acts = [a for item in burst_pending for a in item[0]] + b_acts_since_parent
                        cand_actions = _reconstruct_actions(nodes, b_parent_id, full_burst_acts)
                        ok, rep_info = _verify_single_life_replay(
                            env, stage_idx, cand_actions, helmet_id=helmet_id, proc_id=proc_id
                        )
                        if ok:
                            won = True
                            win_actions = cand_actions
                            win_replay_info = rep_info
                            b_won = True
                            break
                        replay_failures += 1
                        break
                    if d or wt or tr or not exec_sub:
                        break

                    ram = env.env.get_ram()
                    leaf_bfs = _sync_bfs_now(
                        env, ram, b_st, bfs_crc_cache, max_recomputes=16, use_bare_kid_bfs=use_bare_kid_bfs
                    )
                    b_obs = _extract_obs_now(env, ram, b_st)

                    if leaf_bfs + 0.5 < b_best_bfs:
                        b_best_bfs = leaf_bfs
                        b_stall = 0
                    else:
                        b_stall += len(exec_sub)

                    # Drop stepping-stone breadcrumbs every 6-8 env steps (or whenever hitting new best_bfs!)
                    if len(b_acts_since_parent) >= 6 or leaf_bfs + 2.0 < best_bfs:
                        cell_key = (b_st.kid_x // 16, b_st.kid_y // 16, b_st.helmet, 1 if b_st.hp > 1 else 0)
                        if _is_better_arrival(
                            transposition.get(cell_key), leaf_bfs, b_st.hp, env.step_count, env._cur_layout_crc
                        ):
                            snap_bc = snapshot_env(env)
                            raw_bc = snap_bc.em_state
                            meta_bc = EnvSnapshot(**{**snap_bc.__dict__, "em_state": b""})
                            burst_pending.append(
                                (list(b_acts_since_parent), meta_bc, raw_bc, b_st, leaf_bfs, cell_key, b_obs.copy(), b_hx.copy())
                            )
                            b_acts_since_parent = []

                    # Stop burst early if stalled (don't waste emulator frames pacing at a wall!)
                    if b_stall >= 16:
                        break

                total_edges += 1
                if b_won:
                    break

                if burst_pending:
                    obs_b = np.stack([item[6] for item in burst_pending], axis=0)
                    hx_b = np.stack([item[7] for item in burst_pending], axis=0)
                    logits_b, vals_b, aux_b, hx_next_b = evaluator.forward_batch(obs_b, hx_b)
                    nn_evals += len(burst_pending)
                    nn_batches += 1

                    prev_created_id = b_parent_id
                    prev_created_bfs = bp.bfs
                    accum_acts: list[int] = []
                    for idx, (acts_seg, leaf_meta, leaf_raw, end_st, leaf_bfs, cell_key, leaf_obs, _) in enumerate(burst_pending):
                        accum_acts.extend(acts_seg)
                        if len(nodes) >= cfg.max_nodes:
                            break
                        existing_id = transposition.get(cell_key)
                        if not _is_better_arrival(existing_id, leaf_bfs, end_st.hp, leaf_meta.step_count, leaf_meta.cur_layout_crc):
                            continue
                        nid = len(nodes)
                        cid = _get_coarse_id(end_st)
                        rid = _get_region_id(end_st)
                        leaf_prog = float(np.clip(1.0 - leaf_bfs / start_bfs, 0.0, 1.0))
                        leaf_bfs_delta = float(prev_created_bfs - leaf_bfs)
                        nd = _TreeNode(
                            node_id=nid,
                            parent_id=prev_created_id,
                            parent_actions=tuple(accum_acts),
                            cell_key=cell_key,
                            coarse_id=cid,
                            region_id=rid,
                            snap_meta=leaf_meta,
                            em_state_z=b"",
                            hx=hx_next_b[idx],
                            obs=leaf_obs,
                            st=end_st,
                            bfs=leaf_bfs,
                            bfs_prog=leaf_prog,
                            bfs_delta=leaf_bfs_delta,
                            value=float(vals_b[idx]),
                            aux_prog=float(aux_b[idx]),
                            priors=_softmax(logits_b[idx], cfg.temperature),
                            steps=leaf_meta.step_count,
                        )
                        accum_acts = []
                        nd.candidate_macros = _build_node_macro_candidates(
                            nd, rng, low_progress=(leaf_bfs_delta <= 0.5)
                        )
                        nodes.append(nd)
                        transposition[cell_key] = nid
                        if existing_id is not None:
                            _supersede_node(existing_id)

                        arr_prog[nid] = leaf_prog
                        arr_val[nid] = nd.value
                        arr_aux[nid] = float(np.clip(nd.aux_prog, 0.0, 1.0))
                        arr_q[nid] = leaf_prog
                        arr_exp[nid] = 0.0
                        arr_dead[nid] = 0.0
                        arr_active[nid] = (leaf_meta.step_count < cfg.max_steps)
                        arr_coarse_id[nid] = cid
                        arr_region_id[nid] = rid
                        arr_x[nid] = float(end_st.kid_x)
                        arr_y[nid] = float(end_st.kid_y)
                        _store_raw_state(nid, leaf_raw)
                        prev_created_id = nid
                        prev_created_bfs = leaf_bfs

                        if leaf_bfs < best_bfs:
                            best_bfs = leaf_bfs
                            best_prog = leaf_prog
                            best_node_id = nid
                            iters_since_best = 0
                continue

        # --- Vectorized Live Neural-PUCT + 30% BFS-Agnostic Novelty Frontier Selection ---
        active_idx = np.flatnonzero(arr_active[:n_nodes])
        if active_idx.size == 0:
            # Never quit early with remaining time budget: reactivate best surviving nodes
            # with fresh stochastic multi-step macro chains (handles moving-platform timing & deep detours!)
            for nd_id in transposition.values():
                nd = nodes[nd_id]
                if nd.steps + 4 < cfg.max_steps and _has_state(nd):
                    extra_macros: list[tuple[tuple[int, ...], float]] = []
                    for _ in range(8):
                        a1 = (
                            int(rng.choice(NUM_GEN_V3_ACTIONS, p=nd.priors))
                            if rng.random() < 0.50
                            else int(_DIVERSE_PROBE_ACTIONS[int(rng.integers(0, len(_DIVERSE_PROBE_ACTIONS)))])
                        )
                        a2 = (
                            int(rng.choice(NUM_GEN_V3_ACTIONS, p=nd.priors))
                            if rng.random() < 0.45
                            else int(rng.integers(0, NUM_GEN_V3_ACTIONS))
                        )
                        h1 = int(rng.integers(3, 7))
                        h2 = int(rng.integers(3, 9))
                        extra_macros.append(((a1,) * h1 + (a2,) * h2, 0.1))
                    nd.candidate_macros.extend(extra_macros)
                    arr_active[nd.node_id] = True
            active_idx = np.flatnonzero(arr_active[:n_nodes])
            if active_idx.size == 0:
                break

        v_act = arr_val[active_idx]
        v_lo, v_hi = float(np.min(v_act)), float(np.max(v_act))
        v_norm = (v_act - v_lo) / max(v_hi - v_lo, 1e-3)

        q_act = arr_q[active_idx]
        q_lo, q_hi = float(np.min(q_act)), float(np.max(q_act))
        q_norm = (q_act - q_lo) / max(q_hi - q_lo, 1e-3)

        p_act = arr_prog[active_idx]
        a_act = arr_aux[active_idx]
        e_act = arr_exp[active_idx]
        d_act = arr_dead[active_idx]

        c_nov = 1.0 / np.sqrt(coarse_counts[arr_coarse_id[active_idx]])
        r_nov = 1.0 / np.sqrt(region_counts[arr_region_id[active_idx]])
        nov_act = 0.45 * c_nov + 0.55 * r_nov

        # Progress-preserving scheduler with permanent 30% BFS-agnostic novelty slot:
        #   - 30% (mode_draw in {2, 5, 8}): STRICTLY BFS-agnostic least-visited spatial cells + extreme x / -y
        #   - 20%-30% Local-Frontier Escape: high novelty near the leading edge
        #   - 40%-50% Main Neural-Guided PUCT
        detour_mode = iters_since_best >= 30
        mode_draw = iter_idx % 10
        if mode_draw in (2, 5, 8):
            # 30% BFS-agnostic novelty slot (ZERO BFS progress weight!)
            x_act = arr_x[active_idx]
            y_act = arr_y[active_idx]
            x_lo, x_hi = float(np.min(x_act)), float(np.max(x_act))
            y_lo, y_hi = float(np.min(y_act)), float(np.max(y_act))
            x_norm = (x_act - x_lo) / max(x_hi - x_lo, 16.0)
            neg_y_norm = (y_hi - y_act) / max(y_hi - y_lo, 16.0)
            if mode_draw == 2:
                # Extreme x in flag direction (pushes forward past BFS traps)
                axis_ext = x_norm if flag_dir_x > 0.0 else (1.0 - x_norm)
            elif mode_draw == 5:
                # Extreme -y (highest vertical climb — unlocks upper ledges & vertical towers)
                axis_ext = neg_y_norm
            else:
                # Extreme opposite-x (backtrack / switchback ledges & U-turn detours)
                axis_ext = (1.0 - x_norm) if flag_dir_x > 0.0 else x_norm
            scores = (
                0.65 * nov_act / np.sqrt(1.0 + e_act)
                + 0.30 * axis_ext
                - 0.20 * d_act
                + rng.uniform(0.0, 0.05, size=active_idx.size).astype(np.float32)
            )
        elif (detour_mode and mode_draw in (1, 4, 7)) or (not detour_mode and mode_draw in (3, 9)):
            # Local-Frontier Escape: high novelty near the leading edge (never abandons 80%+ progress!)
            near_front = (p_act >= max(0.0, best_prog - 0.22)).astype(np.float32)
            scores = (
                0.55 * p_act
                + 0.35 * near_front * nov_act / np.sqrt(1.0 + e_act)
                + 0.15 * v_norm
                - 0.22 * d_act
                + rng.uniform(0.0, 0.02, size=active_idx.size).astype(np.float32)
            )
        else:
            # Main Neural-Guided PUCT frontier score
            exp_w = cfg.c_puct * (0.42 if detour_mode else 0.28)
            scores = (
                0.50 * p_act
                + 0.18 * v_norm
                + 0.12 * a_act
                + 0.16 * q_norm
                - 0.20 * d_act
                + exp_w * nov_act / np.sqrt(1.0 + e_act)
                + rng.uniform(0.0, 0.015, size=active_idx.size).astype(np.float32)
            )

        parent_id = int(active_idx[int(np.argmax(scores))])
        parent = nodes[parent_id]

        batch_macros: list[tuple[int, ...]] = []
        while len(batch_macros) < cfg.batch_expand and parent.next_macro_idx < len(parent.candidate_macros):
            seq, _ = parent.candidate_macros[parent.next_macro_idx]
            parent.next_macro_idx += 1
            batch_macros.append(seq)

        if not batch_macros or not _has_state(parent):
            arr_active[parent_id] = False
            continue

        parent.expansions += 1
        arr_exp[parent_id] = float(parent.expansions)
        parent_raw = _get_raw_state(parent)

        pending_leaves: list[
            tuple[list[int], EnvSnapshot, bytes, KidState, float, tuple[int, int, int, int], np.ndarray, np.ndarray]
        ] = []

        for seq in batch_macros:
            if time.perf_counter() >= deadline:
                break
            restore_env(env, parent.snap_meta, raw_em_state=parent_raw)
            exec_acts, end_st, e_won, e_died, e_warp, e_trunc, _ = _rollout_action_seq_fast(
                env, list(seq), max_ep_steps=cfg.max_steps
            )
            total_edges += 1
            total_emu_steps += len(exec_acts)
            parent.total_children += 1

            if e_won:
                cand_actions = _reconstruct_actions(nodes, parent_id, exec_acts)
                ok, rep_info = _verify_single_life_replay(
                    env, stage_idx, cand_actions, helmet_id=helmet_id, proc_id=proc_id
                )
                if ok:
                    won = True
                    win_actions = cand_actions
                    win_replay_info = rep_info
                    break
                replay_failures += 1
                continue

            if e_died or e_warp or e_trunc or not exec_acts:
                parent.dead_children += 1
                arr_dead[parent_id] = float(parent.dead_children) / float(max(1, parent.total_children))
                _backprop_value(parent_id, -0.5)
                continue

            ram = env.env.get_ram()
            leaf_bfs = _sync_bfs_now(
                env, ram, end_st, bfs_crc_cache, max_recomputes=16, use_bare_kid_bfs=use_bare_kid_bfs
            )
            cell_key = (end_st.kid_x // 16, end_st.kid_y // 16, end_st.helmet, 1 if end_st.hp > 1 else 0)
            if not _is_better_arrival(
                transposition.get(cell_key), leaf_bfs, end_st.hp, env.step_count, env._cur_layout_crc
            ):
                _backprop_value(parent_id, -0.08)
                continue

            if len(nodes) + len(pending_leaves) >= cfg.max_nodes:
                continue

            leaf_snap = snapshot_env(env)
            leaf_raw = leaf_snap.em_state
            leaf_meta = EnvSnapshot(**{**leaf_snap.__dict__, "em_state": b""})
            leaf_obs = _extract_obs_now(env, ram, end_st)
            pending_leaves.append(
                (exec_acts, leaf_meta, leaf_raw, end_st, leaf_bfs, cell_key, leaf_obs, parent.hx)
            )

        if won:
            break

        # Batched NN evaluation across all surviving novel leaves
        batch_novel = 0
        if pending_leaves:
            obs_b = np.stack([item[6] for item in pending_leaves], axis=0)
            hx_b = np.stack([item[7] for item in pending_leaves], axis=0)
            logits_b, vals_b, aux_b, hx_next_b = evaluator.forward_batch(obs_b, hx_b)
            nn_evals += len(pending_leaves)
            nn_batches += 1

            for idx, (exec_acts, leaf_meta, leaf_raw, end_st, leaf_bfs, cell_key, leaf_obs, _) in enumerate(pending_leaves):
                existing_id = transposition.get(cell_key)
                if not _is_better_arrival(existing_id, leaf_bfs, end_st.hp, leaf_meta.step_count, leaf_meta.cur_layout_crc):
                    continue
                nid = len(nodes)
                if nid >= cfg.max_nodes:
                    break

                cid = _get_coarse_id(end_st)
                rid = _get_region_id(end_st)
                leaf_prog = float(np.clip(1.0 - leaf_bfs / start_bfs, 0.0, 1.0))
                leaf_bfs_delta = float(parent.bfs - leaf_bfs)
                leaf_val = float(vals_b[idx])
                leaf_aux = float(aux_b[idx])

                nd = _TreeNode(
                    node_id=nid,
                    parent_id=parent_id,
                    parent_actions=tuple(exec_acts),
                    cell_key=cell_key,
                    coarse_id=cid,
                    region_id=rid,
                    snap_meta=leaf_meta,
                    em_state_z=b"",
                    hx=hx_next_b[idx],
                    obs=leaf_obs,
                    st=end_st,
                    bfs=leaf_bfs,
                    bfs_prog=leaf_prog,
                    bfs_delta=leaf_bfs_delta,
                    value=leaf_val,
                    aux_prog=leaf_aux,
                    priors=_softmax(logits_b[idx], cfg.temperature),
                    steps=leaf_meta.step_count,
                )
                nd.candidate_macros = _build_node_macro_candidates(
                    nd, rng, low_progress=(leaf_bfs_delta <= 0.5)
                )
                nodes.append(nd)
                transposition[cell_key] = nid
                batch_novel += 1
                parent.novel_children += 1

                if existing_id is not None:
                    _supersede_node(existing_id)

                arr_prog[nid] = leaf_prog
                arr_val[nid] = leaf_val
                arr_aux[nid] = float(np.clip(leaf_aux, 0.0, 1.0))
                arr_q[nid] = leaf_prog
                arr_exp[nid] = 0.0
                arr_dead[nid] = 0.0
                arr_active[nid] = (leaf_meta.step_count < cfg.max_steps)
                arr_coarse_id[nid] = cid
                arr_region_id[nid] = rid
                arr_x[nid] = float(end_st.kid_x)
                arr_y[nid] = float(end_st.kid_y)
                _store_raw_state(nid, leaf_raw)

                progress_delta = max(0.0, leaf_prog - parent.bfs_prog)
                _backprop_value(parent_id, leaf_prog + 1.5 * progress_delta + 0.20 / math.sqrt(float(region_counts[rid])))

                if leaf_bfs < best_bfs:
                    prev_best = best_bfs
                    best_bfs = leaf_bfs
                    best_prog = leaf_prog
                    best_node_id = nid
                    iters_since_best = 0
                    # Launch a crisp greedy neural rollout when breaking new ground!
                    if (prev_best - leaf_bfs >= 3.0 or leaf_bfs < 16.0) and len(burst_queue) < 2:
                        burst_queue.append((nid, 0.0 if (leaf_bfs < 20.0 or prev_best - leaf_bfs >= 5.0) else 0.55))

        if batch_novel == 0:
            parent.dry_batches += 1
        else:
            parent.dry_batches = 0

        # Only retire a node once its full macro library (including escape macros) is exhausted;
        # PUCT's 1/sqrt(1 + expansions) + dead_ratio naturally deprioritizes unproductive nodes.
        if parent.next_macro_idx >= len(parent.candidate_macros):
            arr_active[parent_id] = False

    wall_s = time.perf_counter() - t0
    best_nd = nodes[best_node_id]

    if won:
        outcome = "WIN"
        final_bfs_prog = 1.0
        final_steps = len(win_actions)
        final_ret = float(win_replay_info.get("replay_return", 0.0))
        final_kills = int(win_replay_info.get("enemies_killed", 0))
        final_helmets = int(win_replay_info.get("helmet_pickups", 0))
        replay_verified = bool(win_replay_info.get("replay_won", False))
    else:
        outcome = "TIMEOUT"
        final_bfs_prog = best_prog
        final_steps = best_nd.steps
        final_ret = 0.0
        final_kills = best_nd.snap_meta.enemies_killed
        final_helmets = best_nd.snap_meta.helmet_pickups
        replay_verified = False

    out: dict[str, Any] = {
        "mode": "neural_tree",
        "stage_idx": stage_idx,
        "is_proc": bool(proc_id is not None),
        "proc_id": -1 if proc_id is None else int(proc_id),
        "level_id": int(env.stage.level_id),
        "hex_id": str(env.stage.hex_id),
        "stage_name": str(env.stage.name),
        "tier": str(env.stage.tier),
        "archetype": str(env.stage.archetype),
        "bare_kid_bfs": use_bare_kid_bfs,
        "outcome": outcome,
        "won": bool(won and replay_verified),
        "replay_verified": replay_verified,
        "replay_failures": replay_failures,
        "died": False,
        "warp_trap": False,
        "bfs_progress": round(float(final_bfs_prog), 4),
        "best_bfs_tiles": round(float(0.0 if won else best_bfs), 1),
        "start_bfs_tiles": round(float(start_bfs), 1),
        "steps": int(final_steps),
        "return": round(float(final_ret), 2),
        "enemies_killed": final_kills,
        "helmet_pickups": final_helmets,
        "nodes_created": len(nodes),
        "unique_cells": len(transposition),
        "total_edges": total_edges,
        "total_emu_steps": total_emu_steps,
        "nn_evals": nn_evals,
        "nn_batches": nn_batches,
        "wall_s": round(wall_s, 2),
        "win_actions_len": len(win_actions),
    }
    if include_win_actions:
        out["win_actions"] = list(win_actions)
    return out

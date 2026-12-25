"""Discrete Mega Drive action table for Kid Chameleon.

Verified live on KidChameleon-Genesis-v0:
- A = Run / Dash
- B = Jump (and Crawl+B triggers the BLW2 Plethora warp)
- C = Special / Helmet ability
- stable-retro Genesis button order:
  ['B', 'A', 'MODE', 'START', 'UP', 'DOWN', 'LEFT', 'RIGHT', 'C', 'Y', 'X', 'Z']
"""
from __future__ import annotations

import numpy as np

RETRO_BUTTONS = ("B", "A", "MODE", "START", "UP", "DOWN", "LEFT", "RIGHT", "C", "Y", "X", "Z")
BTN_IDX = {b: i for i, b in enumerate(RETRO_BUTTONS)}

# 21 discrete actions covering all 10 helmets, platforming, telepads, and Plethora warp
ACTION_NAMES: tuple[str, ...] = (
    "NOOP",
    "RIGHT",
    "LEFT",
    "RIGHT+A",
    "LEFT+A",
    "B",
    "RIGHT+B",
    "LEFT+B",
    "RIGHT+A+B",
    "LEFT+A+B",
    "DOWN",
    "DOWN+RIGHT",
    "DOWN+LEFT",
    "DOWN+B",
    "C",
    "RIGHT+C",
    "LEFT+C",
    "UP",
    "UP+B",
    "RIGHT+B+C",
    "LEFT+B+C",
    "START",
)


def _build_table() -> np.ndarray:
    tbl = np.zeros((len(ACTION_NAMES), len(RETRO_BUTTONS)), dtype=np.int8)
    for i, name in enumerate(ACTION_NAMES):
        if name == "NOOP":
            continue
        for tok in name.split("+"):
            tbl[i, BTN_IDX[tok]] = 1
    return tbl


ACTION_TABLE: np.ndarray = _build_table()
NUM_ACTIONS: int = len(ACTION_NAMES)
ACTION_START: int = ACTION_NAMES.index("START")
NUM_GAMEPLAY_ACTIONS: int = ACTION_START  # 21 actions excluding START

# Action sampling priors for Go-Explore platforming bursts (over gameplay actions)
PLATFORM_WEIGHTS = np.array(
    [
        0.02,  # NOOP
        0.10,  # RIGHT
        0.06,  # LEFT
        0.16,  # RIGHT+A
        0.07,  # LEFT+A
        0.05,  # B
        0.12,  # RIGHT+B
        0.06,  # LEFT+B
        0.14,  # RIGHT+A+B
        0.05,  # LEFT+A+B
        0.02,  # DOWN
        0.02,  # DOWN+RIGHT
        0.01,  # DOWN+LEFT
        0.01,  # DOWN+B
        0.02,  # C
        0.03,  # RIGHT+C
        0.02,  # LEFT+C
        0.01,  # UP
        0.01,  # UP+B
        0.01,  # RIGHT+B+C
        0.01,  # LEFT+B+C
    ],
    dtype=np.float64,
)
PLATFORM_WEIGHTS /= PLATFORM_WEIGHTS.sum()

# Boss-fight weights emphasize attacks, jumping, dodging left/right
BOSS_WEIGHTS = np.array(
    [
        0.02,  # NOOP
        0.08,  # RIGHT
        0.08,  # LEFT
        0.10,  # RIGHT+A
        0.10,  # LEFT+A
        0.08,  # B
        0.10,  # RIGHT+B
        0.10,  # LEFT+B
        0.08,  # RIGHT+A+B
        0.08,  # LEFT+A+B
        0.02,  # DOWN
        0.01,  # DOWN+RIGHT
        0.01,  # DOWN+LEFT
        0.01,  # DOWN+B
        0.03,  # C
        0.03,  # RIGHT+C
        0.03,  # LEFT+C
        0.01,  # UP
        0.01,  # UP+B
        0.01,  # RIGHT+B+C
        0.01,  # LEFT+B+C
    ],
    dtype=np.float64,
)
BOSS_WEIGHTS /= BOSS_WEIGHTS.sum()

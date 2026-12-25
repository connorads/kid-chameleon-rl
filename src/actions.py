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
    "START",       # index 21 (preserved for backward compatibility with saved RLE traces)
    "UP+LEFT",     # index 22 (Iron Knight / Red Stealth wall climb left)
    "UP+RIGHT",    # index 23 (Iron Knight / Red Stealth wall climb right)
    "UP+LEFT+B",   # index 24 (wall jump left)
    "UP+RIGHT+B",  # index 25 (wall jump right)
    "UP+LEFT+C",   # index 26 (Iron Knight wall climb left - tap C while holding UP+LEFT)
    "UP+RIGHT+C",  # index 27 (Iron Knight wall climb right - tap C while holding UP+RIGHT)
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
NUM_GAMEPLAY_ACTIONS: int = ACTION_START  # legacy 21 actions excluding START
GAMEPLAY_ACTION_INDICES: np.ndarray = np.array(
    [i for i in range(NUM_ACTIONS) if i != ACTION_START],
    dtype=np.int32,
)

# Action sampling priors for Go-Explore platforming bursts (over GAMEPLAY_ACTION_INDICES)
PLATFORM_WEIGHTS = np.array(
    [
        0.02,  # NOOP
        0.09,  # RIGHT
        0.06,  # LEFT
        0.15,  # RIGHT+A
        0.07,  # LEFT+A
        0.05,  # B
        0.11,  # RIGHT+B
        0.06,  # LEFT+B
        0.13,  # RIGHT+A+B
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
        0.01,  # UP+LEFT
        0.01,  # UP+RIGHT
        0.01,  # UP+LEFT+B
        0.01,  # UP+RIGHT+B
        0.01,  # UP+LEFT+C
        0.01,  # UP+RIGHT+C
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
        0.00,  # UP+LEFT
        0.00,  # UP+RIGHT
        0.00,  # UP+LEFT+B
        0.00,  # UP+RIGHT+B
        0.00,  # UP+LEFT+C
        0.00,  # UP+RIGHT+C
    ],
    dtype=np.float64,
)
BOSS_WEIGHTS /= BOSS_WEIGHTS.sum()

# Balanced vertical + Iron Knight wall-climb weights (alternating UP+DIR and UP+DIR+C taps!)
VERTICAL_CLIMB_WEIGHTS = np.array(
    [
        0.01,  # NOOP
        0.04,  # RIGHT
        0.04,  # LEFT
        0.05,  # RIGHT+A
        0.05,  # LEFT+A
        0.05,  # B
        0.07,  # RIGHT+B
        0.07,  # LEFT+B
        0.06,  # RIGHT+A+B
        0.06,  # LEFT+A+B
        0.01,  # DOWN
        0.01,  # DOWN+RIGHT
        0.01,  # DOWN+LEFT
        0.01,  # DOWN+B
        0.01,  # C
        0.02,  # RIGHT+C
        0.02,  # LEFT+C
        0.02,  # UP
        0.02,  # UP+B
        0.01,  # RIGHT+B+C
        0.01,  # LEFT+B+C
        0.09,  # UP+LEFT (release C while clinging left)
        0.09,  # UP+RIGHT (release C while clinging right)
        0.04,  # UP+LEFT+B
        0.04,  # UP+RIGHT+B
        0.10,  # UP+LEFT+C (Iron Knight climb tap left!)
        0.10,  # UP+RIGHT+C (Iron Knight climb tap right!)
    ],
    dtype=np.float64,
)
VERTICAL_CLIMB_WEIGHTS /= VERTICAL_CLIMB_WEIGHTS.sum()

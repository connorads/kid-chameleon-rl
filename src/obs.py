"""Observation preprocessing for Kid Chameleon closed-loop policy."""
from __future__ import annotations

import numpy as np
from PIL import Image

from src.kc_ram import BOSS_LEVELS, KidState

OBS_H = 84
OBS_W = 84
EGO_DIM = 18


def preprocess_frame(rgb: np.ndarray) -> np.ndarray:
    """Downsample Mega Drive (224, 320, 3) uint8 RGB frame to (3, 84, 84) uint8 CHW."""
    img = Image.fromarray(rgb)
    small = img.resize((OBS_W, OBS_H), Image.Resampling.BILINEAR)
    arr = np.asarray(small, dtype=np.uint8)
    return np.transpose(arr, (2, 0, 1)).copy()


def extract_ego(st: KidState) -> np.ndarray:
    """Compact 18-float ego vector (strictly HUD + local kinematics, zero level-script cheating)."""
    vec = np.zeros(EGO_DIM, dtype=np.float32)
    # 0..9: helmet one-hot (10 forms)
    if 0 <= st.helmet < 10:
        vec[st.helmet] = 1.0
    # 10..11: kid velocity (normalised)
    vec[10] = np.clip(st.kid_vx / 8.0, -2.0, 2.0)
    vec[11] = np.clip(st.kid_vy / 10.0, -2.0, 2.0)
    # 12: movement state (0..6 -> 0..1)
    vec[12] = min(st.movement, 6) / 6.0
    # 13: hp normalised
    vec[13] = min(st.hp, 5) / 5.0
    # 14: in_game flag
    vec[14] = 1.0 if st.in_game else 0.0
    # 15: in boss arena flag
    vec[15] = 1.0 if st.level_id in BOSS_LEVELS else 0.0
    # 16..17: screen-relative position of Kid inside camera (0..1)
    vec[16] = np.clip((st.kid_x - st.cam_x) / 320.0, -0.5, 1.5)
    vec[17] = np.clip((st.kid_y - st.cam_y) / 224.0, -0.5, 1.5)
    return vec

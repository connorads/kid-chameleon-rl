#!/usr/bin/env python3
"""Comprehensive, brutally honest final scientific audit of our Kid Chameleon Generalists.

Evaluates candidate checkpoints strictly on TRUE EXIT-FLAG CLEARS (`is_level_clear`), zero
Elsewhere-warp false positives:
1. Strict 1-life 51-stage benchmark (35 train + 16 strictly held-out unseen: clean, helmet, 5% sticky)
2. Authentic Mega Drive 3-life eval on the 12 unseen direct stages (real game rules, 3 lives)
3. All-10-helmet (0..9) sweep on unseen easy/hard stages
4. Real Sequential Campaign from Blue Lake Woods 1 with 3 lives (NO Level 2 warp!)

Saves full JSON report to `docs/generalist_audit_v2.json`.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from scripts.build_multistage_pool import HELMET_NAMES
from src.eval_generalist import evaluate_generalist, evaluate_sequential_campaign
from src.generalist_env import GeneralistKidEnv
from src.generalist_model import GeneralistConvGRU
from src.generalist_obs import NUM_GEN_ACTIONS
from src.kc_ram import read_state


def eval_3life_unseen(sd: dict[str, torch.Tensor], max_steps: int = 1200) -> dict[str, Any]:
    """Evaluate on the 12 unseen direct stages under authentic 3-life Mega Drive rules (T=0.35)."""
    policy = GeneralistConvGRU()
    policy.load_state_dict({k: v.detach().cpu() for k, v in sd.items()})
    policy.eval()

    env = GeneralistKidEnv(
        bench_dir="archives/generalist_bench",
        split="unseen",
        frame_skip=4,
        max_steps=max_steps,
        stall_steps=220,
        sticky_prob=0.0,
        random_helmet_prob=0.0,
        start_jitter_max=0,
        frontier_prob=0.0,
        seed=888,
    )
    rows = []
    for idx in range(12):
        # Play up to 3 lives (3 attempts with slight natural T=0.35 diversity if life lost)
        won_any = False
        best_bfs = 0.0
        total_kills = 0
        lives_used = 0
        for life in range(3):
            lives_used = life + 1
            obs, _ = env.reset(stage_idx=idx, helmet_id=0, jitter_frames=life * 2)
            hx = policy.initial_state(1, torch.device("cpu"))
            rng = np.random.default_rng(500 + idx * 13 + life * 97)
            with torch.no_grad():
                while True:
                    logits, _, hx = policy(torch.from_numpy(obs).view(1, 1, -1), hx)
                    if life == 0:
                        a = int(logits[0, 0].argmax().item())
                    else:
                        p = torch.softmax(logits[0, 0] / 0.35, dim=-1).numpy()
                        a = int(rng.choice(NUM_GEN_ACTIONS, p=p))
                    obs, _, tm, tr, inf = env.step(a)
                    if tm or tr:
                        break
            best_bfs = max(best_bfs, float(inf["bfs_progress"]))
            total_kills = max(total_kills, int(inf["enemies_killed"]))
            if inf["won"]:
                won_any = True
                break
        rows.append({
            "hex_id": env.stage.hex_id,
            "name": env.stage.name,
            "tier": env.stage.tier,
            "won": won_any,
            "lives_used": lives_used,
            "best_bfs": round(best_bfs, 4),
            "kills": total_kills,
        })
    env.close()
    return {
        "wins": sum(int(r["won"]) for r in rows),
        "total": len(rows),
        "win_rate": round(float(np.mean([r["won"] for r in rows])), 4),
        "mean_bfs": round(float(np.mean([r["best_bfs"] for r in rows])), 4),
        "rows": rows,
    }


def eval_10_helmets(sd: dict[str, torch.Tensor]) -> list[dict[str, Any]]:
    """Evaluate all 10 helmets (0..9) across 3 diverse unseen stages (Secret Vault, Twilight Ridge, Whispering Woods 1)."""
    policy = GeneralistConvGRU()
    policy.load_state_dict({k: v.detach().cpu() for k, v in sd.items()})
    policy.eval()

    env = GeneralistKidEnv(
        bench_dir="archives/generalist_bench",
        split="unseen",
        frame_skip=4,
        max_steps=900,
        stall_steps=200,
        sticky_prob=0.0,
        random_helmet_prob=0.0,
        start_jitter_max=0,
        frontier_prob=0.0,
        seed=777,
    )
    out = []
    test_indices = [0, 4, 8]  # Secret Vault (easy), Twilight Ridge (easy), Whispering Woods 1 (hard)
    for h in range(10):
        progs, kills, specs, wins = [], [], [], 0
        for idx in test_indices:
            obs, _ = env.reset(stage_idx=idx, helmet_id=h, jitter_frames=0)
            hx = policy.initial_state(1, torch.device("cpu"))
            with torch.no_grad():
                while True:
                    logits, _, hx = policy(torch.from_numpy(obs).view(1, 1, -1), hx)
                    obs, _, tm, tr, inf = env.step(int(logits[0, 0].argmax().item()))
                    if tm or tr:
                        break
            progs.append(float(inf["bfs_progress"]))
            kills.append(int(inf["enemies_killed"]))
            specs.append(float(inf["special_uses"]) / max(1, int(inf["steps"])))
            wins += int(inf["won"])
        out.append({
            "helmet_id": h,
            "helmet_name": HELMET_NAMES[h],
            "wins": wins,
            "mean_bfs": round(float(np.mean(progs)), 4),
            "mean_kills": round(float(np.mean(kills)), 2),
            "special_frac": round(float(np.mean(specs)), 3),
        })
    env.close()
    return out


def main() -> None:
    candidates = [
        ("gen_conv_distill_r2", "checkpoints/gen_conv_distill_r2/best.pt"),
        ("gen_conv_dagger_r1", "checkpoints/gen_conv_dagger_r1/best.pt"),
    ]
    report: dict[str, Any] = {"timestamp": time.strftime("%Y-%m-%d %H:%M:%S"), "models": {}}

    for name, ckpt_path in candidates:
        p = Path(ckpt_path)
        if not p.exists():
            continue
        print(f"\n================ AUDITING {name} ({ckpt_path}) ================")
        ck = torch.load(p, map_location="cpu", weights_only=False)
        sd = ck["model"] if "model" in ck else ck

        ev = evaluate_generalist(sd, workers=8, quick=False)
        r3 = eval_3life_unseen(sd)
        camp = evaluate_sequential_campaign(sd)
        hlm = eval_10_helmets(sd)

        summary = {
            "ckpt": ckpt_path,
            "composite": ev["composite"],
            "train_direct": ev["train_direct"],
            "train_clean": ev["train_clean"],
            "unseen_direct": ev["unseen_direct"],
            "unseen_clean": ev["unseen_clean"],
            "unseen_helmet": ev["unseen_helmet"],
            "unseen_sticky5": ev["unseen_sticky5"],
            "by_tier_unseen": ev["by_tier_unseen"],
            "unseen_3life": r3,
            "sequential_campaign": camp,
            "helmets_0_to_9": hlm,
            "train_wins": [
                {"hex": f"0x{r['level_id']:02X}", "name": r["stage_name"], "tier": r["tier"], "steps": r["steps"], "kills": r["enemies_killed"]}
                for r in ev["rows"] if r["tag"] == "train_clean" and r["won"]
            ],
            "unseen_clean_rows": [
                {"hex": f"0x{r['level_id']:02X}", "name": r["stage_name"], "tier": r["tier"], "outcome": r["outcome"], "bfs": round(r["bfs_progress"], 4), "kills": r["enemies_killed"], "steps": r["steps"]}
                for r in ev["rows"] if r["tag"] == "unseen_clean"
            ],
        }
        report["models"][name] = summary
        print(
            f"  comp={ev['composite']:5.2f} | TR_DIR={ev['train_direct']['win']*100:5.1f}%({ev['train_direct']['bfs']*100:4.1f}%) | "
            f"UN_DIR={ev['unseen_direct']['win']*100:5.1f}%({ev['unseen_direct']['bfs']*100:4.1f}%) | "
            f"UN_STICKY5={ev['unseen_sticky5']['bfs']*100:4.1f}% | "
            f"UN_3LIFE={r3['wins']}/12({r3['mean_bfs']*100:4.1f}%) | "
            f"CAMPAIGN={camp['stages_cleared_count']} stages {camp['stages_cleared_hex']}"
        )
        print("  Train wins:", [w["name"] for w in summary["train_wins"]])

    out_path = Path("docs/generalist_audit_v2.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2) + "\n")
    print(f"\nSaved complete scientific audit to {out_path}")


if __name__ == "__main__":
    main()

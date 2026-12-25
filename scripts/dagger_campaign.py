"""Autonomous Closed-Loop DAgger + Micro-Go-Explore Recovery Campaign.

Each round:
1. Evaluate current checkpoint closed-loop on real stable-retro (greedy + jittered seeds).
2. Log metrics to metrics.jsonl and NOTES.md.
3. Stop early if greedy wins AND >= 75% of jittered episodes win (or max rounds hit).
4. For up to 3 failed rollouts, run targeted M5 Go-Explore recovery from the drifted savestate
   ~2s before failure to reach the next milestone (BLW2, Plethora, or EndSequence).
5. Rebuild combined 60Hz dataset and fine-tune on the warm Colab GPU session with moving-KL.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

from src.dataset import record_trace_dataset
from src.eval_policy import evaluate_policy
from src.go_explore import run_go_explore

ROOT = Path(__file__).resolve().parent.parent


def _append_note(notes_path: Path, line: str) -> None:
    with notes_path.open("a") as f:
        f.write(line + "\n")


def _next_target_level(fail_level_hex: str) -> int | None:
    lvl = int(fail_level_hex, 16)
    if lvl == 0x00:
        return 0x01  # Reach Blue Lake Woods 2
    if lvl == 0x01:
        return 0x33  # Reach Plethora via warp
    return None  # In Plethora -> go all the way to EndSequence (0x30)!


def run_dagger_campaign(
    init_ckpt: Path,
    base_traces: list[Path],
    work_dir: Path,
    rounds: int = 6,
    backend: str = "local_mps",
    gpu: str = "L4",
    obs_mode: str = "hybrid",
    session_name: str = "kc-rl",
    reuse_session: bool = True,
    stop_colab_at_end: bool = True,
    ft_steps: int = 800,
) -> dict:
    work_dir.mkdir(parents=True, exist_ok=True)
    notes_path = ROOT / "NOTES.md"
    metrics_path = work_dir / "metrics.jsonl"

    all_traces: list[Path] = list(base_traces)
    cur_ckpt = init_ckpt
    best_ckpt = init_ckpt
    best_score = (-1, -1, 0, -37)  # (greedy_won, jitter_wins, max_lvls, -min_boss_hp)

    for rnd in range(1, rounds + 1):
        print(f"\n================ DAgger ROUND {rnd}/{rounds} ================", flush=True)
        round_dir = work_dir / f"round_{rnd:02d}"
        fail_dir = round_dir / "fail_seeds"
        replay_dir = round_dir / "replays"

        # 1. Closed-loop evaluation: 1 greedy + 4 jittered episodes
        eval_specs = [
            (True, 0.0, 0),
            (True, 0.03, 101),
            (True, 0.05, 102),
            (True, 0.08, 103),
            (False, 0.05, 104),
        ]
        results = []
        for greedy, jit, seed in eval_specs:
            res = evaluate_policy(
                ckpt_path=cur_ckpt,
                start_state="BlueLakeWoods1",
                max_steps=19000,
                greedy=greedy,
                temperature=0.5,
                jitter_prob=jit,
                seed=seed,
                record_dir=replay_dir if (greedy and jit == 0.0) else None,
                save_fail_trace_dir=fail_dir,
                device_str="mps" if _mps_ok() else "cpu",
                auto_titlecard=False,
            )
            results.append(res)

        greedy_res = results[0]
        jitter_wins = sum(1 for r in results[1:] if r["won"])
        max_lvls = max(len(r["levels_seen"]) for r in results)
        min_bhp = min(r["min_boss_hp"] for r in results)

        rec = {
            "round": rnd,
            "ckpt": str(cur_ckpt),
            "obs_mode": obs_mode,
            "num_traces": len(all_traces),
            "greedy_won": greedy_res["won"],
            "greedy_reason": greedy_res["end_reason"],
            "greedy_levels": greedy_res["levels_seen"],
            "greedy_min_boss_hp": greedy_res["min_boss_hp"],
            "greedy_max_x": greedy_res["max_x_by_level"],
            "jitter_wins": jitter_wins,
            "jitter_total": len(results) - 1,
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
        with metrics_path.open("a") as f:
            f.write(json.dumps(rec) + "\n")

        _append_note(
            notes_path,
            f"- **Round {rnd} ({obs_mode}, {len(all_traces)} traces).** "
            f"Greedy won={rec['greedy_won']} ({rec['greedy_reason']}, lvls={rec['greedy_levels']}, "
            f"minBossHP={rec['greedy_min_boss_hp']}), jitter={jitter_wins}/{len(results)-1}.",
        )

        score_tuple = (int(greedy_res["won"]), jitter_wins, max_lvls, -min_bhp)
        if score_tuple > best_score:
            best_score = score_tuple
            best_ckpt = cur_ckpt

        # Stop if greedy wins AND at least 3/4 jittered episodes win!
        if greedy_res["won"] and jitter_wins >= 3:
            print(f"[DAgger] SUCCESS! Greedy won + {jitter_wins}/4 jitter wins at round {rnd}!", flush=True)
            break

        if rnd == rounds:
            break

        # 2. Run micro-Go-Explore recovery from up to 2 unique failure points (greedy first, then hardest jitter fail)
        failed = [r for r in results if not r["won"] and r.get("fail_seed_path")]
        new_recovery_traces: list[Path] = []
        for fi, fr in enumerate(failed[:2]):
            seed_p = Path(fr["fail_seed_path"])
            target_lvl = _next_target_level(fr["final_level"])
            rec_dir = round_dir / f"recovery_{fi}"
            max_sec = 75.0 if target_lvl == 0x01 else (120.0 if target_lvl == 0x33 else 150.0)
            print(
                f"[DAgger] Running micro-Go-Explore recovery #{fi} from {seed_p.name} "
                f"(fail_lvl={fr['final_level']} -> target={hex(target_lvl) if target_lvl else 'EndSequence'}, {max_sec}s)",
                flush=True,
            )
            summary = run_go_explore(
                start_state="BlueLakeWoods1",
                mode="any_percent",
                workers=8,
                max_seconds=max_sec,
                bursts_per_task=8,
                burst_frames=220,
                out_dir=rec_dir,
                stop_on_level=target_lvl,
                stop_on_ending=True,
                seed_trace_path=seed_p,
            )
            bt = rec_dir / "best_trace.json"
            if bt.exists() and (summary["solved"] or len(summary["levels_reached"]) > 0):
                # Focus training frames on the recovery window (180f before drift -> end) to avoid prefix oversampling!
                bdata = json.loads(bt.read_text())
                snap_step = int(json.loads(seed_p.read_text()).get("snap_step", 0))
                bdata["record_from_frame"] = max(0, snap_step - 180)
                bt.write_text(json.dumps(bdata))
                new_recovery_traces.append(bt)
                print(
                    f"[DAgger] Added recovery trace {bt} (solved={summary['solved']}, "
                    f"record_from={bdata['record_from_frame']})",
                    flush=True,
                )

        if not new_recovery_traces:
            print("[DAgger] No new recovery traces produced this round; re-training longer on existing data.", flush=True)
        else:
            all_traces.extend(new_recovery_traces)

        # 3. Rebuild combined 60Hz dataset and fine-tune on warm Colab GPU
        ds_path = round_dir / f"dataset_r{rnd:02d}.npz"
        record_trace_dataset(all_traces, ds_path, frame_skip=1)

        next_ckpt_dir = work_dir / f"ckpt_r{rnd:02d}"
        if backend == "colab":
            cmd = [
                sys.executable,
                str(ROOT / "scripts" / "colab_train.py"),
                "--dataset", str(ds_path),
                "--out-dir", str(next_ckpt_dir),
                "--gpu", gpu,
                "--obs-mode", obs_mode,
                "--steps", str(ft_steps),
                "--batch-size", "32",
                "--seq-len", "96",
                "--lr", "2e-4",
                "--init-ckpt", str(cur_ckpt),
                "--kl-coef", "0.05",
                "--session", session_name,
                "--keep",
            ]
            if reuse_session:
                cmd.append("--reuse")
            print("[DAgger] Launching Colab GPU fine-tuning...", flush=True)
            subprocess.run(cmd, cwd=str(ROOT), check=True)
            reuse_session = True
        else:
            cmd = [
                sys.executable,
                "-m", "src.train_bc",
                "--dataset", str(ds_path),
                "--out-dir", str(next_ckpt_dir),
                "--obs-mode", obs_mode,
                "--steps", str(ft_steps),
                "--batch-size", "16",
                "--seq-len", "96",
                "--lr", "2e-4",
                "--init-ckpt", str(cur_ckpt),
                "--kl-coef", "0.05",
                "--device", "mps" if _mps_ok() else "cpu",
            ]
            print("[DAgger] Launching local M5 MPS fp16 fine-tuning...", flush=True)
            subprocess.run(cmd, cwd=str(ROOT), check=True)
        cur_ckpt = next_ckpt_dir / "best.pt"

    if backend == "colab" and stop_colab_at_end:
        subprocess.run(
            ["colab", "--config", str(ROOT / ".colab-config.json"), "stop", "-s", session_name],
            check=False,
        )

    return {"best_ckpt": str(best_ckpt), "best_score": best_score, "num_traces": len(all_traces)}


def _mps_ok() -> bool:
    import torch
    return hasattr(torch.backends, "mps") and torch.backends.mps.is_available()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--init-ckpt", required=True)
    p.add_argument("--base-traces", nargs="+", required=True)
    p.add_argument("--work-dir", default="campaigns/anypct_dagger")
    p.add_argument("--rounds", type=int, default=6)
    p.add_argument("--backend", choices=("local_mps", "colab"), default="local_mps")
    p.add_argument("--gpu", default="L4")
    p.add_argument("--obs-mode", choices=("hybrid", "pixels_only"), default="hybrid")
    p.add_argument("--ft-steps", type=int, default=800)
    p.add_argument("--session", default="kc-rl")
    p.add_argument("--no-reuse", action="store_true")
    p.add_argument("--keep-colab", action="store_true")
    args = p.parse_args()
    res = run_dagger_campaign(
        init_ckpt=Path(args.init_ckpt),
        base_traces=[Path(t) for t in args.base_traces],
        work_dir=Path(args.work_dir),
        rounds=args.rounds,
        backend=args.backend,
        gpu=args.gpu,
        obs_mode=args.obs_mode,
        session_name=args.session,
        reuse_session=not args.no_reuse,
        stop_colab_at_end=not args.keep_colab,
        ft_steps=args.ft_steps,
    )
    print("[DAgger] Final summary:", json.dumps(res, indent=2), flush=True)


if __name__ == "__main__":
    main()

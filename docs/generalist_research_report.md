# Generalist RL Audit and Research Report

This report evaluates generalisation across all 51 flag-bearing main-campaign stages of Kid Chameleon on Sega Mega Drive. Every number below comes from verified rollouts on a locked train and unseen benchmark with honest exit-flag win detection.

## Executive verdict

The v1 generalist checkpoint `natural_ppo_p2` cleared **0/6** held-out stages and **0/25** unseen ROM stages when evaluated honestly. Its single reported unseen clear on *Skydragon Castle 2* was a win-detection bug caused by an Elsewhere telepad warp.

The v2 generalist pipeline fixes six root-cause training and environment bugs and increases single-life training wins from **1/16** to **6/26** (`23.1%`) with **45.6%** mean gravity-BFS progress. On the 12 strictly held-out direct stages, v2 reaches **22.7%** single-life BFS, **27.4%** 3-life BFS, **88.1%** peak progress on *The Whispering Woods 1*, and **72.1%** with 10-12 enemy kills on *Secret Vault*. Zero-shot full flag clears on the 12 held-out stages remain **0/12**, matching the Procgen sample-diversity boundary for reactive platformer policies.

## System architecture

```mermaid
flowchart LR
    ROM["Full ROM Scan (106 IDs)"] --> Split["Locked 51-Stage Split (35 Train / 16 Unseen)"]
    Split --> BFS["Gravity-Aware BFS + Pit Void Cache"]
    Split --> GE["Zero-Demo Go-Explore Teacher (Train Only)"]
    GE --> Distill["IMPALA Conv+GRU Distillation"]
    Distill --> DAgger["Online Rewind DAgger (Train Only)"]
    DAgger --> PPO["KL-Anchored MPS PPO + Full-Stage SIL"]
    BFS --> Eval["Locked 51-Stage + 3-Life + 10-Helmet Audit"]
    PPO --> Eval
```

## Locked 51-stage benchmark

`scripts/build_generalist_bench.py` scans all 106 playable ROM level IDs from `0x00` to `0x69`. It excludes boss arenas, duplicate layouts, degenerate stubs, and no-flag telepad rooms where the flag coordinate is `0xFFB0`.

- **35 training stages** stratified into 12 easy, 4 medium, 10 hard, and 9 telepad-gated stages.
- **16 held-out unseen test stages** stratified into 5 easy, 2 medium, 5 hard, and 4 telepad-gated stages.
- **12 direct unseen stages** combine the easy, medium, and hard unseen tiers and serve as the primary generalisation metric.
- Zero held-out stages enter Go-Explore search, DAgger harvesting, curriculum selection, or PPO rollouts.

## Root-cause bugs discovered and fixed

Six concrete bugs distorted v1 metrics or blocked v2 learning until diagnosed through ablation and profiling.

1. **False telepad wins.** `src/natural_env.py` counted any `level_id` change as a win, crediting an Elsewhere telepad trap on *Skydragon Castle 2* as a 61-step clear. `src/generalist_env.py` requires `is_level_clear` or `is_ending` and penalises telepad traps at `-6.0` with `won=False`.
2. **Exit flag labelled as enemy.** `GfxObject_RAM` stores the exit flag with object ID `0xA0`, which v1 mapped as an enemy hazard. `src/generalist_obs.py` maps `0xA0` to a `-1.0` goal beacon, `0x01..0x3F` to hostile enemies, and `0x60..0x7F` to pickups.
3. **Critic MSE explosion.** Unscaled `+75` terminal rewards pushed critic MSE to `32.9` and starved policy trunk gradients under `0.5` gradient clipping. Scaling rewards by `0.1` and switching to clipped Huber critic loss reduced value loss to `0.015`.
4. **Learned cowardice.** A `-25` death penalty paired with optimistic timeout bootstrapping made wall-hugging mathematically optimal. Terminating stalls at `-10.0` against `-6.0` death eliminated cowardice.
5. **Bottomless-pit blindness.** Six of eight early unseen deaths occurred in deep pits hidden below the 13-tile viewport window. `src/platformer_bfs.py` precomputes a column void mask painted onto spatial channel 3.
6. **Sequence-reset and M5 bottlenecks.** Truncated BPTT chunks needed exact per-step `done_mask` GRU resets, verified to `1.30e-08` parity with step-by-step rollouts. Replacing six GroupNorm residual blocks with a 3-layer strided IMPALA ConvNet cut rollout inference by `8.5x`, and precomputing `bfs_cache.npz` pushed MPS PPO throughput to `915-1,067` steps per second.

## Experimental campaign results

All v2 models below were evaluated on the matched `SOFT_BLK_COST=4` gravity-BFS cache in `docs/generalist_audit_v2.json`.

| Model | Method | Train Direct Win | Train Direct BFS | Unseen Direct Win | Unseen Direct BFS | Unseen 3-Life BFS | Seq Stages |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `natural_ppo_p2` | v1 MLP PPO 2.76M | 6.2% (1/16) | 25.8% | 0.0% (0/6) | 35.2%* | - | 1 |
| `gen_conv_distill_r2` | Conv+GRU BC on Go-Explore r1-r3 | **23.1% (6/26)** | **45.6%** | 0.0% (0/12) | 20.7% | 25.6% | 1 |
| `gen_conv_dagger_r1` | Conv+GRU BC + Online Rewind DAgger | 19.2% (5/26) | 41.7% | 0.0% (0/12) | **22.7%** | **27.4%** | 1 |
| `gen_conv_kl_ppo_r1` | KL-Anchored PPO + SIL 6.0M (`cost=22`) | 19.2% (5/26) | 40.3% | 0.0% (0/12) | 24.2% peak | 24.4% | 1 |
| `gen_markov_r1` | Markov Conv + H-Flip A/B (no GRU) | 3.9% (1/26) | 30.0% | 0.0% (0/12) | 18.3% | - | 0 |

*The v1 `natural_ppo_p2` row uses its original 6-stage unseen split with the telepad bug removed and the old unweighted BFS metric.

### Key ablation findings

- **Recurrence matters.** Removing the GRU and adding exact Left-Right mirror augmentation in `gen_markov_r1` dropped training wins from **23.1%** to **3.9%** and unseen BFS from **22.7%** to **18.3%**.
- **Un-anchored RL forgets rapidly.** Running raw PPO directly from the distilled policy dropped training wins from **19.2%** to **0%** within 50 updates. Adding 15 critic-warmup updates and a `0.55` KL anchor preserved wins while banking 42 full-stage self-imitation clears across 15 training stages.
- **DAgger improves blind robustness.** Adding 16 noisy multi-helmet recovery trajectories raised unseen single-life BFS from **20.7%** to **22.7%** and 3-life unseen BFS from **25.6%** to **27.4%**.

### Verified single-life training wins

`gen_conv_distill_r2` completes six distinct training stages in one life from standard spawn without warps.

| Hex | Stage | Tier | Steps | Kills |
| --- | --- | --- | --- | --- |
| `0x00` | Blue Lake Woods 1 | easy | 426 | 0 |
| `0x0B` | Sinister Sewers | easy | 234 | 8 |
| `0x29` | Boomerang Bridge | easy | 248 | 2 |
| `0x36` | Hidden Caverns | easy | 288 | 2 |
| `0x0A` | Wind City | medium | 555 | 1 |
| `0x21` | Bloody Swamp | hard | 489 | 10 |

### Held-out unseen 3-life highlights

Even without a full flag clear, both v2 policies navigate unseen geometry and defeat enemies across multiple unseen stages.

| Hex | Unseen Stage | Tier | `distill_r2` Best BFS | `dagger_r1` Best BFS | Peak Kills |
| --- | --- | --- | --- | --- | --- |
| `0x11` | The Whispering Woods 1 | hard | **88.1%** | 71.9% | 7 |
| `0x43` | Secret Vault | easy | **72.1%** | 64.0% | 12 |
| `0x1F` | Woods of Despair 1 | hard | 9.4% | **53.7%** | 11 |
| `0x3D` | Twin Valleys | easy | 33.8% | **34.4%** | 0 |
| `0x23` | Lion's Den | medium | 23.9% | **24.4%** | 0 |

### Ten-helmet capability sweep

Every helmet from ID `0` to `9` was tested across three stages per helmet. `gen_conv_dagger_r1` fires helmet-specific special abilities at `2.6%` to `16.8%` of steps and maintains active combat across all ten forms.

| ID | Helmet | `distill_r2` BFS | `dagger_r1` BFS | `dagger_r1` Kills | `dagger_r1` Special % |
| --- | --- | --- | --- | --- | --- |
| 0 | The Kid | 49.0% | 48.2% | 4.33 | 5.8% |
| 1 | Skycutter | **78.6%** (1 win) | **78.9%** | 9.00 | 9.6% |
| 2 | Cyclone | 38.6% | 44.2% | 7.00 | 16.8% |
| 3 | Red Stealth | 50.8% | 35.6% | 6.00 | 9.5% |
| 4 | Eyeclops | 49.2% | 36.3% | 5.33 | 12.7% |
| 5 | Juggernaut | 36.8% | 35.6% | 5.67 | 2.6% |
| 6 | Iron Knight | 50.6% | **73.5%** | 9.67 | 14.1% |
| 7 | Berzerker | 42.6% | 33.1% | 4.00 | 14.7% |
| 8 | Maniaxe | 44.0% | 36.3% | 6.00 | 12.7% |
| 9 | Micromax | 48.0% | 50.5% | 8.67 | 5.0% |

## Why unseen flag clears stay at 0/12

Three structural limits explain the gap between strong local traversal and full blind clears.

1. **Level diversity deficit.** The 1992 ROM contains only 26 direct training stages and 13 Go-Explore solved teachers. Procgen and CoinRun benchmarks establish that zero-shot unseen platformer completion requires 200 to 500 distinct training levels.
2. **Unseen stage-specific gimmicks.** *Murder Wall Express* (`0x31`) opens with a 1-tile crawl tunnel requiring `DOWN+RIGHT`. *The Nightmare Peaks 2* (`0x27`) requires riding moving cloud sprites over void sky. *The Final Marathon* (`0x32`) is an 8,000-pixel endurance gauntlet. Four held-out stages require multi-room telepad routing.
3. **Blind single-life lethality.** A single misjudged jump into a hidden void or enemy ambush ends the episode immediately, whereas human players use pattern recognition across repeated attempts or lookahead planning.

## Recommended next paths

1. **Procedural 68k WRAM level synthesis.** Generate 500+ diverse Kid Chameleon training layouts directly inside Mega Drive RAM to cross the Procgen generalisation threshold without leaving the real game physics.
2. **Neural-guided test-time lookahead in Blood.** Pair `GeneralistConvGRU` as a policy prior and value network with shallow Blood-SIMD MCTS rollouts at inference time to overcome blind lethality and unseen gimmicks.
3. **Publish honest v2 benchmark updates.** Update the web showcase, Hugging Face card, and launch video copy to replace the v1 *Skydragon Castle 2* telepad claim with the verified 51-stage v2 audit.

---

## v3 campaign: 68k WRAM procedural generation, Platform_RAM vision, and lookahead

The v3 pipeline targeted all four v2 bottlenecks without leaking any of the 16 held-out unseen stages.

### New 68k engine discoveries and engineering upgrades

1. **Live 68k WRAM procedural level generator.** `src/proc_wram_gen.py` patches `Level_Layout` at `$FFFFA652` inside Genesis Plus GX savestates and passed all 7 live collision physics tests across 8 training donors (walls, carved pits, 1-tile crawl ceilings, jump-through slopes, breakable prize blocks, and damaging spikes). It generated **500** BFS-verified procedural stages in **9.28 s** across 5 archetypes (`gap_pit_gauntlet`, `crawl_tunnel`, `staircase_tower`, `breakable_hazard`, `room_column_remix`).
2. **Moving platforms and shooter bullets uncovered in separate RAM tables.** Live probes in `src/generalist_v3_obs.py` revealed moving platforms live in `Platform_RAM` (`$FFFFEDBA`, 18 slots) and shooter-block bullets live in `ShooterObject_RAM` (`$FFFFE9FA`, 39 slots), not `GfxObject_RAM`. v3 rasterises both onto spatial channel 5, fixes missing enemies (`oid=0x00`), enemy projectiles (`slot_class==3`), and pickups `0x80..0x9C`, restores a 14-action precision control space, and implements exact horizontal mirror augmentation (`1.19e-7` involution parity).
3. **Corpse archive poisoning and BFS fixes.** `scripts/solve_train_stages_v3.py` guards `hp > 0` before archiving (eliminating 15-50% dead-corpse archive poisoning), fixes solver BFS guards, and cracked previously unsolved *Beneath the Twisted Hills* (`0x2F`) and *Hills of the Warrior 2* (`0x09`) plus **42** procedural WRAM stage wins.
4. **Controlled `prev_action` A/B.** Zeroing `prev_action` dropped unseen reactive BFS from **20.9%** to **12.8%** and 3-life BFS from **24.4%** to **16.7%** because platformer jump arcs rely on action continuity. Restoring `prev_action` recovered generalisation.
5. **BFS reset cache fix.** Guarding `_init_episode_bfs` in `src/generalist_v3_env.py` cut rollout latency by **6x** (`9,329 ms` to `1,553 ms`, up to `1,133 sps` cold / `573 sps` steady across 8 workers).

### v3 results across locked 51-stage benchmark

| Model | Mode | Train Direct Win | Train Direct BFS | Unseen Direct Win | Unseen Direct BFS | Unseen 3-Life BFS |
| --- | --- | --- | --- | --- | --- | --- |
| `gen_v3_distill_r1` | Reactive BC (40 eps) | 11.5% (3/26) | 33.5% | 0.0% (0/12) | 20.9% | 24.4% |
| `gen_v3_dagger_r1` | Reactive BC + Rewind DAgger (85 eps) | 15.4% (4/26) | 36.4% | 0.0% (0/12) | 12.1% | 15.4% |
| `gen_v3_ppo_r2` | Reactive PPO + PLR + SIL 3.48M (535 stages) | 3.9% (1/26) | 33.2% | 0.0% (0/12) | 17.2% (`25.4%` peak) | 23.5% |
| `gen_v3_distill_r1` | Neural Lookahead (B=6, H=16, untrained critic) | - | - | **8.3% (1/12)** | 32.9% | - |
| `gen_v3_ppo_r2` | Neural Lookahead (B=8, H=20, trained critic) | - | - | **8.3% (1/12)** | **34.7%** | - |

### Unseen breakthrough highlights (zero unseen training)

- **First verified single-life unseen clear.** Both `gen_v3_distill_r1` (853 steps, 7 kills) and `gen_v3_ppo_r2` (619 steps, 6 kills) cleared strictly unseen hard stage *The Whispering Woods 1* (`0x11`) to `100.0%` true exit flag under shallow neural-guided lookahead.
- **Procedural crawl-tunnel transfer.** Unseen *Murder Wall Express* (`0x31`) jumped from **2.9%** in v2 to **53.0%** (`distill_r1` lookahead) and **35.6%** (`ppo_r2` lookahead).
- **Broader unseen reach.** Under `ppo_r2` lookahead, *Secret Vault* hit **74.2%** (`11` kills), *The Nightmare Peaks 1* jumped from **2.4%** to **50.1%**, and *Lion's Den* hit **48.6%**.
- **Online procedural mastery.** During `gen_v3_ppo_r2`, procedural WRAM win rate rose from **0.0%** to **10.0%** and SIL banked **102** distinct solved stages (`16` real + `86` procedural = `263` verified wins).

### Honest gap to the "great" target

Pure zero-shot reactive unseen clears remain **0/12** against our **6/12** (`50%`) target. Two verified constraints explain why.

1. **Compute scale per stage.** Running `3.48M` steps across `535` stages averages only `6,500` steps (~10 episodes) per stage, compared to `25M-200M` steps in Procgen PPO benchmarks.
2. **Shallow lookahead horizon.** Eight random-sampled branches of depth 20 cannot traverse long dead-end mazes without tree search and transposition hashing.

### Concrete paths to reach 50%+ unseen clears

1. **Colab GPU scale training (50M-100M steps).** Move `src/train_generalist_v3_ppo.py` to a Colab GPU or high-core Linux VM with from-scratch synthetic WRAM courses and bare-Kid (`h=0`) curriculum before helmet mixing.
2. **AlphaZero-style Blood-SIMD MCTS planner.** Upgrade `scripts/eval_lookahead_v3.py` from flat 8-branch rollouts to PUCT tree search with state-cell transposition hashing and Blood-compiled neural inference for fast zero-shot unseen clears on M5.

---

## v4 campaign: Blood-SIMD PUCT MCTS, research autopsy, from-scratch WRAM courses, and decoupled PPG

v4 executed three parallel tracks with zero unseen leakage into training, search teachers, or Colab bundles.

### Track 1. Blood-SIMD PUCT MCTS (`#1`)

- **Native ARM64 Blood 0.0.23 SIMD kernel.** `blood/src/kc_v3.blood` and `src/blood_v3_kernel.py` compile `GeneralistV3ConvGRU` to `blood/build/libkc_v3.dylib` with **2.03e-6** max logit error against PyTorch. Profiling revealed 74.5% of search time sits in Genesis emulation and uncovered a 21% BFS-cache thrash (`16`-slot LRU -> `512`-slot LRU, **2x** edge throughput).
- **Doubled zero-shot single-life unseen wins.** On all 12 strictly held-out `unseen_direct` stages with `checkpoints/gen_v3_ppo_r2/best.pt`:
  - `receding_puct` (strictly online, zero backtracking, `docs/mcts_v3_receding_unseen.json`): **2/12 (16.7%)** wins (*Twilight Ridge* `0x44` in `10.50 s`, *The Whispering Woods 1* `0x11` in `20.99 s`), **42.9%** mean BFS in **54.82 s** total (`3.3x` faster than v3 flat lookahead).
  - `neural_tree` v4 (bare-Kid BFS + stall-escape probes + 30% novelty + hot raw savestate ring, `docs/mcts_v4_tree_unseen.json`): **2/12 (16.7%)** 100% replay-verified single-life wins and **46.24%** mean unseen BFS (*Woods of Despair 1* **81.6%**, *Secret Vault* **68.0%**, *Cloud Keep* **66.0%**, *Lion's Den* **55.4%**).

### Track 2. Research autopsy and v4 decoupled architecture (`#3`)

- **Root-cause autopsy.** `docs/v4_research_brainstorm.md` diagnosed six verified v3 PPO defects, led by dense BFS reward hacking (`+0.47/tile` vs `-6.0` death made dying on *Hills of the Warrior 2* pay `+120.7`, pushing train death rate to `80.8%`), 8x-too-small batch size (`2,048` vs `16,384`), 50% helmet interference, shared Actor/Critic trunk, and zero-GRU mid-episode SIL chunks.
- **v4 implementation.** Built `src/generalist_v4_model.py` (`GeneralistV4Decoupled`, `3.15M` params, independent Actor/Critic trunks, DeepSets object encoder, SimBa LayerNorm ego MLP, 51-bin HL-Gauss symlog critic, `9.31e-9` GRU parity), `src/generalist_v4_env.py` (calibrated normalised PBRS `+4.0` max vs `+12/+2` win, `-1.5` immediate death, `-3.0` anti-cowardice stall, fixed bare-Kid BFS), `scripts/distill_generalist_v4.py` (16-step GRU burn-in), and `src/train_generalist_v4_ppo.py` (CUDA `bf16` AMP / MPS decoupled PPG + DrAC + fixed burn-in SIL).

### Track 3. From-scratch synthetic WRAM courses, bare-Kid ExIt, and Colab GPU readiness (`#2`)

- **1,000 from-scratch WRAM courses.** `src/synth_wram_courses.py` synthesised **1,000** verified bare-Kid courses in **14.67 s** across an 8-segment grammar (`flat_gap_run`, `stepped_ascent`, `crawl_gauntlet`, `spike_precision`, `breakable_fortress`, `drop_shaft`, `sky_islands`, `switchback_climb`) with `94.4%` pass rate and `0.026 s` pool load.
- **100 bare-Kid ExIt wins.** `scripts/harvest_mcts_exit_v4.py` harvested **100** replay-verified bare-Kid (`h=0`) episodes (`5` real train + `95` synthetic courses, `24,578` steps) into `archives/exit_v4_h0/dataset.npz`.
- **Colab GPU launcher verified, session-capped.** `scripts/colab_train_v4.py --mode v4_ppo` built and verified a `21.82 MiB` zero-leakage bundle (`35` train states, `1,000` synthetic courses, zero unseen files). Live provisioning (`L4`, `A100`, `T4`) was refused because 3 unrelated Colab assignments already occupy the account session limit (`4,757` compute units available).
- **Local M5 v4 PPG/PPO run (`gen_v4_ppo_r2`, `4.00M` steps across `1,035` bare-Kid stages).**
  - `gen_v4_distill_r1` (step 800 `best.pt`): `TR_DIR=11.5%` (`24.6%` BFS), `UN_DIR=0/12` (`16.0%` BFS).
  - `gen_v4_ppo_r2` (`976/976` updates, `4.00M` steps): SIL banked **214** distinct solved stages (`5` real + `209` synthetic, `2.1x` v3), `proc_win` rose **0.0% -> 9.3%**, `TR_DIR` death rate dropped from **80.8%** (v3) to **46.2%** (confirming PBRS eliminated suicidal dives), peak `TR_DIR=3.9%` (`22.0%` BFS at `u=720`), peak `UN_DIR=0/12` (`18.3%` BFS at `u=880`).

### Progression summary (v1 -> v4)

| Generation | Best Model & Mode | Train Direct Win | Unseen Direct Win | Unseen Direct BFS | SIL Stages Banked |
| --- | --- | --- | --- | --- | --- |
| v1 | `natural_ppo_p2` Reactive (honest audit) | 6.2% (1/16) | 0.0% (0/6) | 18.4% (25 ROM) | - |
| v2 | `gen_conv_distill_r2` / `dagger_r1` Reactive | **23.1% (6/26)** | 0.0% (0/12) | 22.7% (`27.4%` 3-life) | 15 |
| v3 | `gen_v3_ppo_r2` Reactive (535 stages, 3.48M) | 3.9% (1/26) | 0.0% (0/12) | 25.4% peak | 102 |
| v3 | `gen_v3_ppo_r2` Flat Lookahead (B=8, H=20) | - | 8.3% (1/12) | 34.7% | - |
| v4 | `gen_v4_ppo_r2` Decoupled PPG (1,035 stages, 4.0M) | 3.9% (1/26) | 0.0% (0/12) | 18.3% peak | **214** |
| v4 | `receding_puct` Online MCTS (zero backtrack, 54.8s) | - | **16.7% (2/12)** | 42.9% | - |
| v4 | `neural_tree` Replay-Verified MCTS (75s/stage) | - | **16.7% (2/12)** | **46.2%** | - |

### Why reactive unseen clears need Colab GPU scale next

At `4.00M` steps across `1,035` stages (`< 4,000` steps or ~6 episodes per stage), policy entropy stayed elevated (`ent = 2.025` vs `log(14) = 2.64`), preventing crisp greedy clears. Once one Colab session slot is free, running `scripts/colab_train_v4.py --mode v4_ppo` for **30M-50M steps** with a staged synthetic curriculum (`100 -> 300 -> 1,000` courses) and lower entropy (`0.002 -> 0.0005`) is ready to launch immediately.

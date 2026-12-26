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

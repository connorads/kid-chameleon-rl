# Kid Chameleon RL Lab Notebook

Clean-room reinforcement learning and Go-Explore harness for the real Sega Mega Drive *Kid Chameleon* ROM (`KidChameleon-Genesis-v0` over stock `stable-retro`). Zero Rust and zero reuse of prior source-port code.

## Environment and Hardware Baseline

- **Machine.** Apple M5 MacBook Air with 16 GB RAM, macOS arm64, Python 3.14.3, PyTorch 2.16.0.
- **Emulator.** Stock `stable-retro==1.0.2` running Genesis Plus GX with real ROM `kc.md` (SHA-1 `28b904000b2863b6760531807760b571f1a5fc1d`, gitignored).
- **M5 Throughput.** 4,364 FPS on 1 core, 22,807 FPS on 8 cores, 25,175 FPS on 10 cores, `em.set_state` 0.015 ms, `em.get_state` 0.010 ms.
- **Colab status.** 4,838.56 CU available, but all new GPU allocations refused (`precondition failed`) while an unrelated active T4 session remained untouched. Pivoted compute to local M5 CPU and MPS `fp16`.

## Phase 1 - Go-Explore Archive Search (Any% Plethora Warp)

- **BLW1 clear.** Reached exit flag `(3152, 169)` in 21 s and confirmed `object_meta == 0xA0` plus `START` pulse on `0x08` TitleCard.
- **BLW2 secret warp.** Confirmed exact trigger in `kid.asm` (`Current_LevelID == 1`, `Character_Movement == 1`, pixel `(2515, 95)`, `Button_B` held). Triggered autonomously at `gen=50` (70.3 s).
- **Heady Metal boss fight.** Located hit counter at `$FFFFFB72 + $3E` (`0 -> 37` stomps via `colid_kidabove = 0x2C`) and 450-frame death wobble countdown at `+$40`. Added signed `s16` boss coordinates, `heady_y` archive bucketing, and split tight/wide HP-band worker selection.
- **Deathless full-game completion.** `archives/plethora_boss_run5/best_trace.json` completed `BlueLakeWoods1 -> BlueLakeWoods2 -> Plethora -> EndSequence (Game_Mode == 0x30)` in **15,383 frames** (4m 16s, `lives = 3`, `score = 48680`), verified with `.bk2` replay and ending screenshot.

## Phase 2 - Pixel BC / DAgger Pivot

- **30 Hz quantisation failure.** Downsampling the 60 Hz 21-action Go-Explore trace to `frame_skip=2` desynced immediately in BLW1.
- **Causal confusion.** Feeding `prev_action` into the hybrid pixel CNN-GRU stalled crouching on a `[P]` block at `x=1210` despite `96.7%` open-loop accuracy. Removing `prev_action` and adding GRU burn-in cut loss from `0.1280` to `0.0539` (`99.1%` accuracy) and lifted closed-loop BLW1 reach to `x=1936`.
- **Multi-modal oscillation.** Pixel DAgger rounds 1-4 (`campaigns/anypct_dagger_v1`) oscillated (`1936 -> 1088 -> 3216 -> 2552`) over random-burst 21-action traces. Pivoted to ego-centric structured 68k WRAM state (`src/struct_obs.py`, 439 floats) with ResMLP-GRU (`src/struct_model.py`).

## Phase 3 - Structured-State ResMLP-GRU PPO and Root-Cause Fixes

- **Grounded B rising-edge release.** Holding `B` across steps blocks Mega Drive re-jumping (`Ctrl_1_Pressed` requires a `0 -> 1` edge). Adding a legal 1-frame grounded `B` release (preserving airborne variable jumps and crawling `DOWN+B` warp) doubled BLW1 reach and pushed pure on-policy zero-demo PPO (`checkpoints/ppo_blw1_v3/best.pt`, 578k params, `frame_skip=3`) to **100% clean win rate** and **50% at 10% sticky-action jitter** in 7.5 min.
- **Decoupled critic fix.** Sharing the ResMLP-GRU trunk caused value-loss gradients during `--critic-warmup` to corrupt BC actor weights (`kl: 0.077 -> 4.003`). Rebuilt `StructKidPolicy` (`938,473` params) with strictly independent actor and critic trunks and hidden states (`(2, B, 128)`), verified at `0.0` actor weight drift during critic-only AdamW steps.
- **Signed boss coordinates and HWM shaping.** Fixed `u16 -> s16` wrap in `read_heady_pos` and enemy scanner (Heady Metal enters at `y = -28`, previously wrapped to `65508`) and removed non-potential per-frame standing rewards that induced warp-block loitering.
- **Action-space parity discovery.** Quantising the 60 Hz 21-action trace into 12 PPO actions desynced open-loop replay by `x=2296` in BLW1, explaining prior structured BC drift.
- **BLW2 two-tier telepad topology.** Discovered that BLW2 requires dropping into the lower cave (`y=575`), riding the 90-frame telepad at `(2522, 575)` (`telepad_timer: 90 -> 0`) up to `(445, 130)`, crossing the upper sky path and 5 `[P]` blocks, then firing `DOWN+B` at `(2515, 95)`.

## Phase 4 - Native (fs=2, 12-Action) Structured DAgger Full-Game Completion

- **Bit-exact MDP parity.** Built `src/native_mdp.py` and `src/native_dagger.py` so Go-Explore teacher search, recovery rollouts, dataset extraction, and closed-loop neural evaluation execute the identical `step_native` (`frame_skip=2` / 30 Hz, 12 actions) interface.
- **Native teacher trace.** Solved the entire game deathless in **4,095 native steps** (`BLW1` 11.9 s, `BLW2` Plethora warp 132.1 s, `Plethora` Heady Metal 108.4 s -> `EndSequence 0x30`, `lives = 4`).
- **Unified closed-loop full-game win.** `checkpoints/native_dagger_v3/best.pt` (`938,473` params) held **12/12 rounds** of 100% full-game clean completion across `BlueLakeWoods1 -> BlueLakeWoods2 -> telepad -> 1px Plethora warp -> Heady Metal (37 stomps) -> EndSequence (0x30)`.
- **Independent `.bk2` verification (`scripts/final_verify.py`).** Continuous rollout from fresh `BlueLakeWoods1` reached `Game_Mode == 0x30` in **10,988 frames** (3m 03s, `lives = 3`, `score = 44380`, 4,095 neural decisions), saved to `replays/final_neural_win/` with verified keyframes including the wireframe Heady Metal defeat cutscene.
- **Robustness matrix (`metrics_summary.json`).**
  - `full_anypct`: **100%** clean (3/3), **16.7%** under 0-10 frame random startup jitter (1/6), **0%** under 1-10% sticky-action jitter (0/6).
  - `blw1`: **100%** clean (3/3), **100%** startup jitter (6/6), **66.7%** at 1%, 5%, and 10% sticky-action jitter (4/6 each).
  - `blw2_warp`: **100%** clean (3/3), **16.7%** startup jitter (1/6), **0%** sticky-action jitter (bottleneck at the 1-pixel `(2515, 95)` warp and narrow `[P]` blocks).
  - `plethora`: **100%** clean (3/3), **33.3%** startup jitter (2/6), **16.7%** at 1% sticky-action jitter (1/6, `min_bhp=0`).

## Phase 5 - Critic Calibration, Main-Route Telepad Fix, and Export

- **Decoupled critic calibration (`src/train_native_ppo.py`, `checkpoints/native_ppo_v2/best.pt`).** Trained the decoupled 410,735-param critic for 122,880 native 30 Hz steps across 12 curriculum states (including the unseen stock `BlueLakeWoods2` start) with zero actor drift (`kl = 0.0000`, `v_loss: 1.729 -> 0.221`, `fullClean = WIN`).
- **Universal telepad-aware Go-Explore (`src/go_explore.py`, `archives/main_route_tp`).** Tracking intra-stage teleports (`abs(dx) + abs(dy) > 260`) unblocked Blue Lake Woods 2's normal route, clearing `0x00` (15.4 s) and `0x01` (60.7 s) into Stage 3 (`0x02`, Highwater Pass 1, acquiring Juggernaut helmet `hlm=7`).
- **Clean-room Hugging Face & browser export (`scripts/export_hf.py`).** Exported zero-pickle `model.safetensors` (3.76 MB), packed `policy_fp16.bin` (1.79 MiB), `policy_meta.json`, zero-dependency `inference.js`, `hero.png`, `demo.gif`, and `robustness_chart.png` to `/Users/connorads/git/kid-chameleon-rl-hf`. Verified Node.js FP16 parity across 300 real sequential frames (**100%** argmax match, `8.5e-3` max logit error, `3.0e-3` max value error, `0.63 ms/step`).

## Phase 6 - Model Hill-Climb, 4-Way Race Export, and Blood Lang Evaluation

- **Multi-modal averaging trap.** Mixing multiple random-burst Go-Explore traces from the identical start state (`hill_climb_v1`) raised BC loss to `0.046` and broke clean completion. Switching to a unimodal canonical core per distinct start state (`blw1_start`, `blw2_start`, unseen stock `BlueLakeWoods2`, `plethora_start`) plus off-corridor jitter recovery clips (`scripts/hill_climb_model.py`, `checkpoints/hill_climb_v2/best.pt`) dropped loss to `0.0096` (`99.6%` accuracy).
- **Verified hill-climb gains (`checkpoints/hill_climb_v2_cal/best.pt`, zero-drift critic warmup `v_loss=0.558`).**
  - Unseen stock `BlueLakeWoods2` spawn: **0% -> 100% (3/3)** clean, **33.3% (2/6)** at 2% sticky jitter.
  - Full Any% startup jitter (0-10 frames): **16.7% (1/6) -> 33.3% (2/6)** (2x baseline).
  - BLW2 1-pixel warp startup jitter: **16.7% (1/6) -> 33.3% (2/6)**, plus **16.7% (1/6)** at 2% sticky jitter.
  - Full Any% clean: held **100% (3/3)** deathless (`10,988` frames, 3 lives left, `Game_Mode == 0x30`).
- **4-Way Parallel Race export (`scripts/export_race_pack.py`).** Exported four real closed-loop lanes (`clean`, `start_jitter +7f`, `sticky_1pct`, `stock_blw2`) with raw 439-float WRAM observations and synced WebP frames to `kid-chameleon-web`.
- **Blood Lang 0.0.19 prototype (`blood/src/kc.blood`).** Implemented the full 938,473-parameter ResMLP-GRU Actor-Critic with `std.simd.f32x4` 2x-unrolled dot products and 68k WRAM helpers (`blood test` 1/1, `blood lint` 0 findings).
- **Idle interleaved M5 benchmark (1,100 real Genesis Plus GX steps, exact `checksum=4225` across all three engines).**
  - PyTorch CPU (Apple Accelerate BLAS `f32`): **102.4 us/step**
  - Blood 0.0.19 SIMD (`f32x4`, `allocs=0`, `copies=0`): **116.4 us/step** (5.87x faster than Node V8, 1.14x of BLAS)
  - Node.js V8 (`inference.js`, FP16): **683.4 us/step**
  - WASM check (`blood build kc --target wasm32-unknown-unknown --emit cdylib`): compiled IR/objects cleanly and stopped only at missing `wasm-ld` (`brew install lld`).


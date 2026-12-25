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

## Phase 7 - Blood `cdylib` Engine (`libkc.dylib`) and SIL-DAPG Hardening

- **Architecture decision (design fork).** Compared standalone Blood libretro workers, Blood `cdylib` inside `stable-retro`, pure Python plus Blood WASM, and Blood multi-stage Go-Explore. Adopted **Blood `cdylib` (`blood/src/kc.blood` -> `libkc.dylib`) plus fixed RL** because `stable-retro` already handles libretro globals and `.bk2` recording while Blood eliminates Python WRAM extraction and single-stream inference overhead across both training workers and parallel eval.
- **Blood `cdylib` parity and speed (`src/blood_kernel.py`).** Ported the complete 439-float 68k WRAM extractor (`kc_extract_obs`) and stateless zero-allocation 938k SIMD forward pass (`kc_forward_f32`, `kc_step_ram_f32`) into `blood/src/kc.blood` (`blood test` 1/1, `blood lint` 0 findings). Verified across 320 live Genesis Plus GX frames (`max_obs_err = 0.00e+00`, `max_logit_err = 1.42e-05`, `320/320` argmax match, `trap = 0`) at **104.8 us/step** vs **298.3 us/step** in Python+PyTorch (**2.85x faster**).
- **26-seed parallel Blood eval (`src/blood_eval.py`).** Cut closed-loop multi-seed evaluation from **136 s** to **9.13 s** (**14.9x faster**).
- **M5 backward benchmark.** 4-epoch GRU PPO backward (`B=8, T=256`) ran **2.16x faster on M5 CPU** (`183.1 ms`, `11,187 sps`) than MPS (`395.7 ms`, `5,176 sps`).
- **RL diagnosis and SIL-DAPG breakthrough (`src/train_blood_sil_ppo.py`).** Pure on-policy PPO (`src/train_blood_ppo.py`) unlearned the 1-pixel warp corridor by update 30 because negative advantages on failing sticky rollouts and `T_anc=1.5` pulled logits off-corridor. Switching to **Blood-powered Self-Imitation + Demo-Anchored PPO (`checkpoints/blood_sil_v1/best.pt`)** — harvesting verified noisy-win recoveries across 8 `libkc.dylib` workers while anchoring on the canonical clean core and ratcheting on the 9-second 26-seed Blood eval — pushed:
  - Full Any% startup jitter (0-10 frames): **33.3% -> 100.0% (6/6)** (6x original baseline).
  - Full Any% 1% sticky jitter: **0% -> 16.7% (1/6)** (first full-game closed-loop win under live sticky drops).
  - BLW1 10% sticky jitter: **16.7% -> 83.3% (5/6)**.
  - Full Any% clean: **100.0% (3/3)** deathless in **10,966 frames** (182.8 s, 3 lives left, `Game_Mode == 0x30`), plus **100.0% (3/3)** unseen stock `BlueLakeWoods2`.

## Phase 8 - Failure Microscope, 451-Dim Ablation, and WRAM BFS Flow-Field

- **Failure microscope (`blood_sil_v1/best.pt`).** Confirmed two concrete bottlenecks: Plethora fires a `0x33 -> 0x33` self-transition 1 step before `EndSequence` (previously discarding noisy Plethora wins in `_sil_harvest_worker`), and 7 of 8 BLW2 sticky deaths fell into the lower-cave pit at `x=620-1220`.
- **Glitch-masked SIL-DAPG (`src/train_blood_sil_ppo.py`).** Fixed the `0x33 -> 0x33` guard, added `blw1_late` and `blw2_cave_entry` warmed-`hx` curriculum states, and masked forced sticky-drop frames (`valid=0`) during actor updates. Training stability jumped to **7/8 rounds** holding both `clean=WIN` and `stockBLW2=WIN` simultaneously, while `checkpoints/blood_sil_v1/best.pt` remained the highest held-out composite (`1958.33`).
- **451-dim obs v2 ablation (rejected by gate).** Added 12 reactive features (sub-tile `(x%16, y%16)`, `b_held`, `just_damaged`, explicit Heady Metal kinematics/death timer, fine `(2515, 95)` warp error) to both Python and Blood (`0.00e+00` max obs error, `240/240` argmax match). Glitch-masked SIL loss dropped from `0.31` to `0.180`, but warm-starting `LayerNorm(451)` shifted pre-trained channel statistics and dropped baseline `stock_blw2_clean` (`composite=1333.3` vs `1958.3`). Pruned the 451-dim branch to keep one clean 439-dim schema across Blood, PyTorch, Hugging Face, and the browser.
- **68k WRAM `Level_Layout` BFS flow-field (`src/go_explore.py`).** Replaced greedy Manhattan distance on `main_route` with a Dijkstra/BFS tile distance grid computed directly from `$FFFFA652` plus balanced vertical-tower action weights. Unblocked the `0x02 Highwater Pass 1` right-wall switchback trap (`(840, 1366) -> (66, 1099)` with Iron Knight `hlm=6`). Further vertical wall-climbing on `0x02` requires adding `UP+LEFT` and `UP+RIGHT` to the Go-Explore action table for Iron Knight.

## Phase 9 - Iron Knight Wall-Climb Discovery, 7-Stage Act 1 Chain, and Rewind-DAgger Stopping Boundary

- **Iron Knight (`hlm=6`) exact climb mechanic.** Live Genesis Plus GX button probes proved Iron Knight engages `movement == 4` and climbs vertical chimneys specifically via rising-edge `C` taps while holding `UP+LEFT` or `UP+RIGHT` (`UP+LEFT+C` / `UP+RIGHT+C`, added at indices 26-27 in `src/actions.py` while keeping `START = 21` backward-compatible).
- **Verified 7-stage continuous Act 1 run (`archives/main_route_act1_v4/stage_04/level_0x4A_trace.json`).** Adding legal rapid-tap climb bursts plus the WRAM BFS flow-field cleared six consecutive stages in one continuous bit-exact replay from fresh `BlueLakeWoods1` (`22,895` frames, `3` lives, `score = 18,830`, zero savestate stitching): `0x00` Blue Lake Woods 1 -> `0x01` Blue Lake Woods 2 -> `0x02` Highwater Pass 1 (`62.2 s`) -> `0x03` Highwater Pass 2 (`103.3 s`) -> `0x04` Under Skull Mountain 1 (`129.3 s`) -> `0x05` Under Skull Mountain 2 -> `0x4A` Elsewhere (`4.9 s`).
- **Rewind-Teacher Sticky-Recovery DAgger (`src/train_rewind_dagger.py`).** Rewinding 84 native steps (~2.8 s, clearing the 45-60 step fatal fall animation) solved **14** verified off-corridor sticky-drop recoveries across BLW1, BLW2 (`x=1117`, `x=1928`, `x=2541`), and Plethora (`x=97`, `x=156`, `x=290`, `x=382`). Training on random-burst teacher clips raised KL (`1.3-2.1`) and stopped cleanly at diminishing returns after 3 rounds without beating `checkpoints/blood_sil_v1/best.pt` (`composite = 1958.33`).

## Phase 10 - Zero-Demo Natural Multi-Stage, Multi-Helmet Pure PPO Generalist

- **Native 68k WRAM stage and helmet loaders (`scripts/build_multistage_pool.py`).** Located the Scoreboard-to-TitleCard level loader (`Current_LevelID $FFFFFC44`, `Player_1_LevelID $FFFFFC5A`) and native `Kid_Transform` (`Current_Helmet_Available $FFFFFBD0`, `Check_Helmet_Change $FFFFFBCF`) in `kid.asm`. Built a verified 22-stage pool across 10 biomes (16 connected training stages plus 6 strictly held-out unseen evaluation stages) and verified native `9/9` helmet transforms (`0=The Kid` through `9=Micromax`) with authentic hitboxes, sprites, HP, and special abilities.
- **Pure local 455-float WRAM schema and 16-action controller (`src/natural_obs.py`, `src/natural_env.py`).** Added explicit wall-climb (`movement == 4`), sub-tile phase, underfoot surface (`$FFFFFA0A` rubber/ice), live WRAM `Level_Layout` telepad-seeded local corridor compass `(flow_dx, flow_dy)`, separated enemy vs floating-helmet/diamond `GfxObject` channels (`meta & 0xFF`), and 16 Mega Drive actions with legal rising-edge `B` and `C` taps.
- **Root-cause ablations (`natural_ppo_v1 -> v3 -> p1 -> p2 -> sil`).**
  - Fixed `Score` staying zero until level end by reading confirmed kills directly from `EnemyStatus_Table ($FFFFF8FE == 0xFFFF)` gated by proximity (`180 px`).
  - Fixed `Level_Layout` collision decoding (`col == 6` is solid terrain, not hazard; only `col == 7` is hazard) and seeded telepads (`blk == 12`) in Dijkstra so multi-room stages route cleanly without wall-phasing.
  - Added 100% zero-demo **Self-Frontier Resets** (replaying PPO's own alive grounded 30%/55%/75%/85% progress states during training, never during eval) and a 2-phase curriculum (`p1` 8 core stages x 5 helmets -> `p2` all 16 stages x all 10 helmets).
- **Verified zero-demo generalist results (`checkpoints/natural_ppo_p2/best.pt`, `947,245` params, `composite = 31.68`).**
  - Strictly unseen held-out stages: **16.7%** clean win (`0x1C Skydragon Castle 2` 100% zero-shot clear), **35.1%** clean BFS, **31.6%** helmet BFS (`0x20 Woods of Despair 2` 98.1% BFS and 13 kills as Juggernaut, `0x11 Whispering Woods 1` 53.4% BFS with 2 organic helmet pickups under 5% sticky noise).
  - Multi-stage / multi-helmet self-play harvest (320 training-split rollouts): **27** authentic start-to-finish wins across `Blue Lake Woods 1` (8 helmets), `Wind City` (6 helmets), `Sinister Sewers` (Skycutter), and `Wind Castles 2` (Iron Knight, Micromax), plus `80%-97.5%` runs on six additional biomes.
  - Zero-demo SIL polish (`checkpoints/natural_ppo_sil`) peaked at **16.0%** rolling win rate and **34%** unseen helmet BFS without surpassing `natural_ppo_p2/best.pt` on deterministic composite (`29.12` vs `31.68`), confirming clean diminishing returns.
- **Blood 0.0.19 SIMD dual-ABI kernel (`blood/src/kc.blood`, `src/blood_kernel.py`).** Added `kc_natural_extract_obs`, `kc_natural_forward_f32`, and `kc_natural_step_ram_f32` alongside the untouched `439/12` Any% exports inside the same 10 KiB L1 scratch buffer (`blood test` 1/1, `blood lint` 0 findings). Verified live parity across 300 Genesis Plus GX steps (`max_obs_err = 0.00e+00`, `max_logit_err = 1.00e-05`, `max_val_err = 3.43e-05`, `300/300` argmax match, `trap = 0`) at **99.9 us/step** vs **195.5 us/step** in Python+PyTorch (**1.96x faster**), and captured the 8-panel Blood showcase in `docs/natural_generalist_showcase.png`.



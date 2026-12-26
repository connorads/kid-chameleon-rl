# Generalist v4 Research Brainstorm and v3 Autopsy

Zero-shot reactive unseen clears stayed at **0/12** in v3 because seven concrete RL defects in `gen_v3_ppo_r2` induced suicidal short-horizon reward hacking, severe gradient variance, physics-regime interference, and recurrent state corruption. Fixing those defects and pairing **MCTS Expert Iteration** on from-scratch bare-Kid WRAM courses with a **64-env, 50M-step decoupled PPG/SimBa/HL-Gauss recipe** is the highest-leverage path from **0/12** to **6+/12 (50%+)** unseen clears.

---

## 1. Root-Cause Autopsy of `gen_v3_ppo_r2`

`gen_v3_ppo_r2` trained for **3.48M steps** across **535 stages** (`35` real train + `500` procedural WRAM), starting from `gen_v3_dagger_r1/best.pt`. Instead of improving reactive control, `TR_DIR` wins collapsed from **15.4% (4/26)** to **0.0%** by update 100 (`0.20M` steps) and peaked at **3.9% (1/26)** at update 1500 (`best.pt`). Unseen reactive BFS oscillated between **14.3%** and **25.4%** with **0/12** clears.

```mermaid
flowchart TD
    R1["Dense BFS Hacking (0.47/tile vs -6 death)"] --> Crash["Suicidal Fast Dives (73-85% Death Rate)"]
    R2["Tiny Batch (8 envs x 256 = 2048 steps)"] --> Var["KL/Clip Spikes (kl=0.075, clip=0.38)"]
    R3["50% Helmet Mixing vs h=0 Eval"] --> Interf["10-Physics Gradient Interference"]
    R4["Overfitted Anchor + Shared Trunk"] --> Overfit["Policy Pinned to Weak BC Basin"]
    R5["SIL Zero-GRU + proc_id Keying Bug"] --> Drift["SIL Loss Climbs 0.55 to 1.66"]
    Crash --> Stall["v3 Plateau (TR_DIR 3.9%, UN_DIR 0/12)"]
    Var --> Stall
    Interf --> Stall
    Overfit --> Stall
    Drift --> Stall
```

### Defect 1. Dense BFS reward hacking makes suicidal dives mathematically optimal

Inspect [generalist_v3_env.py](file:///Users/connorads/git/kid-chameleon-rl/src/generalist_v3_env.py#L533-L597). A true exit-flag clear pays `+55.0` plus up to `+15.0` speed bonus (`+5.5` to `+7.0` after `rew_scale=0.1`). Meanwhile, every tile of progress pays `0.12 * delta_bfs` ([L553](file:///Users/connorads/git/kid-chameleon-rl/src/generalist_v3_env.py#L553)) plus `0.35 * hwm_gain` ([L557](file:///Users/connorads/git/kid-chameleon-rl/src/generalist_v3_env.py#L557)), totalling **+0.47 per BFS tile**.

- **Death is cheaper than 13 tiles.** Dying costs only `-6.0` ([L545](file:///Users/connorads/git/kid-chameleon-rl/src/generalist_v3_env.py#L545)), equal to **12.8 BFS tiles**. Mean `start_bfs` across training stages is **930 tiles** and unseen direct stages range from **147** to **1,217 tiles**.
- **Discounting erases the flag.** Under `gamma = 0.992` ([train_generalist_v3_ppo.py](file:///Users/connorads/git/kid-chameleon-rl/src/train_generalist_v3_ppo.py#L510)), a clear at step 400 has present value `0.992^400 * 65 = 2.6` at spawn. Sprinting blindly into an enemy at step 60 for 40 BFS tiles (`+18.8`) minus death (`-6.0`) yields **+12.8** immediately.
- **Empirical proof from the audit.** In [audit_v3_ppo_r2_best.json](file:///Users/connorads/git/kid-chameleon-rl/docs/audit_v3_ppo_r2_best.json), Kid died at 64.8% BFS on *Hills of the Warrior 2* for **+120.7 return**, more than double a win reward. On unseen *Twilight Ridge*, Kid died in 41 steps for **+14.9 return**. Train death rate jumped from **53.8%** (`dagger_r1`) to **73.1% - 84.6%**.
- **Non-Markovian shaping breaks optimal policy invariance.** Neither `delta_bfs` nor `hwm_gain` follows Ng et al. potential-based shaping (`gamma * Phi(s') - Phi(s)`), and `best_bfs` is hidden from the observation.

### Defect 2. Extreme batch-size starvation across 535 stages

Inspect [train_generalist_v3_ppo.py](file:///Users/connorads/git/kid-chameleon-rl/src/train_generalist_v3_ppo.py#L502-L506) and [L815-L817](file:///Users/connorads/git/kid-chameleon-rl/src/train_generalist_v3_ppo.py#L815-L817). `gen_v3_ppo_r2` used `num_envs=8` and `rollout_steps=256`, yielding **2,048 steps per update** and only **8 sequences (512 steps) per minibatch**.

- **Eight times smaller than Procgen standard.** Cobbe et al. (ICML 2020/2021) use **64 envs x 256 steps = 16,384 steps/update** for Procgen PPO and PPG.
- **First-100-update shock.** Across 535 stages and 10 helmets, 8 workers sample fewer than 15 stage-helmet pairs per update. In [train_log.jsonl](file:///Users/connorads/git/kid-chameleon-rl/checkpoints/gen_v3_ppo_r2/train_log.jsonl#L3-L11), updates 20-100 hit `kl = 0.056 - 0.075` and `clip = 0.28 - 0.38`, repeatedly tripping early-stop (`target_kl * 1.6 = 0.048` at [L894](file:///Users/connorads/git/kid-chameleon-rl/src/train_generalist_v3_ppo.py#L894)) and erasing all 4 initial `TR_DIR` wins before update 100.
- **Compute starvation per stage.** `3.48M` steps across `535` stages averages **6,500 steps (~10 episodes) per stage**, an order of magnitude below Procgen's `25M-200M` regime.
- **Return heteroscedasticity.** Global advantage normalisation ([L815](file:///Users/connorads/git/kid-chameleon-rl/src/train_generalist_v3_ppo.py#L815)) pools 30-tile procedural stages with 1,200-tile marathons inside one 8-env batch, drowning out small-stage learning signals.

### Defect 3. Physics-regime contamination from `random_helmet_prob=0.50`

Inspect [train_generalist_v3_ppo.py](file:///Users/connorads/git/kid-chameleon-rl/src/train_generalist_v3_ppo.py#L530) and [generalist_v3_env.py](file:///Users/connorads/git/kid-chameleon-rl/src/generalist_v3_env.py#L381-L386). Half of all PPO rollouts and **53% (45/85)** of the seed BC/DAgger episodes spawn Kid in one of 9 helmet physics regimes.

- **Evaluation tests bare Kid (`h=0`).** Both `TR_DIR`, `UN_DIR`, `unseen_3life`, and checkpoint selection ([eval_generalist_v3.py](file:///Users/connorads/git/kid-chameleon-rl/src/eval_generalist_v3.py#L258-L267)) evaluate bare Kid (`helmet_id=0`).
- **Conflicting jump and button physics.** Cyclone (`h=2`) flies on mid-air B releases ([L491](file:///Users/connorads/git/kid-chameleon-rl/src/generalist_v3_env.py#L491)), Skycutter flips gravity, Iron Knight wall-climbs, and Micromax shrinks the hitbox. Forcing a 1.3M-parameter shared trunk to learn 10 physics engines before mastering bare Kid destroys `h=0` precision.

### Defect 4. Overfitted weak KL anchor and shared actor-critic trunk

Inspect [train_generalist_v3_ppo.py](file:///Users/connorads/git/kid-chameleon-rl/src/train_generalist_v3_ppo.py#L601-L614), [L867-L880](file:///Users/connorads/git/kid-chameleon-rl/src/train_generalist_v3_ppo.py#L867-L880), and [generalist_v3_model.py](file:///Users/connorads/git/kid-chameleon-rl/src/generalist_v3_model.py#L69-L115).

- **Anchoring to a memorised BC checkpoint.** `gen_v3_ppo_r2` anchored (`kl_start=0.30 -> 0.03`, forward `KL(anchor || pi)` at [L878](file:///Users/connorads/git/kid-chameleon-rl/src/train_generalist_v3_ppo.py#L878)) to `gen_v3_dagger_r1/best.pt`. That checkpoint had already overfit training stages, dropping `UN_DIR` BFS from **20.9%** (`distill_r1`) down to **12.1%** (`dagger_r1`).
- **Tiny entropy bonus.** `ent_start=0.003 -> 0.001` starved exploration while `kl_anc` fought policy updates (`0.42 - 0.65` through update 1700).
- **Shared trunk interference.** `GeneralistV3ConvGRU` forces Actor, Critic, and `aux_prog` through one `Conv -> GRU(320)` trunk. `critic_warmup=12` ([L821-L823](file:///Users/connorads/git/kid-chameleon-rl/src/train_generalist_v3_ppo.py#L821-L823)) freezes the trunk and trains only the 128-unit critic MLP, so unfreezing at update 13 slams critic gradients into the actor's spatial features. Moreover, `aux_prog` regresses global `bfs_progress` ([L861](file:///Users/connorads/git/kid-chameleon-rl/src/train_generalist_v3_ppo.py#L861)), forcing the actor trunk to encode stage-identity features.

### Defect 5. Silent SIL and frontier bugs corrupting GRU memory

Inspect [train_generalist_v3_ppo.py](file:///Users/connorads/git/kid-chameleon-rl/src/train_generalist_v3_ppo.py#L444-L453), [L650-L660](file:///Users/connorads/git/kid-chameleon-rl/src/train_generalist_v3_ppo.py#L650-L660), and [L924-L930](file:///Users/connorads/git/kid-chameleon-rl/src/train_generalist_v3_ppo.py#L924-L930).

- **Zero-init GRU mismatch in SIL.** `WinSILBufferV3.sample_batch()` slices 75% of training chunks from mid-stage or end-stage offsets (`s0 > 0`), yet [L925](file:///Users/connorads/git/kid-chameleon-rl/src/train_generalist_v3_ppo.py#L925) passes `policy.initial_state(...)` (all zeros) into the GRU. Running this every 4 updates caused `sil_loss` to diverge from **0.55** to **1.38 - 1.66**.
- **`seed_sil` stage-ID keying collision.** Seed `.npz` datasets store `m_a[0] = proc_id` (`1, 3, 29...`) rather than `n_real + proc_id`. [L659](file:///Users/connorads/git/kid-chameleon-rl/src/train_generalist_v3_ppo.py#L659) passes `int(m_a[0])` directly into `sil_buf.add_episode`, misfiling `proc_id < 35` episodes as real stages and colliding with real stage IDs `1` and `3`.
- **Mid-stage frontier resets without GRU context.** `frontier_prob=0.20` ([generalist_v3_env.py](file:///Users/connorads/git/kid-chameleon-rl/src/generalist_v3_env.py#L390-L404)) drops Kid mid-stage with a zeroed GRU state, further mismatching recurrent training and full-stage evaluation.

### Defect 6. Observation, BFS field, and action-space traps

Inspect [platformer_bfs.py](file:///Users/connorads/git/kid-chameleon-rl/src/platformer_bfs.py#L28-L76), [generalist_v3_obs.py](file:///Users/connorads/git/kid-chameleon-rl/src/generalist_v3_obs.py#L102-L119), and [L435-L446](file:///Users/connorads/git/kid-chameleon-rl/src/generalist_v3_obs.py#L435-L446).

- **BFS lures bare Kid off impossible cliffs.** `safe_arc` dilates `h_above <= 5` by 4 tiles per lip ([platformer_bfs.py](file:///Users/connorads/git/kid-chameleon-rl/src/platformer_bfs.py#L68-L71)), marking **8-tile bottomless gaps** as `cost=1` jumpable even when bare Kid cannot clear them without full sprint buildup.
- **`SOFT_BLK_COST=4` traps bare Kid against walls.** Treating all soft/breakable blocks as cost 4 lures bare Kid straight into block barriers that require hitting from underneath or wearing a helmet, instead of routing 5 tiles around.
- **Static BFS contradicts moving platforms.** `compute_gravity_bfs_and_void` ignores `Platform_RAM` and Stormy Clouds (`0x0E`). On *The Nightmare Peaks 2* and *Cloud Keep*, `void_mask` paints `ch3 = +0.55` hazard under moving lifts and points `ch4` away from the true moving bridge.
- **Flat 14-action space fragments gradients and omits neutral air control.** `RIGHT`, `RIGHT+A`, `RIGHT+B`, and `RIGHT+A+B` are four unrelated categorical classes (`0, 2, 4, 6`). There is no neutral `NOOP` air-brake for tiny platforms, no `DOWN+B` crouch-jump, and no `B+C` mid-air special.
- **Distance-sorted object slot jitter.** Packing the 10 nearest objects sorted by `dist2` ([generalist_v3_obs.py](file:///Users/connorads/git/kid-chameleon-rl/src/generalist_v3_obs.py#L436)) swaps feature slot indices whenever two enemies cross equidistant radii, injecting discontinuous jumps into `ego_net`.
- **No normalisation inside ConvNet.** `GeneralistV3ConvGRU.conv` ([generalist_v3_model.py](file:///Users/connorads/git/kid-chameleon-rl/src/generalist_v3_model.py#L69-L78)) has zero LayerNorm or feature normalisation, risking activation drift and plasticity loss at multi-million-step scale.

### Defect 7. Donor-patched WRAM pool lacks macro-topology diversity

Inspect [proc_wram_gen.py](file:///Users/connorads/git/kid-chameleon-rl/src/proc_wram_gen.py#L7-L12). All 500 v3 procedural stages are local tile patches on 24 real training donors. They preserve donor macro-layouts, enemy placement distributions, and stage lengths (`median start_bfs = 249`), rather than teaching bare Kid from clean, graduated, from-scratch obstacle topologies.

---

## 2. SOTA 2023-2026 Literature Synthesis for Procedural 2D Platformers

Recent RL generalisation literature converges on six validated principles that map directly onto Kid Chameleon.

| Research Area | Key Papers | Core Mechanism | Direct Transfer to Kid Chameleon v4 |
| --- | --- | --- | --- |
| **Decoupled Actor-Critic** | PPG (Cobbe et al., 2021); IDAAC (Raileanu et al., 2021); Garcin et al. (ICLR 2025) | Separate actor and critic encoders prevent critic value/dynamics features from causing policy overfitting. | Split Conv+GRU trunks completely; remove `aux_prog` from actor; run PPG auxiliary phases (`beta_clone=1.0`). |
| **Scalable RL Backbones** | SimBa (Lee et al., ICLR 2025); SimbaV2 (ICML 2025); BRO (Nauman et al., 2024) | Running obs normalisation, residual highways, and post-residual LayerNorm/hyperspherical norms preserve plasticity. | Upgrade IMPALA ResNet + SimBa residual blocks with LayerNorm; add DeepSets over dynamic objects. |
| **Categorical Value Loss** | "Stop Regressing" HL-Gauss (Farebrother et al., ICML 2024); DreamerV3 symlog (Hafner et al., 2023/2025) | Discretising returns into Gaussian-smoothed histogram bins eliminates MSE gradient spikes and scales cleanly. | Replace clipped Huber critic with 51-bin `HL-Gauss` cross-entropy over symlog returns. |
| **Open-Ended Curricula** | PLR (Jiang et al., 2021); ACCEL (Parker-Holder et al., 2022) | Evolve high-regret levels via mutation rather than sampling static random pools. | Mutate from-scratch bare-Kid WRAM courses by Positive Value Loss (PVL) regret with live solvability gates. |
| **Search Distillation** | ExIt (Anthony et al., 2017); EfficientZero V2 (ICML 2024); UniZero (2025) | Distil System-2 tree-search plans into a fast System-1 policy iteratively, then refine via RL. | Run `neural_tree` MCTS on train + synthetic courses for 300+ clean `h=0` wins; distil then run PPG/PPO. |
| **Data Reg & In-Context RL** | UCB-DrAC (Raileanu et al., 2021); $\text{RL}^2$ & Two-Memory (2023-2025); Q-Chunking (Li et al., ICML 2025) | Symmetry regularisation enforces invariance; persistent memory adapts across lives; macro-chunks aid search. | Add online mirror-KL DrAC loss; persist GRU + death-marker channel across 3 lives; chunk MCTS rollouts. |

---

## 3. Ranked Top-6 Breakthrough Proposals

Each proposal targets a verified bottleneck from Section 1 and requires zero exposure to the 16 held-out unseen stages.

### Rank 1. Bare-Kid MCTS Expert Iteration + From-Scratch Synthetic WRAM + 50M-Step 64-Env Colab PPG

Replace donor-only patches and tiny 8-env local runs with an iterative **System-2-to-System-1** loop scaled to Procgen batch sizes.

- **From-scratch WRAM course generator.** Build a clean synthetic course generator inside 68k WRAM (using a flat blank donor shell) that synthesises 2,000+ bare-Kid (`h=0`) courses across 4 difficulty tiers, from 50-tile pit/enemy sprints to 400-tile crawl-tunnel, vertical-tower, and moving-platform gauntlets.
- **MCTS teacher harvest (`split="train"` only).** Run the `neural_tree` PUCT/MCTS planner strictly on the 26 direct train stages and 300+ synthetic courses under bare Kid (`h=0`) to bank **300-500 clean verified wins**, aiming for **22-26/26** real train stage coverage.
- **Burn-in distillation + 64-env GPU RL.** Distil with exact horizontal mirror augmentation and 16-step GRU burn-in (zero hidden-state mismatch), then run **50M steps of 64-env PPG/PPO** (`16,384` steps/update) on bare Kid (`h=0`) first before any helmet mixing.
- **Expected gain.** **+30% to +45%** unseen direct clears (`0/12 -> 4-6/12` paired with Ranks 2-3).
- **Risk.** Low-Medium. Main bottleneck is CPU Mega Drive emulation throughput on Colab (mitigated by 32-64 vCPU host or multi-process async workers).
- **Implementation effort.** Medium (`3-5` days).

### Rank 2. Hard-Decoupled Actor-Critic (IDAAC/PPG) + SimBa LayerNorm Backbone + HL-Gauss Critic

Eliminate actor-critic gradient interference and unlock clean multi-million-step network scaling.

- **Separate actor and critic trunks.** Give Actor and Critic independent `IMPALA-15` spatial encoders (`32 -> 64 -> 64` channels, 2 residual blocks per stage with 2D LayerNorm), `SimBa` residual-LayerNorm MLPs, and `GRU(384)` cores. Zero critic or `aux_prog` gradients ever enter the actor trunk.
- **Permutation-invariant object encoder.** Replace distance-sorted flat concatenation of the 10 nearest objects ([generalist_v3_obs.py](file:///Users/connorads/git/kid-chameleon-rl/src/generalist_v3_obs.py#L436)) with a lightweight **DeepSets / 2-head Self-Attention** block (`8 -> 64` per object + max/mean pooling) masked by `is_active`.
- **51-bin `HL-Gauss` symlog critic.** Train the critic via categorical cross-entropy over 51 bins spanning symlog returns `[-3.0, +4.0]` with Gaussian smoothing `sigma = 0.75 * bin_width` (Farebrother et al., ICML 2024).
- **PPG auxiliary phase.** Every 32 policy updates, run `E_aux = 6` value-and-feature distillation epochs on the 32-rollout buffer with behavioural cloning guard `beta_clone = 1.0`, replacing the broken frozen BC anchor completely.
- **Expected gain.** **+15% to +25%** unseen BFS and **+2 to +3** unseen clears via reduced overfitting and stable long-horizon value estimation.
- **Risk.** Low. Every component is proven on Procgen and Atari; 2x GPU FLOPs are hidden behind CPU rollout time.
- **Implementation effort.** Low-Medium (`1-2` days).

### Rank 3. Strict PBRS Survival-First Reward + BFS/Observation Hygiene + SIL Bug Fixes

Stop paying the agent to sprint suicidally into pits and fix every misleading input signal.

- **Normalised potential-based shaping.** Replace `0.12*delta_bfs + 0.35*hwm_gain` with strict PBRS `r_shape = 1.0 * (gamma * Phi(s') - Phi(s))` where `Phi(s) = -cur_bfs / start_bfs` in `[-1, 0]`. Total shaping over an entire stage sums to at most **+1.0**, independent of stage length.
- **Survival-dominant terminal pay-off.** Set win to **+10.0** (`+2.0` speed bonus), death to **-3.0**, warp-trap to **-3.0**, stall timeout to **-4.0**, and raise `gamma = 0.997` (effective horizon `~333` steps, making a 400-step clear worth **3.0** at spawn versus **-3.0** for dying).
- **Fix BFS cliff and block traps.** Cut `safe_arc` dilation in [platformer_bfs.py](file:///Users/connorads/git/kid-chameleon-rl/src/platformer_bfs.py#L69) from 4 tiles to **2 tiles per lip** (`5`-tile realistic bare-Kid jump); raise `SOFT_BLK_COST` from `4` to **12** for bare Kid; suppress `void_mask` along active `Platform_RAM` corridors; stack the last 2 frames of `ch5` (dynamic platforms/bullets) so motion direction is directly visible on the grid.
- **Fix SIL bugs.** Key SIL by `(is_proc, stage_key)` instead of raw `m_a[0]`, and run a 16-step non-grad GRU burn-in prefix before every mid-episode SIL CE slice. Drop `frontier_prob` to `0.0` during final reactive training.
- **Expected gain.** Cuts unseen death rate from **67%** to **<30%**, adding **+15% to +20%** unseen BFS and unlocking **2-3** easy/medium unseen clears (*Secret Vault*, *Twin Valleys*, *Cloud Keep*, *Lion's Den*).
- **Risk.** Very Low. Every change fixes a mathematically verified bug.
- **Implementation effort.** Low (`1` day).

### Rank 4. Factored MultiDiscrete Action Head (`Horiz x Run x Jump x Aux`)

Eliminate combinatorial gradient fragmentation and restore missing precision controls.

- **Four factor heads (11 logits covering 48 valid combos).**
  1. `horiz in {LEFT, NONE, RIGHT}` (`3` logits) — restores neutral air-brake for tiny ledges.
  2. `run_a in {0, 1}` (`2` logits) — sprint toggle shared across walking and jumping.
  3. `jump_b in {0, 1}` (`2` logits) — jump initiation and variable-height arc hold.
  4. `aux in {NONE, DOWN, UP, SPECIAL_C}` (`4` logits) — adds `DOWN+B` crouch-jump, `B+C` mid-air special, and `UP` climb while making illegal `L+R` and `U+D` impossible.
- **Exact gradient sharing and symmetry.** Updating `jump_b` transfers immediately across standing, walking, and sprinting jumps. Horizontal mirror flips only `LEFT <-> RIGHT` in the `horiz` head.
- **Expected gain.** **+8% to +15%** traversal precision on narrow platforms and crawl tunnels (*Murder Wall Express*, *Twin Valleys*, *Nightmare Peaks 1*) and ~2x faster early RL convergence.
- **Risk.** Low. Breaks v3 checkpoint compatibility, which is desirable since v4 starts from clean bare-Kid MCTS distillation.
- **Implementation effort.** Low (`0.5-1` day).

### Rank 5. 3-Life Episodic Memory (`RL^2`) with Spatial Death-Marker Channel

Exploit Kid Chameleon's authentic 3-life ruleset instead of wiping memory after every death.

- **Persistent GRU across lives 1 -> 2 -> 3.** Train in 3-life meta-episodes where `done_meta` resets `hx` only after life 3 or a stage clear, never between lives 1 and 2.
- **Explicit spatial death-marker channel (`ch6`).** Record `(death_x, death_y)` on each death and paint a persistent Gaussian tile beacon onto spatial channel 6 (`(7, 13, 19)` grid), plus `(life_idx/3, prev_death_dx/200, prev_death_dy/200, has_died)` in ego.
- **Zero single-life regression.** On life 1 (`unseen_direct`), `ch6` is cleanly zero. On lives 2 and 3 (`unseen_3life` and sequential campaign), Kid literally sees where it died 6 tiles ahead and alters jump timing or route.
- **Expected gain.** **+20% to +35%** on authentic 3-life unseen clears (`unseen_3life`) and sequential campaign depth.
- **Risk.** Low-Medium. Explicit `ch6` offloads spatial recall from the GRU, avoiding fragile 400-step BPTT credit assignment.
- **Implementation effort.** Low-Medium (`1-2` days).

### Rank 6. ACCEL Evolutionary WRAM Curriculum + Online Mirror-DrAC Regularisation

Replace static donor-patched pools with an adversarial frontier curriculum and symmetry-enforced PPO updates.

- **ACCEL mutation loop.** Maintain a high-regret buffer scored by **Positive Value Loss** (`mean(max(0, GAE))`), not raw `|delta|`. Every 20 updates, mutate top-regret synthetic courses (widening gaps, adding spikes, lowering ceilings to 1-tile crawls, injecting enemy patrols or moving platforms), gated by BFS solvability and an 8-frame live emulator check.
- **Online Mirror-DrAC inside PPO.** On every non-Murder-Wall minibatch, add `0.10 * KL(stopgrad(pi(s)) || mirror(pi(mirror(s))))` and `0.10 * KL_hl_gauss(V(s), V(mirror(s)))`. This doubles effective level diversity on every single gradient step.
- **Macro-action chunking in teacher search only.** Use `k=2..3` action chunks inside `neural_tree` MCTS to clear 6-tile running gaps efficiently, while keeping the distilled reactive policy at crisp `frame_skip=4`.
- **Expected gain.** **+10% to +20%** zero-shot transfer on hard unseen stages (*Murder Wall Express*, *Nightmare Peaks 1/2*, *The Final Marathon*).
- **Risk.** Medium. Mutators must enforce strict solvability gates so impossible traps do not monopolise high-regret replay.
- **Implementation effort.** Medium (`2-3` days).

### Breakthrough Summary Matrix

| Rank | Breakthrough | Primary Target Metric | Expected Gain | Risk | Effort |
| --- | --- | --- | --- | --- | --- |
| **1** | MCTS ExIt + From-Scratch WRAM + 64-Env 50M PPG | Unseen Direct Win (`UN_DIR`) | **+30% to +45%** | Low-Med | 3-5 days |
| **2** | Decoupled IDAAC/PPG + SimBa LN + HL-Gauss Critic | Unseen Direct Win & BFS | **+15% to +25%** | Low | 1-2 days |
| **3** | PBRS Survival Reward + BFS Hygiene + SIL Fixes | Survival & Unseen Easy/Med Wins | **+15% to +20%** | Very Low | 1 day |
| **4** | Factored MultiDiscrete Action Head (`3x2x2x4`) | Precision & Sample Efficiency | **+8% to +15%** | Low | 0.5-1 day |
| **5** | 3-Life `RL^2` Memory + Spatial Death-Marker `ch6` | Unseen 3-Life & Campaign Wins | **+20% to +35%** (3-life) | Low-Med | 1-2 days |
| **6** | ACCEL WRAM Evolution + Online Mirror-DrAC | Hard Unseen Transfer | **+10% to +20%** | Medium | 2-3 days |

---

## 4. Recommended v4 Colab GPU Training Recipe

This recipe targets **6+/12 (50%+)** pure zero-shot single-life unseen clears (`UN_DIR`) and **8+/12 (67%+)** 3-life unseen clears (`unseen_3life`) without touching any of the 16 held-out unseen stages during generation, search, training, or checkpoint selection.

```mermaid
flowchart LR
    S0["Stage 0: 2000 Synthetic h=0 WRAM Courses + MCTS ExIt (300-500 Wins)"] --> S1["Stage 1: Decoupled Actor BC + DAgger (GRU Burn-In + Mirror)"]
    S1 --> S2["Stage 2: 50M-Step Bare-Kid PPG (64 Envs, HL-Gauss, ACCEL, DrAC)"]
    S2 --> S3["Stage 3: 15M-Step 3-Life RL^2 + Death-Marker ch6"]
    S3 --> S4["Stage 4 (Optional): 10M-Step Helmet FiLM Adapter (h=0 Frozen)"]
    S4 --> Eval["Locked 51-Stage Audit (Zero Unseen Leakage)"]
```

### Compute and throughput budget

- **Target hardware.** One NVIDIA L4 or A100 GPU paired with **32-64 CPU cores** (Colab Pro+ High-RAM or equivalent Linux VM). At `~80-110` sps per retro worker, 64 parallel workers deliver **5,000 - 7,000 sps**, completing **50M steps in ~2.0 to 2.8 hours**.
- **Environment split.** `split="train"` (`26` direct + `9` gated real stages) + `2,000` from-scratch synthetic bare-Kid WRAM courses evolving via ACCEL.

### Exact v4 architecture (`GeneralistV4Decoupled`)

- **Input tensor.** `(8, 13, 19)` spatial grid (`ch0..ch4` fixed tiles/BFS, `ch5` dynamic platforms/bullets at `t`, `ch6` dynamic platforms/bullets at `t-1`, `ch7` persistent 3-life death marker) + `54` base ego scalars (running-normalised) + `10 x 8` active dynamic object set.
- **Hard-decoupled encoders (~3.8M total params).** Independent Actor and Critic trunks. Each contains:
  - Spatial IMPALA-ResNet (`8 -> 32 -> 64 -> 64`, 2 residual blocks per stage with 2D LayerNorm, `SiLU`) -> `Linear(1280, 256) + LN`.
  - Dynamic object DeepSets encoder (`8 -> 64 -> 64`, masked max+mean pool -> `128`).
  - SimBa Ego MLP (`54 -> 128`, 2 post-LN residual blocks).
  - Recurrent core `GRU(512, 384) -> LN(384)` with exact per-step `done_meta` boundary masking.
- **Heads.**
  - Actor: `384 -> 128 (SiLU)` -> 4 factored heads `horiz(3), run_a(2), jump_b(2), aux(4)` (`11` logits total).
  - Critic: `384 -> 256 (LN + SiLU)` -> `51`-bin `HL-Gauss` logits over symlog return range `[-3.0, +4.0]`.

### Exact reward and environment settings

- **Strict PBRS shaping.** `r_shape = 1.0 * (gamma * (-cur_bfs / start_bfs) - (-prev_bfs / start_bfs))` (clipped `[-0.15, +0.15]` per step).
- **Terminal and combat rewards.** Win `+10.0 + 2.0 * speed_frac`; death `-3.0`; warp trap `-3.0`; stall (`180` steps) `-4.0`; proximity-verified enemy kill `+0.25` (capped 8/ep); damage `-0.5`; step penalty `-0.002`. No `rew_scale` needed since returns lie cleanly in `[-4.5, +14.0]`.
- **Episode settings.** `frame_skip=4`, `max_steps=1000`, `sticky_prob=0.02`, `start_jitter_max=8`, `frontier_prob=0.0`, `random_helmet_prob=0.0` through Stage 3.

### Exact PPO / PPG hyperparameters

| Parameter | Value | Rationale |
| --- | --- | --- |
| `num_envs` / `rollout_steps` | `64` / `256` | **16,384 steps/update** (Procgen standard; 8x lower variance than v3). |
| `seq_len` / `minibatches` | `64` / `8` | `256` chunks/update -> `32` chunks (`2,048` steps) per minibatch. |
| `policy_epochs` (`E_pi`) | `2` | Prevents overfitting per rollout while keeping high update throughput. |
| `ppg_aux_every` / `E_aux` | `32` updates / `6` epochs | Runs value + `beta_clone=1.0` distillation on `524k`-step replay buffer. |
| `gamma` / `gae_lambda` | `0.997` / `0.95` | 333-step horizon preserves full credit for 400-800 step stage clears. |
| `lr` / schedule | `3e-4 -> 3e-5` (cosine) | Separate AdamW (`eps=1e-5, wd=1e-4`) for Actor and Critic. |
| `ent_coef` | `0.015 -> 0.004` | Sustains multi-factor exploration across 2,000+ levels without collapse. |
| `clip_eps` / `grad_clip` | `0.20` / `0.50` | Standard PPO trust region; no frozen BC KL anchor after critic warmup. |
| `drac_coef` | `0.10` | Online mirror-KL consistency on every non-Murder-Wall minibatch. |
| `hl_gauss_bins` / `sigma` | `51` / `0.75 * bin_w` | Classification critic eliminates value-MSE spikes across stage lengths. |
| `ex_it_refresh` | Every `15M` steps | Run `neural_tree` MCTS on unsolved `train` stages -> inject into burn-in SIL. |

### Four-stage training curriculum

1. **Stage 0. Clean bare-Kid MCTS ExIt harvest (`~200k` teacher steps).** Run `neural_tree` MCTS on all 26 direct real train stages + 400 synthetic bare-Kid courses (`h=0`). Require `hp > 0` verified true-flag clears only. Target **22+/26** real train stages + **300+** synthetic wins.
2. **Stage 1. Decoupled BC + DAgger pretraining (`3,000` gradient steps, batch `64`, `seq_len=80` with `16`-step burn-in).** Train Actor trunk only with factored cross-entropy (`label_smoothing=0.05`), 50% exact horizontal mirror, and mild ego jitter. Freeze Actor and warm up the independent Critic trunk for `20` rollouts (`327k` steps) via `HL-Gauss` before unfreezing.
3. **Stage 2. 50M-step bare-Kid PPG + ACCEL + DrAC.**
   - `0M - 15M` steps (`proc_prob=0.80` easy/medium synthetic + `0.20` real train): lock in jump arcs, enemy stomping, crawl tunnels, and pit survival.
   - `15M - 35M` steps (`proc_prob=0.65` ACCEL-evolved medium/hard synthetic + `0.35` real train, MCTS ExIt refresh at `15M` and `30M`): master moving platforms, breakable puzzles, vertical climbs, and long gauntlets.
   - `35M - 50M` steps (`proc_prob=0.50` full ACCEL frontier + `0.50` real train, `ent_coef` annealing to `0.004`): sharpen zero-shot reactive transfer. Select `best.pt` strictly on `train_direct` + held-out synthetic validation pool (zero unseen leakage).
4. **Stage 3. 15M-step 3-life `RL^2` fine-tune (`ch7` active).** Switch workers to authentic 3-life episodes with persistent `hx` and spatial death markers. Keep `25%` single-life episodes so life-1 (`unseen_direct`) performance stays intact while `unseen_3life` climbs.
5. **Stage 4 (Optional). 10M-step multi-helmet FiLM adapter.** Freeze the bare-Kid Actor trunk and train lightweight helmet-conditioned FiLM scale/shift layers + action-head LoRA (`rank=16`) on `random_helmet_prob=0.80` so all 9 helmets gain mastery with **0.0%** regression on `h=0`.

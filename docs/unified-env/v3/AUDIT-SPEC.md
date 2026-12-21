# Audit spec (Dec 19, 22:30; updated Dec 20): fixes and experiments after the first adaptive waves

Status (Dec 20, 02:00): **in progress.** Section 0 is the map; section 1 is where the runs stood
on Dec 19; sections 3-6 are the definitions, the work items and their rules. Every work item has
one question, one change, one measure and a rule written before the run.

## 0. Map

**The three sets.** Nothing below is read without knowing which set it is from.

| Set | Scenes | Partners | Used for |
|---|---|---|---|
| train | training scenes | itself, its mirror, the pool (stack2, s11, s12, s13), five scripted styles | learning |
| validation | picking scenes (`SELECT_KEY`) | the partners above plus one validation stranger (`line5r2`, root s5) | every decision: which recipe, which run continues |
| test | test scenes (`EVAL_KEY`) | robots from TEST roots (s2, s6, s14, s15, s21, s22) and the second family | the poster numbers, opened once |

Only the stranger column of the validation table and the test set measure a partner the robot
never met; lanes and the other validation columns measure learning with known partners.

**What is being tested.** One row per group; details in the section named.

| Group | Question | Runs | Section | State (Dec 20, 02:00) |
|---|---|---|---|---|
| Baseline | what does the normal robot score with strangers? | `EV_A1_stackC` | 4.A | done: 7.6% vs 12.5% for `m5_s1` |
| Noise | does exploration noise limit the lanes? | B1 (frozen model) | 4.B | done: no; B2 dropped |
| Leading alone | can leading an easy follower be learned? | `V3_C1_easy_s1` | 4.C | done in the lanes (64%, self fell); deterministic numbers pending |
| Wave 4 | which single change helps the LG recipe? | control `V3_W4_LG`; LGstrain, LGa50, LGa12, Gr0, LGlr1 | 4.K | running |
| Guess head | prediction or just the extra phase? | `V3_W4_LGshuf` | 4.D, 4.K | queued behind a lab preflight |
| Wave 5 | four more single changes | LGe10, LGpool8, LGeasy4, LGb2k | 4.L | queued |
| Lanes | do 32 lanes help? | `V3_W4_LG32_s1` | 4.L | queued |
| Network | is 256,256 too small? | `V3_N512_s40` vs `V3_G1_s30`-`s33` | 4.L | queued |
| Longer training | do rising runs keep rising? | to 80M: AD2c_LG s1/s2, S2i s1/s2, PH s1/s2 | 4.K (run length) | queued or starting |
| Second family | two adaptive robots that never met | `V3_G1_s30`-`s33`, then family B | 4.G | roots training |
| Knowledge | does knowing the room decide who leads? | H0-H3 | 4.H | not started |

**Tools built for it** (each reviewed by an independent monitor before commit): noise flags and
logging (B0, 06f75df), `train_ppo.py` split into modules (J3, 3fe313b), scene key and failure
phases in `cross_eval.py` (E1, 7c48cda), the validation suite `val_suite.py` (E2, 3fba34d; its
wrapper `val_eval.sh` in review), `--guess-shuffle` (D1, 1e05155).

**Where things are written.** This file: questions, rules, results. `docs/unified-env/strangers.json`:
which roots are train and which are test. `docs/unified-env/val_set.json`: the pinned validation
partners. The run ledger and the live plan of every host are kept by the run manager outside the
repo. Naming: `V3_W4_*` and `V3_W5_*` are waves 4 and 5; a trailing `c` in the family name
(`AD2c`, `AD3c`, `AD2cc`) is a continuation of the run with the name before it.

## 1. Where the runs stand (snapshot Dec 19, 22:36)

Read from `outcomes.jsonl`, `eval.json`, `best.json` and the newest checkpoint of every run on
ws2, ws4, ws5, ws6, ws7, ws8, ws10 (`~/agent-workbench/scratch/who-leads/audit/`).

How to read the two tables. The partner columns are **training-lane success (%) over the last 2M
steps**: the policy acts with its exploration noise, all scene kinds mixed (T1, T1e,
empty-short). "left noise" is the exploration noise of the sideways action in the newest
checkpoint. "det. self T1" is the end-of-run deterministic test of the robot with itself on 64
exam scenes (runs cut by `stop_at.sh` have none). "sweep pick" is the checkpoint
`sweep_checkpoints.sh` chose by self-play. Reference, the warm start stackC 24M: det. self T1
60/64, left noise 1.41.

**Finished at 16M**

| Run | Steps (M) | all | self | mirror-self | pool | easy | firm | mild | changer | wrong | left noise | det. self T1 /64 (grip, crash, timeout) | sweep pick |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `V3_ST_noreader_s1` | 16.1 | 41 | 70 | – | 22 | 3 | 49 | 49 | 44 | 3 | 2.01 | – | 1M |
| `V3_ST_noreader_s2` | 16.0 | 45 | 75 | – | 21 | 14 | 48 | 47 | 49 | 4 | 1.75 | – | 1M |
| `V3_ST_reader_s1` | 16.1 | 33 | 51 | – | 16 | 6 | 48 | 42 | 42 | 2 | 1.87 | – | 2M |
| `V3_ST_reader_s2` | 16.0 | 39 | 62 | – | 18 | 7 | 55 | 53 | 55 | 2 | 1.80 | – | 2M |
| `V3_AD_m0_s1` | 16.1 | 39 | 69 | 47 | 29 | 2 | 51 | 44 | 42 | 10 | 1.94 | – | 3M |
| `V3_AD_m0_s2` | 16.0 | 42 | 71 | 48 | 25 | 2 | 56 | 56 | 57 | 11 | 2.01 | – | 1M |
| `V3_AD_m5_s1` | 16.1 | 40 | 64 | 56 | 29 | 4 | 50 | 45 | 48 | 4 | 1.89 | – | 1M |
| `V3_AD_m5_s2` | 16.1 | 38 | 59 | 44 | 31 | 2 | 52 | 45 | 46 | 11 | 1.79 | – | 1M |
| `V3_AD2_L_s1` | 16.0 | 30 | 54 | 36 | 11 | 2 | 52 | 47 | 50 | 1 | 2.10 | 36 (2, 4, 22) | 16M |
| `V3_AD2_L_s2` | 16.0 | 30 | 53 | 28 | 12 | 8 | 55 | 48 | 51 | 1 | 1.99 | 37 (5, 6, 16) | 1M |
| `V3_AD2_G_s1` | 16.0 | 45 | 72 | 58 | 37 | 9 | 56 | 47 | 49 | 5 | 2.26 | 38 (3, 6, 17) | 13M |
| `V3_AD2_G_s2` | 16.0 | 46 | 69 | 64 | 29 | 4 | 67 | 67 | 68 | 3 | 2.37 | 49 (9, 2, 4) | 12M |
| `V3_AD2_LG_s1` | 16.0 | 44 | 70 | 66 | 26 | 0 | 55 | 59 | 58 | 8 | 2.22 | 36 (0, 10, 18) | 14M |
| `V3_AD2_LG_s2` | 16.0 | 52 | 77 | 70 | 39 | 14 | 64 | 57 | 63 | 12 | 2.14 | 51 (4, 1, 8) | 9M |
| `V3_AD2_m5E_s1` | 16.0 | 39 | 58 | 46 | 33 | 6 | 66 | 47 | 57 | 8 | 1.87 | 29 (7, 12, 16) | 1M |
| `V3_AD2_m5E_s2` | 16.0 | 34 | 62 | 41 | 16 | 11 | 55 | 52 | 55 | 3 | 1.87 | 36 (1, 17, 10) | 16M |

**Running toward 50M (snapshot)**

| Run | Steps (M) | all | self | mirror-self | pool | easy | firm | mild | changer | wrong | left noise | det. self T1 /64 (grip, crash, timeout) | sweep pick |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `V3_ADc_m0_s1` | 44.3 | 43 | 60 | 57 | 31 | 1 | 65 | 54 | 54 | 12 | 4.40 | – | – |
| `V3_ADc_m0_s2` | 44.7 | 42 | 67 | 67 | 26 | 0 | 53 | 45 | 52 | 6 | 4.83 | – | – |
| `V3_ADc_m5_s1` | 41.8 | 38 | 55 | 44 | 30 | 9 | 52 | 46 | 46 | 8 | 4.07 | – | – |
| `V3_ADc_m5_s2` | 42.3 | 43 | 62 | 63 | 29 | 3 | 55 | 52 | 52 | 12 | 3.36 | – | – |
| `V3_AD2c_LG_s1` | 34.7 | 50 | 71 | 67 | 38 | 17 | 60 | 55 | 48 | 18 | 3.66 | – | – |
| `V3_AD2c_LG_s2` | 34.8 | 57 | 80 | 75 | 44 | 22 | 70 | 61 | 68 | 17 | 3.51 | – | – |
| `V3_AD3_M1_s1` | 24.4 | 44 | – | 66 | 19 | 7 | 65 | 57 | 64 | 5 | 2.72 | – | – |
| `V3_AD3_M1_s2` | 25.1 | 43 | – | 62 | 24 | 9 | 60 | 54 | 66 | 5 | 2.42 | – | – |
| `V3_AD3_AP_s1` | 22.9 | 40 | 61 | 52 | 30 | 2 | 69 | 50 | 65 | 2 | 2.59 | – | – |
| `V3_AD3_AP_s2` | 20.9 | 35 | 52 | 40 | 32 | 9 | 52 | 46 | 56 | 4 | 2.25 | – | – |
| `V3_AD3_PH_s1` | 17.9 | 39 | 62 | 47 | 38 | 8 | 58 | 52 | 56 | 22 | 1.88 | – | – |
| `V3_AD3_PH_s2` | 17.6 | 37 | 56 | 43 | 35 | 7 | 65 | 47 | 53 | 14 | 2.24 | – | – |
| `V3_AD3_S2i_s1` | 22.9 | 44 | 71 | 49 | 29 | 2 | 62 | 47 | 51 | 15 | 3.63 | – | – |
| `V3_AD3_S2i_s2` | 23.6 | 36 | 73 | 37 | 13 | 7 | 49 | 47 | 52 | 1 | 3.39 | – | – |

Arms: `ST` = normal (pool + scripted, no mirrored self-play); `m0` / `m5` = adaptive base
without / with the 1 s Reader; `L` = + long Reader; `G` = m5 + guess head; `LG` = both;
`m5E` = twice the easy partners; `ADc`, `AD2c` = the 16M models trained on; `M1` = every
self-play trip mirrored; `AP` = adaptive robots added to the pool; `PH` = 8 pool lanes;
`S2i` = started from stack2 with stackC in the pool.

**Queued, not started:** `V3_AD3_E10_s1/s2` (ws6, starts by itself when `V3_ADc_m0` ends, about
22:53), `V3_AD2c_G_s1/s2` (ws5, after `V3_AD2c_LG`), `V3_STc_reader_s1/s2` (ws2, after `M1`),
`V3_AD2c_m5E_s1/s2` (ws10, after `PH`).

**Stopped, collapsed or broken**

| Runs | Steps reached | Last 2M, all partners | What happened |
|---|---|---|---|
| `V3_AD_LG`, `V3_AD_G`, `V3_AD_LG2` (s1, s2) | 1.9-2.4M | 1-2% | guess phase without the hold term; also lost to the account kills on ws6 / ws7 (~16:50) |
| `V3_AD_LGm1` (s1, s2) | 8.0M, 9.2M | 0% | guess collapse |
| `V3_AD_L10G` (s1, s2) | 12.7M, 11.3M | 1%, 0% | guess collapse |
| `V3_AD_LGa50` (s1, s2) | 1.6M, 1.3M | 4%, 0% | guess collapse |
| `V3_AD_L` (s1, s2) | 2.5M, 2.6M | 18%, 24% | healthy; lost to the ws6 account kill, rerun as `V3_AD2_L` |
| first starts of `LGa50`, `LGp`, `LGe6`, `LGs`, `LGi2` (9 runs) | 0.4-0.9M | - | stopped on purpose (4-core slots too slow; fewer parallel runs) |
| `V3_AD_m0_s1c`, `_s2c`, `V3_AD_m5_s1c`, `_s2c` | +11.7M to +13.1M | 37%, 39%, 17%, 30% | normalizer count capped at warm start; replaced by `V3_ADc_*` |

**Checks and tests**

| Id | Result |
|---|---|
| `CHK_L` / `CHK_LG_clone0` / `CHK_LG_clone1` (3M) | all partners 18% / 4% / 25%; det. self T1 20 / 0 / 29 of 64. The hold term fixes the guess collapse |
| `DBG_cont_old` / `_fast` / `_pipe` / `_nocap` | frozen `m5_s1`: 5% / 5% / 6% with the normalizer cap, 42% without. The cap was the fault |
| `EV_v3_mirror1` (normal robots) | self 92.7%; another family on the same side 0.2%; opposite side 0%; a robot with its own mirror 5.3% |
| `EV_v3_scripted1`, `2` (normal robots, 256 trips each) | easy 0-10; firm 43-109; mild 16-93; changer 45-94; wrong 0-7. Reader = no Reader |
| `EV_v3_scripted3` | accidental duplicate, not summarized |
| `EV_easydiag` (`m5_s1`, `m0_s1` 16M, deterministic, 32 per pair) | with easy 0-1/32 (crash 11-14, wander 7-10, not settled 8-13, grip lost 0-1); with firm 13-17/32 (grip lost 13-15) |
| `EV_c6_strangers` (stopped after `m5_s1` 16M) | self 27/32; own mirror 39/64; strangers 56/448 = 12.5% (s21 22/64, s15 14, s14 9, s6 6, s2 3, s21f 2, s22 0); easy 1/64, firm 30/64, mild 23/64, changer 19/64, wrong 1/64 |

### What worked

| # | Result | Numbers |
|---|---|---|
| W1 | Mirrored self-play teaches a robot to carry with its own mirror. | mirror-self 5-16% in the first 1M -> 44-70% at 16M; `M1` 62-66% at 25M. Normal robots: 5.3% |
| W2 | Following a firm leader is learned in the lanes. | firm 31-35% in the first 1M -> 48-67% at 16M (ceiling 72-78%). Deterministic, T1 only, `m5_s1`: 30/64 |
| W3 | The guess head (with the hold term) is the only addition that raised scores. | all partners at 16M: G 45, 46; LG 44, 52; m0/m5 38-42; L 30, 30. Det. self T1: guess arms 36-51, no-guess 29-37 |
| W4 | The LG continuation is still rising, and is the only arm where easy rises. | 44 / 52 at 16M -> 50 / 57 at 35M; easy 0 / 14 -> 17 / 22; pool 26 / 39 -> 38 / 44 |
| W5 | More pool lanes raise pool success, evenly over partners. | `PH` 35-38% at 18M (each partner 27-51%); m5 29-31% at 16M |
| W6 | Tools: 3-4x faster lanes with identical data, planned cuts, lineage gate, guess and normalizer fixes. | `SPEED.md`, `CHK_*`, `DBG_*` |

### What failed

| # | Result | Numbers |
|---|---|---|
| F1 | Leading a follower. | easy 0-14% in every arm at 16M (LG continuation 17-22%); twice the easy lanes: 6-11% |
| F2 | Insisting against a wrong partner. | wrong 1-22% |
| F3 | The Reader. | Reader vs none: ST 33-39 vs 41-45; AD 38-40 vs 39-42. Long Reader: 30, 30, pool 11-12 |
| F4 | Strangers. | 12.5% for the one robot tested, with no baseline to compare |
| F5 | More steps for m0 / m5. | 38-42 at 16M -> 38-43 at 42-45M |
| F6 | Self-play got worse under adaptive training. | det. self T1 60/64 (stackC) -> 29-51/64 at 16M, mostly timeouts (4-22 of 64) |
| F7 | The starting habit still matters. | `S2i`: stackC as practice partner 3-6% (mirrored too), mirror-self 37-49% |

### Problems with how we measure and run

| # | Problem | Numbers |
|---|---|---|
| M1 | Sideways noise runs away and is speeding up. Actions are clipped to +-1. | 1.4 at the start; 1.8-2.4 at 16M; 2.4-3.6 at 25-35M; 3.4-4.8 at 42-45M. Forward 0.1-0.8, turn 0.05-0.17 |
| M2 | Every verdict so far is a training-lane number (noise on). | deterministic numbers exist for 8 runs (with themselves only) and for 1 run with partners |
| M3 | The sweep picks by self-play, which adaptive training lowers. | pick at 3M or earlier in 10 of 16 runs (7 at 1M) |
| M4 | In the lanes, crashes are the largest failure, not grip loss. Not broken out by partner. | crash 22-38% of trips, grip lost 5-18%, timeout 10-28% |
| M5 | No baseline on the test partners, bars without ceilings, test roots already opened at 16M, no second adaptive family. | see items A1, section 3, G |
| M6 | Runs lost to faults a short check finds. | guess collapse 12, normalizer cap 4, slot restarts 9, account kills 2 healthy runs |

### From results to work items

| Result | Reading | Item |
|---|---|---|
| F4, M5 | the 12.5% cannot be read | A1 |
| M1, M2, F5, M4 | the plateau and the crashes may be noise; verdicts need deterministic numbers | B0, B1, B2, E1-E3 |
| F1, F6 | robots learned to give way, not to lead; two robots that give way time out | C1, C2 |
| W3, W4 | is it the prediction or the extra phase? | D1; G and LG are the base for B2 |
| M3 | checkpoint choice | E2 |
| M6 | launch gate | E4 |
| `EV_c6`: grip lost in 199/448 stranger trips at a median of 1.6 s; s2, s6 time out at the goal | the first second and the last metre | F1, F2, I1 |
| W1, F7, W5 | the mirror works for a robot's own habits; partner difficulty differs a lot | ceilings (section 3), G |
| F3, F2 | memory is not the bottleneck; `wrong` mostly teaches fighting | C2 drops `wrong`; the Reader is kept at 1 s, no long Reader |
| START-HERE claim | needs two adaptive robots that never met, then knowledge | G, H |

M1 causing F1, F5 and M4 is a hypothesis; B1 and C1 test it.

## 2. Rules that stay in force (user decisions)

- Test roots (`strangers.json`: s2, s6, s14, s15, s21, s22) are never met in training.
  Scope of the launch check (`lineage.check_training`), intentional: for TEST roots it is
  non-transitive (the own root, plus the root of every practice partner of every run in the
  warm-start chain and of the new run; what a partner itself practised with is not counted). For
  VALIDATION roots (`val_roots`, Dec 20) exposure through partners counts too, transitively: a
  practice partner whose own lineage met or was exposed to a validation root is refused like the
  root (`val_roots_via_partners` names it); every lineage carries its `val_exposure`, also in
  `lineage_index.json`, so the rule holds on hosts without the ancestors.
  Both lists are matched on the seed part (`s53` covers `s53/512,512`).
  One exception (`train_ppo --heldout-self`, branch `crasni/sub-heldout`, T148 plan 9.1): a robot
  of any root, test and validation roots included, may be continued with itself only. It needs
  `--init-from`, whose lineage is resolved, met only its own root and has no practice partner in
  its chain, and whose whole chain reads as plain self-play: no pool, scripted or mirror setting
  in any run's cmd.txt (`lineage.self_play_history`); where an ancestor's cmd.txt is not on the
  host, only a `--heldout-self` lineage.json vouches for the history (fail closed). The run is
  refused with `--pool`, `--pool-lanes`, `--pool-mirror`, `--scripted`, `--scripted-lanes`,
  `--self-mirror`, `--sight-pairs-pool-partner` or `--allow-heldout`, and needs a new or empty
  `--output-dir`, reserved atomically (`heldout_self.claim`) before anything is written; every
  model path of the chain must be its run folder's own (no symlink at the model, checkpoints
  folder, run folder, cmd.txt or lineage.json, no hard-linked model, as `val_suite`'s model check)
  (`lineage.check_self_only`, `train_ppo.check_heldout_self_args`). Its `lineage.json` keeps the root, met only that root, `checked:
  true`, `heldout_self: true`, so `check_training`, `val_suite` and `cross_eval` treat the result
  exactly as the root (a validation root stays a validation stranger, a test root stays refused).
- Every adaptive run uses `--self-mirror` and `--pool-mirror`. At most 2 seeds per arm at a time.
- Adaptive arms train to about 50M. Runs are not stopped midway unless failure is near certain;
  a planned cut with `stop_at.sh` is fine.
- The stranger test is run only on robots that first reach a decent level with ordinary partners.
- No assigned roles, no firmness input, no leading-level output (Dec 17). Item I1 touches this and
  needs a decision.
- Lab cap: 32 cores and 100 GB per host for the whole account; `nice 19` + `taskset` always.
- After coding, the change goes to the Codex monitor for review. Lab paths stay out of the repo.

## 3. Definitions

**Deterministic.** The policy acts with its mean action (`deterministic=True`), as `cross_eval.py`
does today. Training-lane numbers are never used for a verdict.

**Phase of a failed trip** (from fields the trip rows already have):

| Phase | Rule |
|---|---|
| launch | ended by `detach`, `drop` or `collision` at `time <= 4.0` s |
| pass | any other failure with `entered_goal == false` |
| settle | failure with `entered_goal == true` |

**Validation suite** (for every decision before the final test). One robot under test (`--focus`), T1,
32 trips per ordered pair, both seats, deterministic, scenes from the picking key (`SELECT_KEY`,
never the test scenes):

- itself, and itself through the mirror (`mirror:`)
- scripted `easy`, `firm`, `mild`, `changer`, `wrong`
- its pool robots (stack2, s11, s12, s13)
- one validation stranger: `line5r2` = `V3_A_line5_s1_r2` at `model_6000000_steps` (root s5: a train root
  that is in no pool; the 25M `line5r` has no `cmd.txt`, so `cross_eval.py` cannot load it). The
  same file for every robot. It always counts in the summary; its own ceiling on the validation scenes is
  shown next to the stranger rate.

Reported per partner: success, and failures by phase. One summary number: the mean success over
partner groups (mirror-self, scripted without `wrong`, pool, validation stranger).

**Ceilings.** A bar is a share of what the partner allows, not an absolute number:

| Partner | Ceiling |
|---|---|
| scripted firm, mild, changer | scripted firm + scripted easy on the same scenes (Dec 19: 23-25/32) |
| scripted easy | the same number (a firm leader with a perfect follower) |
| a learned robot | that robot with itself on the same scenes |

Test strangers whose own ceiling is below 50% (s14: 29/64; `s21f`: never saw a post) are reported
separately and left out of stranger means. (This is for the final test; the validation stranger is one
fixed robot and always counts.)

**Test roots are opened once**, at Gate 3, for the recipe chosen on the validation suite.

## 4. Work items

Priority: P0 = tonight, no code. P1 = decides the recipe. P2 = builds on the recipe.
P3 = the research claim. Each training arm: 2 seeds, warm start stackC 24M, the `m5` lane mix,
unless stated.

### A. Baseline (P0, no code)

**A1. Normal robot against the test partners.**
- Question: what does the warm-start robot score where `m5_s1` scored 12.5%?
- Run: `cross_eval.py --focus stackC` with the exact partners, scenes and n = 32 of
  `EV_c6_strangers` (7 test-root robots, own mirror, 5 scripted styles).
- Measure: success per partner and failures by phase.
- Use: the "before" number for every adaptive arm. Without it no stranger number can be read.

### B. Sideways noise (P1)

**B0. Code.** In `train_ppo.py`:
- log the noise of each action in `progress.csv`: `train/std_forward`, `train/std_left`,
  `train/std_turn`;
- `--std-set F,L,T`: set the three noise levels at warm start;
- `--std-max S`: the noise of every action is held at or below S whenever the policy acts in
  the lanes (after the PPO update and after the guess phase).
The mean action, and so every deterministic result, is unchanged by both flags. Test: a frozen
model gives the same deterministic trips with and without them.

**B1. Does the noise explain the training-lane numbers? (frozen model, no learning)**
- Run: `m5_s1` 16M, `--lr 0`, 300k steps in its own training lanes, three settings:
  as trained; `--std-set 0.15,0.3,0.08`; `--std-set 0.05,0.05,0.05`.
- Measure: success per partner group; grip loss in the first 4 s.
- Also, offline on 32 deterministic trips with itself: the share of decisions where the mean
  sideways action is beyond +-1.
- Rule: if success with itself rises from about 66% to 80% or more with less noise, the board
  curves are noise-limited and B2 is the main recipe change.

- Result (Dec 19, lab, code 06f75df): success with itself 65% as trained, 66% with
  `--std-set 0.15,0.3,0.08`, 71% with `0.05,0.05,0.05`; all partners 42 / 42 / 43%. The rule is
  not met: the noise is not what limits the lanes. B2 is dropped from the launch order.
- Found on the way (`EV_sat_m5`): the mean action is beyond +-1 in about 80% of decisions (left)
  and 65-73% (forward), from the first decision, in stackC as well. In trips lost early the wrist
  force peaks at 22.3-22.7 N at 0.6-0.8 s (14-16 N otherwise) and forward saturation in the first
  2 s is 20-44 points higher. This is a correlation, not yet a cause; see item K.

**B2. Does training with bounded noise learn more? (dropped, see B1 result)**
- Arms (base G: `--reader 5 --guess-coef 0.5 --guess-clone 1.0`, 50M):
  `G` (control, already queued as `V3_AD2c_G`), `G_cap` (`--std-max 0.5`),
  `G_ent0` (`--ent-coef 0`, `--std-set 0.2,0.4,0.1`).
- Measure: validation suite at 16M, 30M, 50M.
- Rule: an arm wins if both its seeds beat both control seeds on the validation summary at 50M;
  otherwise report "no clear difference".
- Queue change (needs a decision): `V3_AD3_E10` (entropy 0.01) pushes the noise three times
  harder; replace it with `G_cap`.

### C. Leading (P1)

**C1. Can leading a follower be learned at all?**
- Run: from stackC, all 16 lanes scripted, `easy` only, 10M; one seed as is, one seed with
  `--std-max 0.5`.
- Measure: deterministic success with `easy` on validation scenes every 2M; failures by phase.
- Rule: learnable if either run reaches half the ceiling (about 36%). If neither does, look at 16
  replays before any new arm: the fault is then in the task or the follower's rule, not the mix.
- Use: gates H (a sighted robot must lead a blind one).

- Evidence before C1 ran (Dec 20, deterministic, T1, 64 trips, both seats): `V3_AD3_S2i_s2` 50M
  leads `easy` on 31/64 (ceiling 46-50/64); every other robot measured gets 0-3/64, its own seed
  s1 3/64. In the lanes its `easy` success jumped from 15% to 43% between 42.0M and 44.5M and
  nothing else moved sharply. So leading is learnable in the mixed lanes, late and in one seed of
  two. `V3_C1_easy_s1` still runs (10M, all lanes `easy`) to see how fast it comes when nothing
  else is trained.

**C2. Only if C1 passes:** the winning B2 recipe with scripted weights `easy:4,firm:2,mild:1,
changer:1` (no `wrong`: 0-20% success, 12 grip losses in 32, it mostly teaches fighting).
Compare `easy` and `firm` on the validation suite against B2's winner.

### D. What the guess head adds (P1)

**D1. Shuffled-target control.**
- Note: a guess phase with only the hold term is a no-op (its gradient is zero at the policy it
  holds), so `m5` already is that control.
- Code: `--guess-shuffle` in `guess.py`: the targets are permuted across the rows of the rollout
  (same loss, same hold term, same number of steps, no information about the partner).
- Arms: `G_shuffle` at 16M, 2 seeds, compared with `V3_AD2_G` (42, 50) and `V3_AD_m5` (40, 39)
  on the validation suite.
- Rule: shuffle near G -> the gain comes from the extra phase, not from predicting the partner;
  shuffle near m5 -> predicting the partner is what helps. Decides what the poster may claim.

### E. Evaluation and launch gates (P1, code and scripts)

**E1. `cross_eval.py`**: `--key K` (scene key), phase written into every trip row and counted per
pair.
**E2. `val_eval.sh RUN...`**: runs the validation suite on the checkpoints at 5M steps apart and on the
final model, writes `RUN/val.json`. `sweep_checkpoints.sh` picks the best checkpoint by the validation
summary instead of self-play (the ledger already notes that self-play picking favours 1-3M).
- Status (Dec 20, evening): `val_eval.sh` and `val_eval.py` are in review. The `sweep_checkpoints.sh`
  part is **not done** and is deferred to its own change: the sweep still ranks checkpoints by
  self-play on the picking scenes (`best.json`) and then replays the picked and the final model with
  `analyze_run.py` on the test scenes (self-play only, `analysis_best/`, `analysis/`), as does the
  end-of-run `eval.json`. Until that change lands, `best.json` is not a validation pick.
  Self-play on the test scenes is allowed for decisions (Lucas, Dec 20): what the test set holds
  back is the test strangers (test roots), which are never met in training and never used in
  validation; a robot with itself is not a stranger pair. Small caveat: a self-play number on the
  test scenes that was also used to choose is slightly optimistic as a reported result.
**E3. Board**: plots `val.json` and the three noise columns; bars shown as a share of the ceiling.
**E4. `preflight.sh`**, required before any wave of more than 2 runs:
1. frozen check: the warm-start model at `--lr 0` for 200k steps in the wave's lanes must land
   within 5 points of its source's last 2M window, per partner group;
2. canary: every new code path runs 1M steps next to its control on one host; training success
   must not fall below the control's by more than 10 points.
(Dec 19 lost about 20 runs to the guess collapse, the normalizer cap and 4-core slots; both
checks existed only afterwards.)

### F. The first second and the last metre (P2)

**F1. Strain cost in cross-play.** Winning recipe + `--r-strain 0.5 --strain-start 0.6`.
Measure: launch-phase failures with firm, pool robots and the validation stranger. (The Dec 18 verdict
"strain cost does nothing" came from self-play, where grip loss was already 0-3 per 64.)

**F2. Two scripted partners, from the failure data** (`partners.py`, mirror-symmetric, tested like
the others):
- `late`: like `firm`, but stands still (compliance 1) for a drawn 0.5-2.0 s before it starts.
- `parker`: like `firm` toward a spot a drawn 0.15-0.4 m off the goal; on arrival it turns into
  `easy` for the rest of the trip, so the learner has to finish the settling.
Arm: winning recipe + `late:1,parker:1` added to the scripted weights. Measure: launch and settle
failures on the validation suite; trips with s2 and s6 only at Gate 3.

**F3. `offby` replaces `wrong` in training mixes** (`partners.py`; report 8.4 B17 after E6).
`wrong` is hardly winnable: scripted firm with scripted wrong succeeds in 11/64 (17%) on the picking
scenes (key 8, T1, n 32, both seat orders). `offby` is a reasonable firm partner whose goal is off:
like `firm` (post side drawn per trip), toward a spot a drawn 0.3-2.0 m from the goal in a uniformly
drawn direction (clipped 1.5 m inside the walls, as `wrong`), compliance 0.1-0.5 (a little softer
than firm), and like `mild` it gives up (becomes `easy`) after being pulled against its wish for a
drawn 0.5-2.0 s. Its draws come after every other style's, so no other style's draws change. Trip
info: `offset` (after clipping), `offset_drawn`, `compliance`, `give_up_after`, `gave_up_at`. Not in
val_suite's scripted group. Same evaluation: firm with offby 43/64 (67%), firm with easy 51/64 (80%),
firm with firm 18/32. New mixes use `offby` where they had `wrong`; `wrong` stays available.

### G. Two adaptive robots that never met (P2, the headline test)

**G1. Fresh roots.** Four fresh robots with the `V3_SS` order (empty floor 15M, posts and
punishments ramped in, 100M): roots s30-s33. Registered as train roots of family B. This is the
long pole (about 6 h each): start first.

**G2. Family B.** The winning recipe, warm start s30, pool s31-s33 (half mirrored), the same
scripted partners. Family A = the stackC-based arms (root s1; pool s1, s11, s12, s13). The two
families share no robot.

**G3. `EV_AxB`.** A x B, both seats, 128 T1 test scenes, next to normal x normal on the same
scenes (stackC x s30). `lineage.py` must label every A x B pair "strangers".
- Claim it can support: "adaptive strangers succeed X%, normal strangers Y%", with failures by
  phase. This is the sentence in START-HERE; no run so far can produce it, because every
  adaptive robot has root s1 and every test partner is a normal robot.
- Cheaper fallback (needs a decision): B warm-starts from `line5r` with pool s12, s13. The pairs
  are still strangers by the rule, but the families share practice partners; report it as such.

### H. Knowledge decides who leads (P3; replaces the waypoint as the first knowledge test)

Revised Dec 20 night: the full design is `orch/H_informed_design.md` ("who is more informed"
leads). Sight pairs replace `--blind`; the knowledge variable is the obstacle sight range per seat
(0 = blind: no obstacle slots, walls stay). No robot is told its range, its partner's or who knows
more; no role input; team reward unchanged. Every verdict is on strangers.

**H0. Code** (branch `crasni/sub-informed`). `train_ppo.py --sight-pairs A:B@w,...` (`sight.py`,
refused with `--sight-ranges`): per trip a pair drawn by weight, random seat order in self-play
and mirror lanes; a pool or scripted lane's learner gets one value of the pairs, the partner keeps
its own range. Trip records name the informed seat; outcomes rows count trips per pair type.
`cross_eval.py` seat prefix `sight=R:MODEL` (also with `mirror:`, either order; refused for
`script:`): benchmark false; trip rows get both seat ranges, `informed_seat`, useful and opposing
work per seat over the trip and over the 3 s before the bar passes the first post, and
`lead_share`. val_suite refuses `sight=`, val_eval never reuses such a result.
`informed_lead.py` reads the H1 files and each robot's own self-play (habit side per scene,
section 4.4 of the analysis report).

**H1. Matrix, no training** (picking scenes key 8, n 32, both seat orders), for X in
`V3_W4_LG_s1`, `V3_W4_LG_s2`, `V3_W4_LG32_s1`, stackC 24M: with itself and with `mirror:X`,
X(4)+X(4), X(0)+X(4), X(0)+X(0), X(1.5)+X(6); with the strangers (line5r2, g30-g33, n40)
X(4)+S(0) (X must lead), X(0)+S(4) (X must follow), X(4)+S(4). Rule: X "leads when informed" if
with a blind partner its success is at least halfway from floor to ceiling and the informed side
wins >= 70% of disagreeing trips, in both control seeds, both above stackC; "follows when
uninformed" likewise with X blind.

**H2. Training.** `V3_W6_LGinf_s{1,2}`: LG base + `--sight-pairs 4:4@0.4,0:4@0.3,1.5:6@0.3`,
32M. Beats the control if, on the H1 stranger block, "X must lead a blind stranger" success and
informed side wins rise in both seeds above both control seeds (control at its 32M
continuation), while the six-stranger breadth falls by at most one stranger.

**H2b. Blind pool partners** (branch `crasni/sub-h2b`). H1 showed adaptive robots follow a
sighted stranger when blind but fail to lead a blind stranger when they see, and under plain
`--sight-pairs` the learner never practises that: pool partners keep their 4 m. Flag
`--sight-pairs-pool-partner` (needs `--sight-pairs`): in pool lanes the drawn pair and order bit
also set the partner's seat, the other value capped at its trained range (6 becomes 4; 0 and 1.5
as drawn). No extra random draws; with a fixed scene mix and uniform pool sampling, as H2 and
H2b use (`--scenes T1:0.4,T1e:0.4,empty-short:0.2`, no `--ramp-from`, no `--partner-sampling
failure`), the learner's picks are identical trip by trip with the flag off (with failure
sampling or a ramp, outcomes and trip lengths can change later picks). Self-play, mirror and
scripted lanes unchanged. Pool pair types read `L+poolP` (learner L, partner's actual P), e.g.
`4+pool0` = learner informed, partner blind.

**H3. The test.** Sighted A + blind B and blind A + sighted B (strangers), against both sighted
and both blind, 128 test scenes. Measures from `metrics/`: heading authority, yield latency.
Demo (Dec 28): the human sees the post, the robot does not.

### I. Optional, needs a decision

**I1. Giving way as a reflex.** Only if F1 and F2 leave launch failures above 20% with strangers.
Fixed version: the executed action is the policy's action plus a fixed gain times the felt
force (the follower term the scripted partners use); nothing is output or assigned. Variable
version: the policy also outputs its own compliance per decision; this conflicts with the Dec 17
"no leading-level output" decision.

### K. Wave 4: one change each on the LG recipe (launched Dec 20, 00:22)

Why: `LG` (`--reader 5 --reader-long 5` + guess head) is the best recipe so far (deterministic
T1 self 46/47 of 64 at 50M, flat high over the checkpoints). Each arm changes one thing.

Control: `V3_W4_LG_s1/s2`, new, on code 06f75df. The old 16M arms (`V3_ST_*`, `V3_AD_*`,
`V3_AD2_*`) all started under the normalizer cap bug (codes 2326d54, d10a883, 33c1b52), so they
are not a fair control: in the first 1M the old LG had self 38 / 25% and grip loss 39 / 55%,
the new control self 74 / 78% and grip loss 19 / 17% (lanes).

| Arm | Change | Question |
|---|---|---|
| `V3_W4_LGstrain` | `--r-strain 0.5 --strain-start 0.6` | does paying for wrist force cut early grip loss (the saturation finding)? |
| `V3_W4_LGa50` | `--guess-ahead 50` (2 s) | does guessing further ahead help? |
| `V3_W4_LGa12` | `--guess-ahead 12` (0.5 s) | or nearer? |
| `V3_W4_Gr0` | G recipe with `--reader 0` | does the guess head work without the Reader? |
| `V3_W4_LGlr1` | `--lr 1e-4` | does a slower step keep what stackC knows? |

16M each, 2 seeds, same warm start, lanes and pool as the control. Rule: an arm that beats the
control on the validation summary in both seeds continues to 50M together with the control (user, Dec
20); an arm with no clear difference stops at 16M. 16M is a screening length, not a verdict.

Run length (user, Dec 20): 50M is not a cap. A run that still shows a positive trend at its
planned end keeps training in blocks of 30M (earlier runs went to 120M); flat or falling runs
stop. The trend is read from the validation summary at 5M steps once `val_eval.sh` exists; until then
from thirds of the lanes and of the sweep's checkpoint scores. First continuations to 80M:
`V3_AD2c_LG_s1/s2` and `V3_AD3_S2i_s2`.

### L. Wave 5: four more single changes on the LG recipe (user approved Dec 20, 01:50)

Same frame as wave 4: 16M, 2 seeds, code 06f75df, the `V3_W4_LG` command with one change, judged
against `V3_W4_LG_s1/s2` on the validation table (stranger column first), winners continue.

| Arm | Change | Why (evidence) | What would count |
|---|---|---|---|
| `V3_W5_LGe10` | `--ent-coef 0.01` (control 0.003) | `V3_AD3_E10` is 10-15 points above its wave in the lanes from 10M on | above both controls on validation, stranger included; lanes alone do not count (more noise in the lanes) |
| `V3_W5_LGpool8` | `--pool-lanes 8` (control 4; self-play lanes 6 -> 2) | `V3_AD3_PH` s1 and s2 both rising at 50M, PH_s2 learned to lead; pool is the slowest group everywhere | pool and stranger rates above both controls without losing more than the control's seed gap on self |
| `V3_W5_LGeasy4` | `--scripted easy:4,firm:2,mild:1,changer:1` (control `easy:2,firm:2,mild:1,changer:1,wrong:1`) | C1: leading an easy follower is learned in 7M when it is the only partner, but only at 42-44M in the mix; `wrong` succeeds 0-20% | easy above both controls at 16M with firm, pool and self not below them. Two things change in the scripted mix (share of easy, no `wrong`); if it wins, they are separated next |
| `V3_W5_LGb2k` | `--batch-size 2048` (control 8192) | the control makes 5 optimizer steps per 8192 samples (one full batch per epoch); 2048 makes 20 | faster rise at equal robot steps on validation; watch approx_kl and clip fraction in the 1M check |

Also launched outside the waves (one seed each, user decisions Dec 20): `V3_W4_LG32_s1` (32 lanes, shares
kept: pool 8, scripted 12, self 12; 10 optimizer steps per update of 16384 samples) and `V3_N512_s40`
(a normal robot from scratch with `--net 512,512`, controls `V3_G1_s30`-`s33`, then the adaptive stage
on top). `V3_W4_LGshuf_s1/s2` (D1, `--guess-shuffle`, code 1e05155 after a lab preflight) is judged
against the same control. Candidates not launched: `--gamma 0.998` (horizon 20 s instead of 8 s),
a lower learning rate for continuations past 80M (after `V3_W4_LGlr1`), new scripted styles (F2).

### M. T8 clearance repair (T148 plan 9.6, branch `crasni/sub-clear`)

The T8 failure read (T148 6.2) found 38 of 41 failures to be a robot base hitting an obstacle while
passing it at an unchanged 0.42 m/s; successful trips pass just as fast. `--r-clear` cannot be used
there: it treats a box as its bounding circle and ignores walls. `--r-clear-true W` (default 0 = off)
with `--clear-margin M` (default 0.3 m) adds, after every decision,
`-W * sum over (base 0, base 1, bar) of clip((M - d) / M, 0, 1)^2`, where `d` is the signed distance
(negative = overlap depth) from the body's real footprint (base collision box 0.54 x 0.50 at its
pose; the bar: the convex hull of its 1.8 x 0.16 x 0.004 plate's 8 corners projected on the floor,
so pitch and roll count) to the nearest physical static: the four outer walls, interior walls
and every obstacle as its real oriented box or disc (`reward.ClearTrue`, exact for convex shapes).
The other robot and the bar-to-robot distance are not counted; start and goal are not bodies. The
term is never positive, 0 when every body is at least M from everything, at most 3 W per decision.
It is not a potential: it pays to keep the margin and also to spend less time inside it. Why 0.3 m:
the base is 0.50 m wide, so a pair needs a 1.1 m gap to pass at no cost; 0.3 m is 0.7 s at 0.42 m/s,
time to brake or steer; scenes guarantee only 0.10 m at the start and 0.05 m along the checked route,
so the cost is a soft margin, not a rule. Trip records get `clear_true`, `clear_min` and
`trip_reward` (the whole team reward, cost included); outcomes.jsonl rows their per-trip means
(`clear_true_mean`, `clear_min_mean`, `trip_reward_mean`). Flag off: rewards, observations, draws
and trips are unchanged (`tests/test_tidycarry_clear_true.py`). Size at W = 1 (scripted pairs on
T8 / T8e, PPO + REW_LG rewards): about -0.06 to -0.08 per decision, -10 to -30 per trip against a
task reward of about 20-30 for a success; first arm W = 0.05.

### J. Housekeeping

- J1. Ask the lab admins what the monitor measures (four whole-account kills in two days, cause
  unknown).
- J2. After Gate 2: `v3/FINDINGS.md` gets the Dec 19 adaptive results and this audit;
  START-HERE ladder status updated.
- J3. Split `scripts/tidycarry/train_ppo.py` (Dec 19: 1448 lines, 63 flags, a 216-line `main()`)
  into small modules, with no change in behaviour.
  - When (user decision, Dec 19: early, but reliable and correct): started Dec 19 in its own
    worktree, in parallel with the other items. It is merged into `crasni/adaptive` only after
    the proof below and the Codex review, and it is deployed to the lab only after E4 preflight
    exists and passes; a wave launched before that uses the code from before the split.
  - Cut: `reward.py` (`Reward`), `reader.py` (`Reader`), `lanes.py` (`Lane`, `FrozenPartner`,
    `make_vec_env`), `warm.py` (`warm_start_policy`, `warm_start_normalizer`), `noise.py`
    (`--std-set`, `--std-max`); `train_ppo.py` keeps the arguments, their checks and `main()`.
    The command line, `cmd.txt` and the saved files stay the same.
  - Proof, built on the old code first: the old code is repeatable (same command twice, same
    output); then the same seed gives the same `outcomes.jsonl`, the same `progress.csv` apart
    from wall-clock columns, and the same final parameters and normalizer, before and after, for
    every lane type and option (self-play with mirror, pool, scripted, Reader, long Reader,
    guess head, warm start, none); a run folder written by the old code works with the new code
    as warm start, pool partner and in `cross_eval.py`; moved function bodies are textually
    identical; the existing tests pass unedited; Codex review; E4 preflight before deploy.
- J4. Until J3: new behaviour goes into its own small function or file with its own tests, and
  `main()` gets only the wiring (as B0 did). No new logic inside `Lane` or `main()`.

## 5. Order, gates, cost

| Gate | When | Needs | Decides |
|---|---|---|---|
| Gate 0 | tonight | A1; G1 started; code B0, D1, E1-E4 reviewed and deployed to a new code folder | nothing: baseline and tools |
| Gate 1 | Dec 20 morning | E4 preflight passes; B1 | whether B2 is the main recipe change |
| Gate 2 | Dec 20 evening | B2 and D1 at 16M, C1 at 10M, on the validation suite | the recipe for F, family B (G2) and H; what may be said about the guess head |
| Gate 3 | Dec 21 | family B at 50M; F1, F2; `EV_AxB`; test roots opened once | poster numbers |
| Gate 4 | Dec 22-27 | H1 -> H2 -> H3 (H0 written on the split code of J3); I1 only if needed | demo |

Slots: 7 hosts x 2 runs of 15 cores. Wave between Gate 0 and Gate 1: G1 fresh roots (4), B2 (4), C1 (2), D1 (2)
= 12 slots, launched as the current runs end. Evals and frozen checks use the 2 spare cores per
host or ws10.

## 6. Open decisions for Lucas

1. Replace queued `V3_AD3_E10` with `G_cap`? (recommended: yes)
2. Replace queued `V3_AD2c_m5E` with C1? (recommended: yes; twice the easy lanes gave 9-11%)
3. Family B from fresh roots (cleaner, 6 h more) or the `line5r` fallback? (recommended: fresh)
4. Blind-to-the-post as the knowledge test, ahead of the private waypoint? (recommended: yes)
5. I1, if it comes to that: fixed reflex only, or also the variable version?

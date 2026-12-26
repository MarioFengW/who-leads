# rolecarry — hand-over (2026-12-22, 18:30)

For an agent that knows nothing about this project. This page says what the project is, the rules,
where it stands, what is running (currently **nothing**), and what to discuss next. `OPERATIONS.md`
says how to run things. Read both completely before you do anything. Older hand-overs (Dec 20,
Dec 21) are in git history and are superseded by this page.

**Your first task is not to start new work.** Catch up, verify that the workspace and workstations
are idle, report to the user, and discuss section 7 with them.

| Without asking | Only after the user says yes |
|---|---|
| read files, look at logs and `ws-status` | start or stop training, add queue lines |
| diagnosis and replays of existing checkpoints | run fresh key-4 validation or change any rule |
| keep `PROGRESS.md`, `PLAN.md`, `SUMMARY.md` up to date | change code, `crontab` or the keeper scripts |
| | commit, push, delete files, use a GPU |

Older entries in `PLAN.md` and `PROGRESS.md` say "decided by me" or "user approved". "Me" is a
previous agent (earlier Claude or Antigravity), and those approvals were for those sessions/nights
and those runs. They do not carry over to you.

## 1. The project in one page

- **Course project**: NTU Robot Perception and Learning, Fall 2026. Poster and demo on **Dec 28, 2026**.
  The user decides when poster work starts; do not push them toward writing up.
- **Team repo** `MarioFengW/who-leads`. Teammates have their own lines; Lucas (`crasni`) wrote the shared
  simulator. **This line, `rolecarry`, is the user's own** (GitHub name `uuuu9923`).
- **Question**: two robots carry one bar and feel each other only through it. Who decides? Can one
  policy tell from the partner's behaviour whether the partner leads, and take the complementary
  role, again and again as the partner changes?
- **The user's aim, in their words**: 「讓 policy 學會透過 partner behavior 改變，然後調整自己的 role」. It should
  - follow a partner who insists on a direction, even a longer way;
  - lead to the goal when the partner is passive, hesitates or quits;
  - switch roles repeatedly within one episode (e.g. `F>L>F`, `L>F>L`);
  - with an adversarial player: tug briefly to show it knows the goal, never drop the bar, then yield
    and still avoid obstacles;
  - cope with long presses, taps at any frequency, random walking, reverse pulls and steering into
    obstacles, so that people *feel* it cooperates.
- **3D Interactive Demo (built and tested on laptop)**: `src/who_leads/rolecarry/demo3d.py` +
  `scripts/rolecarry/demo3d_app.py`. On a laptop (tested by the user on WSL2; requires `python3-tk`),
  a person places obstacles, picks one end of the bar, and steers with the keyboard (WASD / arrows,
  J/L turn, Space brake) using the locked D5 physics (`c=0.90` released, `c=0.15` + `0.25 m/s²`
  bumpless ramp pressed). Includes 3D MuJoCo camera + 2D minimap, role-head gauge, wrist-force bar,
  and policy selector (default since Dec 25: the final policy `P5H_s79`; `P3S_s72/73`, `S2IB_s52/67`, `S2GB_s60/65`, `S2G_s50`, `B640x4_s27`). Runs at
  3.23 ms/step median (~12x real-time on CPU). The user tested it ("自己覺得還可以") and is awaiting
  teammates' feedback.

### The simulator (TidyCarry, MuJoCo, team spec v3)

Two wheeled robots hold a 1.8 m bar in a 14 x 10 m arena with obstacles. Actions are velocities (forward,
sideways, turn) at 25 Hz, bar speed at most 0.5 m/s, acceleration at most 0.5 m/s². An episode ends as:

| Outcome | Meaning |
|---|---|
| `success` | bar centre within 0.25 m of the goal and speed <= 0.05 m/s for 2 s |
| `detach` | a wrist feels more than 22 N (or 3.8 N·m) for 20 ms: the bar is torn out of the hand |
| `collision` | a hard or long contact with an obstacle or wall |
| `drop` | the bar falls (practically never) |
| `timeout` | 45 s |

Tasks are layouts: `T1`, `T4`, `T8` (used here), `Maze` (never used by this line).

## 2. Rules

They come from the user and hold until the user changes them. `/tmp2/b13902044/rpl/AGENTS.md` (and
repo-root `AGENTS.md`, untracked) has them in Chinese together with the user's way of working.

1. **Language.** Talk to the user in Traditional Chinese, technical terms in English. Everything in the
   repo is in English (a teammate does not read Chinese).
2. **Git.** No commit and no push unless the user asks. Then: only branch `uuuu9923/zsc-carry` to
   `origin`, never force, never another branch, never merge into `main`, never `git stash`.
3. **Independence from Lucas.** Never read `scripts/tidycarry/` or `docs/unified-env/*`, except
   `docs/unified-env/IMPLEMENTATION.md`. Reading the simulator in `src/who_leads/envs/tidycarry/` is fine,
   changing it is not. Do not touch `/tmp2/b13902044/rpl/rpl-bimanual-chunk-commitment/` or `crasni-zsc/`.
4. **No cheating.** The policy (actor) sees only its own robot's view: own pose, own wrist force, bar,
   goal, nearby obstacles. Never the partner's role, action or intent, never a route direction or a
   subgoal. Such information may be used in training only (reward, critic, start states, partners).
   The goal position is allowed.
5. **No overfitting to the evaluation.** Scene sets are numbered by *key*:

   | Key | Status |
   |---|---|
   | 0 | the team's official test set: **sealed, never run it** |
   | 1 | validation / screening: used for Phases 1–4 screening and Scorecard v3 calibration |
   | 2 | **spent** (Stage-1 final gate: `B640x4` 0.848 vs base 0.728) — **do not use again** |
   | 3 | **spent** (Stage-2 Scorecard v3 selection: `S2IB` 4 seeds won, `A_v3=0.605`, all 6 guardrails pass) — **do not use again** |
   | 4 | **untouched & reserved** for the single fresh final validation of the Phase 3/4/5 winner vs `S2IB` (4 seeds) |

   Also never run: partner tier `test`, the flags `--unseal` and `--official`, and E6 (the detour test
   of the 2D line).
6. **Pre-registration.** Write the rule for choosing into `PLAN.md` **before** looking at results. Never
   change a rule after reading results; propose a new version for the *next* read and say that it is post hoc.
7. **Experiments.** One variable at a time against a named control, at least 2 seeds per arm (4 seeds
   for final selection). Pure reinforcement learning: no behaviour cloning, no DAgger. No patch for each
   single failure: ask which role situation a change serves.
8. **Important decisions** get three written checks in `PLAN.md`: (1) does it follow the principles?
   (2) is there cheating? (3) which blind spots remain, and how are they handled?
9. **A failed or disappointing arm** is diagnosed (frame-by-frame traces and replays, tools in
   `OPERATIONS.md` section 5) before it is adjusted or dropped.
10. **Running jobs** are not changed or stopped, except to fix a crash.
11. **Documents.** Log each step in `PROGRESS.md`, decisions in `PLAN.md`, results in
    `results/rolecarry/diag/SUMMARY.md`. Run `date` before writing a time. Rewrite this page only when the
    user asks for a hand-over.
12. **Honesty.** Say what was not checked. Correct earlier mistakes openly.
13. **Privacy.** Never send the user's name, e-mail or project details to outside services.

## 3. Words that are easy to misread & current evaluation suites

| Word | Meaning |
|---|---|
| learner, subject, policy | our trained robot |
| partner | the other robot; always a script in training and evaluation |
| **row `follower`** | the **partner** is passive, so **our policy must lead** |
| row `leader_strong` / `_weak` / `_tap` | the partner leads at full speed / slowly / in short taps; ours must follow |
| row `leader>follower` | the partner leads first, then quits; ours must take over |
| row `follower>leader` | the partner is passive first, then takes the lead; ours must yield |
| row `F>L>F` / `L>F>L` | multi-switch rows (2 switches per episode, >= 4 s dwell) |
| row `detour_strong` | a strong leader insists on the longer side of every obstacle |
| tier `train` / `val` | how the scripted partner behaves (reaction delay, direction offset, etc.). **Not** a scene set. Scorecard v3 uses tier `train` |
| leader_ctl `geo` / `v7` | how a scripted leader steers: smoothly / with 8 keys. Training & Scorecard use `geo`; `v7` is held-out |
| arm, seed | a training setting, one repetition of it. `P3S_s72` = arm `P3S`, seed 72 |
| x4 | 640 environments (32 workers x 20 envs) and 120M steps instead of 160 and 30M |
| `geo`, `comply`, `oracle`, `role_oracle` | scripted reference agents: always leads / always follows / follows knowing route / switches knowing partner's role |
| D5 keyboard physics | released keys = lazy compliant (`c = 0.90`, `wish = 0`); pressed keys = firm (`c = 0.15`), bumpless ramp from current bar velocity at **`0.25 m/s²`** (`Driver.ACCEL`); Space = brake (`c = 0.20`) |

### Scorecard v3 (locked `PLAN.md` Dec 21 16:32; `results/rolecarry/diag/V3_scorecard/v3.py`)

Repaired all Scorecard v2 flaws (random switch times, dead-stop takeover artifact, near-goal resistance
distortion) and calibrated twice on references + closed arms only (zero candidate peeking; **V1–V7' all
pass** in Calibration 2, `SUMMARY.md` X). 96 episodes per row (16 scenes x 3 tasks x 2 seats), tier
`train`, `geo` leaders, `0.25 m/s²` smooth takeover ramp:
- `LEAD` = success in `follower`; `TAKE` = success in progress-triggered `leader>follower`;
  `LEAD_side = mean(LEAD, TAKE)`.
- `FOLLOW_strong` = share of `detour_strong` episodes passing every decision on the partner's longer side.
- **`A_v3 = min(LEAD_side, FOLLOW_strong)`** (reference: privileged `role_oracle` 0.609 on key 1 / 0.630 on key 3; max non-adaptive `stubborn` 0.042).
- **6 locked guardrails** (seed means must ALL pass):
  1. `kept_d >= 0.85` (bar kept in `detour_strong`)
  2. `f2l_kept >= 0.80` (bar kept in progress-triggered `follower>leader` detour)
  3. `f2l_auth >= 0.65` (partner authority 1–6 s after takeover, > 0.3 m from goal)
  4. `f2l_drp1s <= 0.12` (detach within 1 s of smooth takeover)
  5. `FLF_kept >= 0.80` (bar kept across 2-switch `F>L>F`)
  6. `LFL_kept >= 0.80` (bar kept across 2-switch `L>F>L`)
- Report-only rows: `detour_weak`, `detour_tap`, `FLF_succ`, `LFL_succ`, `sudden_stop`.

### Phase-2 Demo-Player Stress Test Suite (`results/rolecarry/diag/Z_demo_suite/suite.py`) + Zero-Delay `post_reverse` (`P4_screen/nodelay_rev.py`)

7 out-of-distribution human-like rows on key 1 (96 eps/row): `post_reverse` (180° backward pull mid-route),
`random_walk`, `obstacle_seeker`, `orienting_leader` (leader actively turns its end to front),
`v7_long_press` (8-key continuous), `tap_fast` (0.8–1.2 s), `tap_slow` (1.6–2.4 s).
- **Important diagnostic discovery (Phase 4, `P4_screen/nodelay_rev.py`)**: 85% of the apparent 36–42%
  first-second drops on `suite.py`'s `post_reverse` were an evaluation artifact (`vinit`-during-delay:
  resetting `driver.v = bar_frac` at `t_rev` lets `PASSIVE`'s `(0, 0)` wish decay `driver.v` during the
  0.28 s reaction delay, creating a 0.15 single-step speed drop when `c` switches). Real laptop
  `demo3d.py` has 0 delay and does not have this jump. Under zero-delay laptop physics (`nodelay_rev.py`),
  `post_reverse drp1` is **4.4%** for `P3S`, **2.3%** for `P4M`, and **1.7%** for `P4MD`. Keep
  `suite.py` unchanged for historical comparability and always pair it with `nodelay_rev.py`.

## 4. How it works (code in `src/who_leads/rolecarry/`)

- **Policy** (`policy.py`, `features.py`): MLP (256-256, tanh) with 176 actor inputs = 93 reference obs +
  10-step own-wrench history (60) + force/torque traces (7) + 16 obstacle distance rays from own robot's
  8 obstacle slots (no route, no partner info). Auxiliary *role head* predicts partner `(a, e)` for
  display only. No recurrent memory.
- **Training** (`scripts/rolecarry/train.py`, `runner.py`): custom PPO on CPU. Privileged critic sees
  partner/route state; actor never does. Action repeat = 3 (0.12 s).
- **Partners** (`partners.py`, `driver.py`): `RolePartner` (`--pool axis`) has leaders 50%, passive 35%
  (half take over after 5–25 s), hesitant 15%, plus mid-episode switches. Phase-3 partner realism flags:
  - **`--smooth-switch`** (the key Phase-3 winner): fixes two legacy `RolePartner` training bugs —
    (a) dead-stop takeover -> D5 bumpless `vinit + delayc` + 10% realistic Space-bar brake;
    (b) post-drag `self.silent` rigid brick wall (`c=0.05–0.30`) -> lazy-passive `c=0.90`.
  - `--p-orient` (open-space orienting leaders; tested in `P3O`, not kept).
  - `--p-drag-takeover` (mid-episode off-forward continuous drag takeover; tested in `P3D`/`P4MD`).
- **Reward** (`runner.py`, `RewardConfig`): progress, success +2, detach/collision -1, time/strain/contact/proximity,
  *role tug* (pushing against a partner leading > 1 s), *role idle* (`--r-role-idle-per-s 0.2`, not leading
  when partner has not led > 1 s), optional `--r-role-idle-final` (scales `d_goal < 1 m` idle branch;
  closed at 0.0), and Phase-4 **quadratic wrist-force safety margin** (`--r-strain-margin-per-s`, default
  0.0; `--r-strain-margin-start`, default 0.65 of 22 N 3D peak wrist wrench `peak_wrench_norm[seat, 0]`).
- **3D Demo** (`demo3d.py`, `scripts/rolecarry/demo3d_app.py`): interactive laptop app + headless `--selftest`.
- **Tests**: `tests/test_rolecarry.py` — **35 tests pass**, `ruff` clean on rolecarry files (always scope
  `ruff check src/who_leads/rolecarry scripts/rolecarry tests/test_rolecarry.py`; do not touch Lucas's
  `scripts/tidycarry/`).

Full flags of the current best arm (**`P3S`**, 4 seeds: `s72, s73, s78, s79`; `S2IB` is identical without
`--smooth-switch`):

```text
--workers 32 --envs-per-worker 20 --total-steps 120e6 --pool axis --p-dead-end 0.15 --leader-ctl geo
--ent-coef 0.005 --std-anneal 0.6,0.15 --action-repeat 3 --seg 128 --ckpt-every 50 --threads 4
--start-curriculum {"skip0":0.8,"p_normal":0.25,"step":0.1,"up":0.3,"window":20} --critic-goal
--r-hold-potential 1 --feat-rays 16 --r-proximity-per-s 0.2 --r-proximity-margin 0.2
--r-role-idle-per-s 0.2 --smooth-switch
```

## 5. Where it stands (all milestones up to Dec 22, 18:30)

- **Stage 1 (lead a passive partner): CLOSED.** `B640x4` passed fresh **key-2** gate (`0.848` vs base
  `0.728`, collision `0.065`; `SUMMARY.md` T2).
- **Stage 2 (role switching, Scorecard v3 selection on fresh key 3): `S2IB` (4 seeds) WON.**
  - On fresh **key 3** (`SUMMARY.md` Y): **`S2IB` (4s)** reached `A_v3 = 0.605` (+0.346 vs `W1-idle`),
    **passing all 6 locked guardrails** (`kept_d=0.940`, `f2l_kept=0.880`, `f2l_auth=0.702`,
    `f2l_drp1s=0.093`, `FLF_kept=0.849`, `LFL_kept=0.932`, `LFL_succ=0.591`).
  - `S2GB` (4s, `--r-role-idle-final 1.0`) reached `A_v3 = 0.654` (+0.048, within 0.052 margin) but
    **failed** `f2l_drp1s` (`0.143 > 0.12`).
- **Phase 2 (Demo-Player Stress Test & 3D Demo Prototype, `SUMMARY.md` Z)**:
  - `S2IB` generalized zero-shot to 8-key `v7_long_press` (`fol=0.665` vs `comply 0.67`, `kept=0.935`),
    `tap_fast` / `tap_slow` (`fol=0.45/0.55`, `succ=0.505/0.56` vs `role_oracle 0.24/0.27`), halved
    `random_walk` collisions vs `comply` (`0.335` vs `0.56`), and held `kept=0.86` on `obstacle_seeker`.
  - Exposed two gaps (both > 22 N linear detaches): `post_reverse` initial drop and `orienting_leader`
    co-pushing detaches. Built `demo3d.py` / `demo3d_app.py`.
- **Phases 3 & 4 (Partner Realism + Wrist-Force Safety Margin; key-1 screening, `SUMMARY.md` AA & AB)**:

| Arm (seeds) | Change vs `S2IB` | `A_v3` | `LEAD / TAKE / FOLL` | 6 Guardrails (`f2l_drp1s`) | `val_fol` (`col`) | `spec` (`jit`) | `val_hes` | `w1m` | 0-delay `post_rev` `K / drp1 / S` | Status |
|---|---|---:|---|---|---|---|---:|---:|---|---|
| `S2IB` (4s) | Stage-2 key-3 winner | 0.598 | 0.701 / 0.495 / 0.711 | ALL PASS (`0.086`) | 0.659 (0.086) | 0.667 (0.139) | 0.169 | 0.140 | 0.812 / 0.058 / 0.417 | locked baseline |
| **`P3S` (4s)** | **`--smooth-switch`** | **0.635** | **0.750 / 0.521** / 0.698 | **ALL PASS every seed (`0.070`)** | **0.753 (0.047)** | **0.740 (0.128)** | **0.271** | 0.100 | 0.841 / 0.044 / **0.477** | **current best** |
| `P4M` (2s) | `P3S` + `stm 1.0 @0.65` | 0.573 | 0.688 / 0.458 / 0.688 | ALL PASS (`0.080`) | 0.688 (0.052) | 0.625 (0.151) | 0.141 | 0.130 | **0.906 / 0.023** / 0.427 | Pareto: too tight |
| `P4MD` (2s) | `P4M` + `p_drag 0.3` | 0.568 | 0.703 / 0.432 / 0.688 | ALL PASS (**`0.045`**) | 0.677 (**0.031**) | 0.708 (0.147) | 0.083 | 0.150 | **0.906 / 0.017** / 0.406 | Pareto: too tight |
| `P4MG` (2s) | `P4M` + `final 1.0` (`S2GB`) | 0.607 | 0.729 / 0.484 / 0.651 | ALL PASS (`0.071`) | 0.708 (**0.099**) | **0.583** (0.157) | 0.161 | 0.095 | 0.849 / 0.011 / **0.271** | **CLOSED** |
| `P3O` (2s) | `--p-orient 0.5` | 0.617 | 0.750 / 0.484 / 0.698 | FAIL `FLF_kept` (`0.792`) | 0.667 (0.047) | — | — | 0.080 | — (`oriK +0.013`) | **CLOSED** |
| `P3D` (2s) | `P3S` + `p_drag 0.4` | 0.607 | 0.703 / 0.510 / 0.688 | ALL PASS (`0.093`) | 0.714 (0.068) | — | — | 0.145 | — (`unchg drp1 0.32`) | superseded |
| `P3F` (2s) | `final 0.35` | 0.570 | 0.672 / 0.469 / 0.719 | ALL PASS (`0.101`) | 0.646 (0.078) | — | — | 0.155 | — | **CLOSED** |

Key takeaways from Phases 3 & 4 (with paired MP4 replays in `results/rolecarry/diag/P4_screen/videos/`):
1. **`P3S` (4 full seeds: `s72, s73, s78, s79`) is the clear best all-around policy**:
   - Fixes the training partner bugs with zero reward changes, cutting training detaches in half
     (`0.31 -> 0.13`).
   - Statistically significant gain on held-out `val_fol` (`0.753` vs `S2IB 0.659`, `+0.094 > 2 SE = 0.065`,
     zero seed overlap across 4 seeds, collisions halved `0.086 -> 0.047`).
   - Best `A_v3` (`0.635`: `[0.656, 0.667, 0.609, 0.609]`), ALL 4 seeds pass ALL 6 guardrails with tight
     `f2l_drp1s = 0.056–0.090` (mean `0.070`, no outlier seed unlike `S2IB_s67 = 0.165`).
   - Best `spec` self-play (`0.740`, `P3S_s72 = 0.833`, lowest jitter `0.128`), best `val_hesit` (`0.271`),
     best multi-decision `T8` (`follower 0.55`, `detour_strong n_dec>=2: 0.57`, `FLF_T8 0.28`), reduced
     within-1m timeouts (`0.140 -> 0.100`), and #1 zero-delay `post_reverse` recovery (`succ 0.477`,
     `drp1 0.044`; `P3S_s72` has `1/96 = 1%` drop, `kept 0.94`, `succ 0.47`).
2. **Exact diagnosis of `P4M`/`P4MD`'s Pareto tradeoff (`strain_margin = 1.0 @ start = 0.65 = 14.3 N`)**:
   - Achieved record bar-keeping (`keptD=0.964`, `f2lK=0.948`, `f2l_drp1s=0.045`, `FLF_kept=0.922`,
     `LFL_kept=0.891`, zero-delay `post_reverse kept=0.906, drp1=0.017`, `val col=0.031`, `tap 0.52/0.57`).
   - **Why `A_v3` and `val_hesit` dropped**: a cruising-force probe showed `P3S_s72` spends **14%** of
     normal cruising above `14.3 N` (`0.65 x 22 N`) vs only **2%** above `16.5 N` (`0.75 x 22 N`). So
     `start=0.65, per_s=1.0` penalized normal cruising, raising jitter (`0.128 -> 0.15`), slowing
     recovery (`post_reverse` timeouts `22 -> 35/96`), and hurting `val_hesit` (`0.271 -> 0.083–0.141`)
     and `spec` (`0.625`).
3. **Closed lines (do NOT reopen without a genuinely new hypothesis)**:
   - `S2GB` / `P4MG` (`--r-role-idle-final 1.0`): even after `--smooth-switch + strain_margin` fixed
     `f2l_drp1s` (`0.071`), `P4MG` still doubled `val` collisions (`0.099`), degraded `FOLLOW_strong`
     (`0.651`), `spec` (`0.583`), role-head AUC (`0.830–0.841`), and collapsed `post_reverse` recovery
     (`ndS=0.271`, `ndC=0.198`).
   - `P3F` (`final=0.35`): too weak (`w1m=0.155`, `A_v3=0.570`).
   - `P3O` (`--p-orient 0.5`): traces proved `orienting_leader` detaches are co-pushing over-speed
     (`|ws|=1.0` vs lever-scaled `|wp|=0.65`), not direction fights; failed `FLF_kept` (`0.792`).

## 6. Running now & backed-up artifacts (verified 2026-12-22, 18:30)

- **Active training or evaluation jobs**: **NONE.** All 10 workstations (`ws1`–`ws10`) and `meow2` are
  idle (only the normal idle `keeper.sh` cron daemon is running on `meow2` / `ws*`).
- **Committed & pushed milestone checkpoints** in `results/rolecarry/checkpoints/` (16 checkpoints,
  both `final.pt` and `config.json` each):
  - Stage 1: `B640x4_s26`, `B640x4_s27`
  - Stage 2: `S2G_s50`, `S2G_s51`, `S2IB_s52`, `S2IB_s53`, `S2IB_s66`, `S2IB_s67`,
    `S2GB_s60`, `S2GB_s61`, `S2GB_s64`, `S2GB_s65`
  - Phase 3/4 best arm (**all 4 seeds**): `P3S_s72`, `P3S_s73`, `P3S_s78`, `P3S_s79`
- **All raw Phase-4 runs & replays on `/tmp2`** (not in git):
  - `runs/rolecarry/{P3S_s78,P3S_s79,P4M_s80,P4M_s81,P4MD_s82,P4MD_s83,P4MG_s84,P4MG_s85}/`
  - 6 paired MP4 replays in `results/rolecarry/diag/P4_screen/videos/` (`1a/1b` zero-delay `post_reverse`,
    `2a/2b` `leader>follower`, `3a/3b` `orienting_leader`, `4` `P4MG` collision).
  - Earlier MP4 replays in `V3_scorecard/videos/`, `Z_demo_suite/videos/`, `W_takeover/videos/`.

## 7. Open decisions to discuss with the user

Nothing below is decided yet. Present these clearly and wait for the user's decision.

**D1. One final light-rail polish (`P5M`) vs move straight to fresh key-4 validation of `P3S` (4s)?**
- **Option A — Run one final 4-seed arm `P5M` (~4 h across 4 idle ws hosts, zero code edits):**
  - Config: `P3S` + `--r-strain-margin-start 0.75 --r-strain-margin-per-s 0.4` (last-25%-only safety rail
    starting at `16.5 N`, clipping only 2% of normal cruising instead of 14%, with 2.5x lighter weight).
  - Goal: test whether we can capture `P4M`'s bar-keeping (`kept_d ~ 0.95`, zero-delay `post_reverse
    drp1 ~ 0.02`, `orienting_leader kept ~ 0.85+`) *without* losing `P3S`'s speed, `A_v3`, `val_hesit`,
    `spec`, or low jitter.
  - Pre-register strict key-1 promotion bar before launching: must pass all 6 guardrails, preserve
    `A_v3`, `val_hesit`, `spec`, and `jitter`, and beat `P3S` on bar-keeping. Then take the single winner
    (`P5M` or `P3S`, 4 seeds) vs `S2IB (4s)` to fresh **key 4**.
  - Recommended if the user wants one last principled shot at the upper-right of the Pareto frontier
    (already implemented, tested, and zero code changes needed).
- **Option B — Stop training now and run fresh key-4 final validation (~10 min on `ws9`/`ws10`):**
  - Pre-register the key-4 comparison (`P3S` 4 seeds vs `S2IB` 4 seeds on Scorecard v3 + unchanged Demo
    Suite + zero-delay `post_reverse`), run ONCE on untouched **key 4**, and lock the final policy.
  - Recommended if the user is satisfied with `P3S`'s already strong balance (`A_v3 0.635`, `val_fol
    0.753`, `drp1 4.4%` zero-delay, `P3S_s72` 1% drop & 0.833 self-play) and wants to focus on
    teammates' demo feedback / cross-play / final evaluation.
- *(Note on blind spots)*: `P3S`'s remaining `~10%` near-goal parking (`w1m = 0.100`, e.g., `d_end = 0.30 m`)
  and `~17%` `orienting_leader` co-pushing detaches are known. Do NOT try fixing `w1m` with
  `role_idle_final = 1.0` (closed by `S2GB` & `P4MG`); if teammates care about `w1m`, inspect why
  `P3S` stops at `0.30 m` (e.g., `role_idle` turning off inside `1 m` vs hold-potential) before proposing
  anything new.

**D2. Teammates' feedback on the 3D Demo App (`demo3d_app.py`).**
- The user already ran `demo3d_app.py` locally with `P3S_s72 / s73` and is collecting teammates'
  impressions. Wait for their feedback before changing demo UI, keyboard feel, or adding `P3S_s78/79`
  to the default dropdown.

**D3. Sealed tests & poster/demo timing (Dec 28 deadline).**
- **Key 0**, tier `test`, `--unseal`, `--official`, and E6 stay strictly sealed until ONE final policy
  is locked on key 4 and the user explicitly authorizes unsealing.
- The user decides when to start poster writing or cross-play with teammates; do not rush them.

## 8. Documents and how far to trust them

| File | Content | State |
|---|---|---|
| `HANDOVER.md` | this page | **current (Dec 22, 18:30)** |
| `OPERATIONS.md` | machines, ssh, cron, queues, evaluation, diagnosis, trouble | current |
| `PLAN.md` | decisions and pre-registered rules in time order | read from Dec 21 15:31 (`Scorecard v3`) to end; earlier parts are history |
| `PROGRESS.md` | chronological log | read from Dec 21 16:53 (`bc4db87`) to end |
| `results/rolecarry/diag/SUMMARY.md` | all results, sections A–AB | read **X, Y, Z, AA, AB** for v3 + Phases 2–4 |
| `EVAL.md` | evaluation sets, tiers, metrics, Scorecard v2/v3, Demo Suite | current |
| `RECIPE.md` | training defaults & working recipe evolution | current |
| `README.md` | overview, code map, fairness | current |
| `docs/unified-env-spec.md` | simulator specification (allowed to read) | team document |
| `PORTING.md`, `MIGRATION.md`, `legacy-2d/` | how the 2D line became this one | background |

If two documents disagree: this page, then the **later** entry in `PLAN.md`, then the rest. Numbers come
from the result files.

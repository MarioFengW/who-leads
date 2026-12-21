# rolecarry — hand-over (2026-12-21, 14:00)

For an agent that knows nothing about this project. This page says what the project is, the rules,
where it stands, what is running, and what to discuss next. `OPERATIONS.md` says how to run things.
Read both completely before you do anything. The older hand-over (Dec 20) is in git history and is
out of date.

**Your first task is not to start new work.** Catch up, check the running jobs, report to the user,
and discuss section 8 with them.

| Without asking | Only after the user says yes |
|---|---|
| read files, look at logs and `ws-status` | start or stop training, add queue lines |
| the steps of section 7 (reading the four runs) | register or run scorecard v3 (D1), change any rule |
| diagnosis and replays of existing checkpoints | change code, `crontab` or the keeper scripts |
| keep `PROGRESS.md`, `PLAN.md`, `SUMMARY.md` up to date | commit, push, delete files, use a GPU |

Older entries in `PLAN.md` and `PROGRESS.md` say "decided by me" or "user approved". "Me" is the previous
agent (Claude), and those approvals were for those nights and those runs. They do not carry over to you.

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
  - with an adversarial player: tug briefly to show it knows the goal, never drop the bar, then yield
    and still avoid obstacles;
  - cope with long presses, taps at any frequency, random walking and steering into obstacles, so that
    people *feel* it cooperates.
- **Demo** (planned, not built in 3D): on a laptop, a person places obstacles, picks one end of the bar,
  and steers with the keyboard (8 directions). The policy holds the other end. A 2D version of an older
  policy exists in `/tmp2/b13902044/rpl/zsc-carry` (`docs/17_demo_app.md`).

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

They come from the user and hold until the user changes them. `/tmp2/b13902044/rpl/AGENTS.md` has them in
Chinese together with the user's way of working.

1. **Language.** Talk to the user in Traditional Chinese, technical terms in English. Everything in the
   repo is in English (a teammate does not read Chinese).
2. **Git.** No commit and no push unless the user asks. Then: only branch `uuuu9923/zsc-carry` to
   `origin`, never force, never another branch, never merge into `main`.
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
   | 1 | validation: used for all stage-2 reading so far |
   | 2 | used once for the final stage-1 number: **spent, do not use again** |
   | 3 and up | never used; one is proposed for the final stage-2 reading (section 8) |

   Also never run: partner tier `test`, the flags `--unseal` and `--official`, and E6 (the detour test
   of the 2D line).
6. **Pre-registration.** Write the rule for choosing into `PLAN.md` **before** looking at results. Never
   change a rule after reading results; propose a new version for the *next* read and say that it is post hoc.
7. **Experiments.** One variable at a time against a named control, at least 2 seeds per arm. Pure
   reinforcement learning: no behaviour cloning, no DAgger. No patch for each single failure: ask which
   role situation a change serves.
8. **Important decisions** get three written checks in `PLAN.md`: (1) does it follow the principles?
   (2) is there cheating? (3) which blind spots remain, and how are they handled?
9. **A failed or disappointing arm** is diagnosed (replays, tools in `OPERATIONS.md` section 5) before it is
   adjusted or dropped.
10. **Running jobs** are not changed or stopped, except to fix a crash.
11. **Documents.** Log each step in `PROGRESS.md`, decisions in `PLAN.md`, results in
    `results/rolecarry/diag/SUMMARY.md`. Run `date` before writing a time. Rewrite this page only when the
    user asks for a hand-over.
12. **Honesty.** Say what was not checked. Correct earlier mistakes openly.
13. **Privacy.** Never send the user's name, e-mail or project details to outside services.

## 3. Words that are easy to misread

| Word | Meaning |
|---|---|
| learner, subject, policy | our trained robot |
| partner | the other robot; always a script in training and evaluation |
| **row `follower`** | the **partner** is passive, so **our policy must lead** |
| row `leader_strong` / `_weak` / `_tap` | the partner leads at full speed / slowly / in short taps; ours must follow |
| row `leader>follower` | the partner leads first, then quits; ours must take over |
| row `follower>leader` | the partner is passive first, then takes the lead; ours must yield |
| row `detour_strong` | a strong leader insists on the longer side of every obstacle |
| tier `train` / `val` | how the scripted partner behaves (reaction delay and so on). **Not** a scene set. The scorecard uses tier `train` on key-1 scenes |
| leader_ctl `geo` / `v7` | how a scripted leader steers: smoothly / with 8 keys. Stage 2 uses `geo` |
| arm, seed | a training setting, one repetition of it. `S2GB_s60` = arm S2GB, seed 60 |
| x4 | 640 environments and 120M steps instead of 160 and 30M |
| `geo`, `comply`, `oracle`, `role_oracle` | scripted reference agents: always leads / always follows / follows while knowing the partner's route / switches role while knowing the partner's role |
| W1-idle, W2-final, ... | names of arms in `PLAN.md`; section 5 maps them |

### The stage-2 measure: scorecard v2

96 episodes per row (16 scenes x 3 tasks x 2 seats), key 1:
- `LEAD` = success in row `follower`; `TAKE` = success in `leader>follower`; `LEAD_side` = their mean.
- `FOLLOW_strong` = share of `detour_strong` episodes in which the bar passes every obstacle on the partner's
  side (success is not required).
- **`A` = min(`LEAD_side`, `FOLLOW_strong`)**: high only if the policy can do both. References:
  `role_oracle` 0.56, `oracle` 0.32, `comply` 0.05, `geo` 0.02. The user approved it because plain success can
  be won by a policy that never adapts.

**The registered rule** (`PLAN.md`, Dec 21 00:20): an arm beats its control if the seed mean of `A` is higher by
more than max(0.05, 2 x SE), **and** both guardrails hold (seed means):
- `kept` >= 0.85: the bar is not torn out in `detour_strong`;
- `resist` <= 0.02: mean push against the partner's plan, 1-3 s after the partner began to lead, in
  `follower>leader`.

`drop<1s` is report-only: bar torn out within 1 s of the partner taking the lead.

## 4. How it works (code in `src/who_leads/rolecarry/`)

- **Policy** (`policy.py`, `features.py`): an MLP (256-256) with about 1.2 s of its own force history, slower
  force traces and 16 distance rays computed from its own obstacle list. A small *role head* predicts
  the partner's role; it is trained with labels but used only for display. No recurrent memory.
- **Training** (`scripts/rolecarry/train.py`, `runner.py`): own PPO on CPU. The critic may see partner and
  route information; the actor may not. Each action is held for 3 steps (0.12 s).
- **Partners** (`partners.py`): `RolePartner` for training. The pool `axis` has leaders 50 %, passive partners
  35 % (half take over after 5-25 s) and hesitant ones 15 %; roles also change during an episode.
  `EvalRolePartner` plays the fixed evaluation rows. `driver.py` turns their wish into smooth commands.
- **Reward**: progress, success +2, detach / collision -1, small costs for time, strain, contact and proximity;
  *role tug* (a cost for pushing against a partner who has led for more than 1 s); and the important new one,
  **role idle** (a cost for not leading when the partner has not led for more than 1 s).
  `--r-role-idle-final 1` keeps the idle term active up to the goal, as a slowing-down target.
- **Evaluation** (`evaluation.py`, `scripts/rolecarry/evaluate.py`, `results/rolecarry/diag/Q_scorecard/calib.py`).

All flags of the current candidates (S2GB; S2IB is the same without the last flag):

```text
--workers 32 --envs-per-worker 20 --total-steps 120e6 --pool axis --p-dead-end 0.15 --leader-ctl geo
--ent-coef 0.005 --std-anneal 0.6,0.15 --action-repeat 3 --seg 128 --ckpt-every 50 --threads 4
--start-curriculum {"skip0":0.8,"p_normal":0.25,"step":0.1,"up":0.3,"window":20} --critic-goal
--r-hold-potential 1 --feat-rays 16 --r-proximity-per-s 0.2 --r-proximity-margin 0.2
--r-role-idle-per-s 0.2 --r-role-idle-final 1
```

## 5. Where it stands (all scorecard numbers: key 1, seed means)

**Stage 1 (lead a passive partner): closed.** Recipe `B640x4` (x4, `--pool passive`): success 0.848 on fresh
scenes (key 2), collisions 0.065; the smaller recipe had 0.728.

**Stage 2 (change role with the partner): in progress.** Every arm trains from scratch on pool `axis`, except
the warm starts:

| Arm (name in PLAN) | Change | Runs | `A` | `LEAD_side` | `FOLLOW_strong` | kept | resist | Verdict by the registered rule |
|---|---|---|---|---|---|---|---|---|
| pilot | base for stage 2 | S2P_s32, s33 | 0.06 | 0.06 | 0.67 | 0.92 | 0.004 | follows, never leads |
| W1-idle | + role idle 0.2 | S2I_s40, s41, s56, s57 | 0.29 | 0.29 | 0.53 | 0.90 | 0.019 | beats the pilot |
| W1-notake | passive partners never take over | S2N_s42, s43 | 0.10 | 0.10 | 0.68 | 0.94 | 0.008 | no effect |
| W1-warm | start from the stage-1 policy | S2W_s44, s45 | 0.38 | 0.48 | 0.38 | **0.66** | **0.029** | fails both guardrails |
| **W2-final** | idle + final | S2G_s50, s51 | **0.38** | 0.38 | 0.48 | 0.88 | 0.019 | **registered best** |
| W2-explore | warm + fresh exploration (`--init-std 0.6`) | S2X_s54, s55 | 0.52 | 0.52 | 0.67 | 0.91 | **0.030** | fails resist |
| x4 pilot | pilot at x4 | S2B_s46, s47 | 0.21 | 0.21 | 0.75 | 0.97 | 0.005 | beats the pilot; best follower, hardly leads |
| x4 W1-idle | idle at x4 | S2IB_s52, s53 | **0.64** | 0.64 | 0.71 | 0.91 | **0.026** | fails resist |
| W3-explore-final | S2X + idle + final | S2XG_s62, s63 | 0.53 | 0.60 | 0.53 | **0.72** | **0.076** | dropped: overdrives strong leaders |
| W3-final-x4 | idle + final at x4 | S2GB_s60, s61 | **0.65** | 0.66 | 0.69 | 0.94 | **0.040** | fails resist |

What we learned:
- The two strong levers are **x4** and the **role-idle reward**. S2IB and S2GB combine them, exceed the
  privileged `role_oracle` (0.56) and clearly change their push with the partner: S2GB pushes 0.09-0.23 when
  the partner leads and about 0.65 when it does not.
- All arms *perceive* the partner's role (AUC 0.79-0.85). They differ in whether they act on it.
- S2IB and S2GB differ only in the final-stretch term. S2GB stops short of the goal less often (0.09 / 0.04 of
  the episodes against 0.15) and leads slightly better (0.77 against 0.71); on `A` they are equal.

**The latest finding (Dec 21, 13:31) changes how to read `resist` and `drop<1s`** (`PLAN.md`, "Correction and
proposal (Dec 21, 13:31)"; `SUMMARY.md` section W; code and tables in `results/rolecarry/diag/W_takeover/`):
1. In `follower>leader` the partner switches at a random *time* (15-35 s). Fast policies are already close to
   the goal by then, or finished.
2. The scripted partner does not take over smoothly. It **stops dead** for a moment and then accelerates from
   zero. That tears the bar out in 43-69 % of the switched episodes of S2G, S2IB and S2GB. With a smooth takeover
   the *same policies* lose it in 0-5 %, and 82-93 % of those episodes succeed.
3. `resist` therefore only sees the few survivors, mostly near the goal (S2GB: 26 and 18 of 96 episodes).
4. A real sudden stop remains a weakness (43-73 % lose the bar). An ideal reaction
   would lose 3-11 %, so it is not physically impossible. Bar speed decides: below 0.2 m/s none is lost, above
   0.4 m/s nearly all.
5. Two earlier statements were wrong and are corrected in `PLAN.md`: the partner in that row is not a "weak or
   tapping" one, and the policy's reverse braking is not a cause of the drops.

Four short videos show the state (1-3 show two runs, the worse one on top), in `results/rolecarry/diag/W_takeover/videos/`:
`1_partner_quits.mp4`, `2_follow_strong_leader.mp4`, `3_takeover_switch.mp4` (point 2 above),
`4_near_goal_resistance.mp4`. The user has seen them.

## 6. Running now (written Dec 21, 14:00: check `date` first; after about 16:20 go to section 7)

Started 11:54 on Dec 21, one run per host, same settings as the first two seeds. Purpose: 4 seeds for each
of the two candidates (`PLAN.md`, decision of 11:53).

| Run | Host | Expected end |
|---|---|---|
| S2GB_s64 | ws4 | about 16:00 |
| S2GB_s65 | ws6 | about 16:00 |
| S2IB_s66 | ws2 | about 16:00 |
| S2IB_s67 | ws3 | about 16:00 |

- The cron loop pulls the runs back and runs three `evaluate.py` jobs for each.
- A detached waiter on meow2 (`scorecard.sh auto`, log `runs/rolecarry/scorecard.log`) runs the four scorecards
  and pulls them back, about 10 minutes after each run ends. If it is gone, start it again:

  ```bash
  setsid nohup scripts/rolecarry/scorecard.sh auto S2GB_s64:ws4 S2GB_s65:ws6 S2IB_s66:ws2 S2IB_s67:ws3 \
      >> runs/rolecarry/scorecard.log 2>&1 < /dev/null &
  ```

- No other run is active. Every ws host has an idle keeper; that is normal.

## 7. When the four runs have landed

1. All four pulled? `ls results/rolecarry/diag/Q_scorecard/eps2_S2{GB_s64,GB_s65,IB_s66,IB_s67}.jsonl`
2. `.venv/bin/python results/rolecarry/diag/U_wave2/rule2.py | tee results/rolecarry/diag/U_wave2/rule2.log`; read the
   arms `S2IB (4 seeds)` and `S2GB (4 seeds)` at the end. Both must show `n=4`; before that they print `n=2`
   without a verdict. The arms without "(4 seeds)" in their name are the old 2-seed read.
3. Apply the **registered** rule as it is (S2GB against S2G, S2IB against W1-idle). Report the 2-seed and the 4-seed
   verdicts side by side. If an arm passes only with 4 seeds, call it "pass after extension" and let the user
   decide. No further seeds for these arms.
4. Say next to the verdict that `resist` is distorted (section 5). The verdict stands anyway.
5. Run `endscan.py` and `headprobe.py` on the new runs (`OPERATIONS.md` section 5). Do **not** measure the candidates'
   resistance under any new switch setting before scorecard v3 is registered. The raw files
   `W_takeover/A1.jsonl` and `A2.jsonl` contain such numbers; `read.py` hides them on purpose. Do not look them up.
6. Log it in `PLAN.md`, `SUMMARY.md` and `PROGRESS.md`, then report.

## 8. To discuss with the user

Nothing here is decided. The user has seen the analysis below and asked to keep the points open for the
discussion with you. Each has the recommendation of the previous agent (Claude).

**D1. Scorecard v3: repair the switch rows first?** Recommended: yes, before choosing an arm; it needs no training.
Proposal (`PLAN.md`, 13:31, *not registered*):
- switch when a share of the route is done, drawn per scene from three strata in 25-75 %, the same for all arms;
- smooth takeover; the same position rule for `leader>follower`, because there 13-48 of 96 episodes end before the
  partner quits, which distorts `TAKE` and so `A`;
- resistance counted only more than 0.3 m from the goal;
- threshold set on scripted references and dropped arms only, including a stubborn script that it must fail;
- a separate sudden-stop row, report-only at first;
- then **one** read of S2G, S2IB and S2GB on fresh scenes (a new key).

The user asked whether a fixed switch point is legitimate or overfits. Answer given: it is legitimate (evaluation
only, the actor sees nothing new, training keeps random times). One single point could be tuned to, hence the
strata. Fixing only the position makes it worse (78-99 % drops for S2X, S2XG, `geo` and one S2B seed), so the smooth
takeover has to come with it.

**D2. Count `resist` only en route (more than 0.3 m from the goal) in the present scorecard?**
Applying it to the present results would break rule 6: it was proposed after reading and it would change the winner (S2GB would pass). Recommended: only as part of v3, with the origin stated.

**D3. `drop<1s`: a guardrail, a training change, or neither?** Recommended: split it. Normal takeovers need no
training. Sudden stops get their own report-only row until D5 is answered. The training partners contain the same
dead stop today, and the policies did not learn to survive it.

**D4. S2IB or S2GB?** Recommended: keep both until v3; if still equal, take S2IB, the simpler reward. Arguments
for S2GB: leads slightly better and stops short of the goal less often.

**D5. How does the demo keyboard move the player's robot?** Does a released key mean "go with the bar" or "stop"?
Does a press ramp up smoothly? This decides whether sudden stops happen in the demo, and also how tapping
partners should look.

**D6. After an arm is chosen**: a "demo player" test set (reverse pull after an obstacle, random walker, obstacle
seeker, tap frequencies, long press); the fixed-role against switching-role training experiment (`PLAN.md`,
Dec 20 22:30, pre-registered and postponed); the 3D demo; then the sealed tests.

**D7. Backup.** Code, documents, evaluation results and logs up to Dec 21, 14:00 are committed and pushed to
`origin/uuuu9923/zsc-carry` (user's request). **Not in git**, and `/tmp2` has no backup: checkpoints (`runs/`), raw
scorecard episodes (`*.jsonl`, which `rule2.py` reads), traces and videos. Checkpoints and most scorecard files have a
second copy on the host of their run. Later work is uncommitted until the user asks again.

## 9. Documents and how far to trust them

| File | Content | State |
|---|---|---|
| `HANDOVER.md` | this page | current |
| `OPERATIONS.md` | machines, ssh, cron, queues, evaluation, diagnosis, trouble | current |
| `PLAN.md` | decisions and rules in time order, long | read from "Decision (Dec 21, 00:20)" to the end; earlier parts are history |
| `PROGRESS.md` | log | read the entries from "23:35-00:05" to the end |
| `results/rolecarry/diag/SUMMARY.md` | all results, sections A-W | read Q, R, U, V, W for stage 2 |
| `EVAL.md` | evaluation rows and measures | current from "Current use" on; the "Selection rules" list above it is 2D history |
| `RECIPE.md` | training defaults | "Working recipe" is stage 1; the current stage-2 flags are in section 4 of this page |
| `README.md` | overview and code map | current |
| `docs/unified-env-spec.md` | the simulator's specification (allowed to read) | team document |
| `PORTING.md`, `MIGRATION.md`, `legacy-2d/` | how the 2D line became this one | background |

If two documents disagree: this page, then the **later** entry in `PLAN.md`, then the rest. Numbers come from
the result files.

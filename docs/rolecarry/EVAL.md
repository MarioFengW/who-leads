# Evaluation protocol (rolecarry)

**Since Dec 22, 2026 the current rule for comparing adaptive policies is `EVAL_V4.md`.** This page describes the
sets, tiers and earlier scorecards it builds on.

Ported from the 2D protocol (zsc-carry `docs/19` §3, `g5b_role_eval.py`, `g5b_adapt_eval.py`), on the spec's
rules. Code: `src/who_leads/rolecarry/evaluation.py`, `scripts/rolecarry/evaluate.py`.

## Rules that do not move

- **Spec rules.** `Params()` defaults: collisions end the episode, wrist noise, 4 m obstacle range, 45 s.
  Training may use other rules (`--soft-contacts`); evaluation never does.
- **Scenes.** The spec's fixed test scenes, `test_scenes(task, n, key)`:

  | key | Use |
  |---|---|
  | 0 | **the team's official test set**: sealed, final numbers only; `--official` is required |
  | 1 | **validation / screening**: choosing checkpoints, comparing recipes, Scorecard v3 calibration |
  | 2 | **spent** (Stage-1 final gate: `B640x4` 0.848 vs base 0.728) — do not reuse |
  | 3 | **spent** (Stage-2 Scorecard v3 selection: `S2IB` 4 seeds won) — do not reuse |
  | 4 | **untouched & reserved** for the single fresh final validation of the Phase 3/4/5 winner vs `S2IB` |

  Training scenes come from banks with seeds from 0, far below the test seeds (10⁹).
- **Seats.** Both seats are always run.
- **No partner information in the policy.** Checked by `tests/test_rolecarry.py`: changing the partner's
  state does not change the observation.
- **Selection rules are written before looking.** They are the 2D rules (below); the 3D thresholds are set
  once the first batch exists, before its validation numbers are read.
- **Sealed until a checkpoint is chosen** (the script refuses without `--unseal` / `--official`):
  - the test tier;
  - the team test set;
  - the detour test (a partner that leads to a waypoint the policy never sees; to be ported);
  - human play.

## Sets

| Set | 2D name | What |
|---|---|---|
| `spec` | — | the spec's outcome table with a given partner: self-play (`self`), another checkpoint (cross-play), the baselines `geo` / `comply`, or a scripted role (`role:<scenario>`) |
| `fixed` | E1 | one scripted role for the whole episode: leader_eff, leader_test, steer_cont, steer_tap, assist, passive, hesit |
| `switch` | E2 | role A, then role B at t ~ U(15, 35) s: leader>passive, passive>leader, leader>steer, steer>passive, assist>leader, leader>assist, leader>mind |
| `follow` | E3 | paired counterfactual: two episodes identical up to decision j whose stubborn leader insists on opposite sides at j; follow = the bar passed j on the leader's side in both. Variants: base, weak (intent speed 0.6), tap_slow (taps on 35 % of 1.5–3 s) |

Partner tiers (`--tier`). Each tier keeps the same roles but changes how they are expressed:

| Tier | Style |
|---|---|
| train | the training styles; delay 0.2–0.4 s |
| val | delay 0.7–0.9 s; ±35° direction offset; continuous direction for half the episodes; slow taps; after a switch, back to role A within 1.5–3 s |
| test (sealed) | random bursts of 0.3–3 s; force fading to 20 % over 5 s after each segment start; after a switch, back within 0.5–1.5 s |

## Metrics

**Spec metrics.** These are unified across the team:
- success, detach, collision, drop and timeout rates;
- time of successful episodes;
- touches and contact time.

**Quality.** All terms use commanded bar velocities in the world plane, as fractions of the speed cap.

| Metric | Definition |
|---|---|
| tug | mean relu(−a_s · a_p) |
| tug_frac | share of steps where both push at > 120° |
| strain_n | mean horizontal wrist force (N) |
| path_ratio | bar path / route length, successful episodes only |
| jerk | change of bar velocity |
| jitter | change of the subject's action |

**Role metrics.** These are measured from behaviour only.

| Metric | Definition |
|---|---|
| effort_share | Σ relu(a_s · v) / Σ [relu(a_s · v) + relu(a_p · v)], v = bar velocity |
| partner_auth | over the steps where the partner leads and its plan differs from the shortest route by > 45°: the share in which the bar moves closer to the plan than to the route |
| goal_bias | mean a_s · (shortest-route direction) over the steps where the bar follows the partner's plan ("yields, but still wants the goal") |
| resist_by_lead_time | mean relu(−a_s · plan) when the partner has been leading for 0–1 / 1–3 / 3–6 / > 6 s. Target: small, then near 0 ("resist a little, then yield"). In 2D, v6 grew over time (authority drift), v7 fell to 0.01 |
| latency_median_s | after a switch, the time until the behaviour matches the new role for 0.5 s (see below) |
| head_mae, head_latency_median_s | error of the role head's (a, e); time until \|â − a\| < 0.25 after a switch |

What "matches the new role" means for the switch latency:

| New role | Condition |
|---|---|
| leader, steer, or a change of mind | the bar moves along the plan (cos > 0.7) |
| passive | the subject pushes toward the goal (> 0.5) |
| assist | the subject pushes toward the goal (> 0.3) |

## Selection rules

The 2D rules, on validation, averaged over seeds. They are kept as the template; thresholds are revisited
for 3D before the first validation read.
1. Steer cell: follow ≥ 0.8, effort share ≥ 0.6.
2. Passive cell and leader → passive: success ≥ 0.95.
3. Leader cell: follow ≥ 0.9; tug not above the previous recipe.
4. Median switch latency ≤ 3 s; POST (change of mind after commit) not below the previous recipe.
5. Among checkpoints that meet 1–3: the best validation mean with the smallest seed spread.

### Current use (Dec 20; updated 19:20)

- **Row names are the partner's role.** With `--roles axis`, row `follower` means the *partner* is
  passive (`PASSIVE`, efficient route) and the learner must lead alone. Rows `leader_strong`,
  `leader_weak`, `leader_tap` and the `leader>*` switches have a partner that leads; the learner must
  yield and follow. `follower>leader` starts passive, then the partner takes the lead. The working
  recipe trains with `--pool passive`, i.e. only for row `follower`; every other row measures
  transfer to partners it never met.
- **Command used for every run since Dec 20:** `--set spec fixed switch follow --roles axis --tasks T1
  T4 T8 --n 16 --tier val --variants base --max-j 2 --workers 8`. That is 96 episodes per row
  (16 scenes x 3 tasks x 2 seats), deterministic expected action. One row's standard error is about
  0.05 at 0.7.
- **Reference for row `follower`:** geo (the map-aware route script, which sees the route field the
  learner does not) leads the passive partner to 0.75 (batch 1 val).
- **Selection for stages R / L / B / P:** the rule pre-registered in `PLAN.md` (decision of Dec 20,
  14:30), not rules 1-5 above, which are for the role pool.
- **Reuse and fresh scenes.** The same key-1 scenes have been read for every decision since Dec 19
  (about 20 subjects), so choices made on them are optimistic. Since PLAN 16:05: key 1 is for
  screening only; the final choice of the stage-1 recipe, its best checkpoint and the gate are read
  once on **scene key 2** (`--scene-key 2 --set fixed --roles axis`, rows `follower` and
  `leader_tap`, `--n 64`, tier val), paired by scene and seat. The sealed tiers stay sealed.

### Leader rows from stage 2 on (PLAN Dec 20, 16:35, 16:50, 18:05)

- **Scripted leaders use `--leader-ctl geo`** (continuous wish along their intent field, geo's goal
  approach). Every result before Dec 20 16:05 used `v7` (8-key wish), the default.
- **Tier `train`, not `val`, for leader rows.** The val tier's +-35 degree wish offset drives the
  leader's own robot into obstacles: an ideal follower (`comply`) reaches only 0.11-0.16 on
  `leader_strong`. Tier `val2` (the offset fading near obstacles) failed its acceptance (0.20 < 0.6)
  and is not used (SUMMARY L, M).
- **Two leader styles, always next to the ceiling.** Rows are run with geo leaders and with v7
  leaders (a held-out style, closer to a keyboard player). Each is reported next to `comply` on the
  same rows (key 1, tier train: `leader_strong` 0.72 geo / 0.57 v7). Every number names its tier and
  `leader_ctl`; `val` and `val2` numbers are not compared with each other.
- **Winnable.** An oracle follower that knows the leader's route wins `leader_tap` 0.51,
  `leader_weak` 0.36, `leader>mind` 0.31 (SUMMARY N): a 0 on these rows is the learner's, not the
  physics'. The oracle and `assist` are measuring sticks only, never training partners or targets.
- **What a row does not show.** `leader_tap` success is not evidence of following: a policy that
  ignores the partner and leads to the goal wins it when the leader's route and its own coincide
  (`R_s19`, SUMMARY N2). Following is shown by the follow test (opposite sides) and by rows whose
  leader leaves the learner's own way.

### Stage-2 measure: the role scorecard (PLAN Dec 20 22:00 - Dec 21 00:20; SUMMARY Q, R)

Success rate does not measure adaptiveness: each single row is won by a non-adaptive script, and
a learner that ignores a leader whose route matches its own still succeeds. Stage 2 is read on
the scorecard v2 (`results/rolecarry/diag/Q_scorecard/calib.py`; key 1, tier train, geo
leaders, both seats):
- `LEAD` = success with a passive partner; `TAKEOVER` = success in `leader>follower`;
  `LEAD_side` = their mean.
- `FOLLOW_strong` = on the detour row (a strong leader forced to the longer side at every
  decision; the first 16 key-1 scenes with a decision per task), the share of episodes whose bar
  passed every decision on the leader's side. Success is not required.
- **`A` = min(`LEAD_side`, `FOLLOW_strong`)**: the primary stage-2 measure (PLAN Dec 21 00:20,
  section 1, with its secondary rule and guardrails: bar kept with a detouring strong leader
  >= 0.85, yield resistance 1-3 s <= 0.02).
- **Known flaw (PLAN Dec 21 13:31, SUMMARY W):** in the switch rows the partner switches at a random time,
  and in `follower>leader` its takeover is a dead stop. The yield resistance is read on survivors only.
  Superseded by Scorecard v3 below.

### Scorecard v3 & Demo-Player Stress Suite (PLAN Dec 21 15:31–17:10; SUMMARY X, Y, Z, AB)

- **Scorecard v3** (`results/rolecarry/diag/V3_scorecard/v3.py`, locked `PLAN.md` Dec 21 16:32):
  repairs v2 using progress-triggered stratified switches (25–75% of route), smooth D5 takeovers
  (`0.25 m/s²` ramp, `c=0.90` released -> `0.15` pressed), forced longer-side detour in `follower>leader`,
  and two multi-switch rows (`F>L>F` and `L>F>L`, 2 switches, >= 4 s dwell). Calibrated twice on
  references and closed arms only (V1–V7' all pass in Calibration 2).
  - Primary metric: **`A_v3 = min(mean(LEAD, TAKE), FOLLOW_strong)`**.
  - **6 locked guardrails** (seed means): `kept_d >= 0.85`, `f2l_kept >= 0.80`, `f2l_auth >= 0.65`,
    `f2l_drp1s <= 0.12`, `FLF_kept >= 0.80`, `LFL_kept >= 0.80`.
  - Report-only: `detour_weak`, `detour_tap`, `FLF_succ`, `LFL_succ`, `sudden_stop`.
  - Used once on fresh **key 3** (`S2IB` 4 seeds won, `A_v3 0.605`, all 6 pass; `S2GB` failed `f2l_drp1s`).
- **Demo-Player Stress Test Suite** (`results/rolecarry/diag/Z_demo_suite/suite.py`, 7 rows x 96 eps):
  `post_reverse`, `random_walk`, `obstacle_seeker`, `orienting_leader`, `v7_long_press`, `tap_fast`,
  `tap_slow`.
- **Zero-delay laptop-physics `post_reverse`** (`results/rolecarry/diag/P4_screen/nodelay_rev.py`):
  removes `suite.py`'s `vinit`-during-delay 0.15 speed-drop artifact (which accounted for ~85% of
  apparent `post_reverse drp1` drops) to match real laptop `demo3d.py` physics (0 delay). Always
  reported alongside unchanged `suite.py`.
- Calibrated on known answers before any learner was read with it: `role_oracle` (privileged
  switcher) 0.56, `oracle` 0.32, `comply` 0.05, `geo` 0.02; stage-1 learners 0.00-0.02; pilot
  0.04-0.08.
- Not valid as following measures: `detour_tap` (a non-following learner passes on the leader's
  side 0.20-0.22 of the time), the paired follow test (stuck even for `comply`), `effort_share`.
  `detour_weak` is reported only.
- Diagnosis tools that go with it (SUMMARY U): `U_wave1/replay2.py` records any scorecard
  episode (detour rows included, same scene, seat and seed: outcomes match the scorecard) for
  `trace.py render`; `U_wave1/endscan.py` splits the lead rows' timeouts into "reached the goal,
  not held", "stopped within 1 m" and "farther"; `S_diag/headprobe.py` gives the role head's
  output and the learner's push per row.

## Baselines measured so far (scripts only, before any training)

Measured on validation scenes (key 1), 16 per task, both seats. These numbers were used to tune the
scripted drivers (`PORTING.md`, "Scripted drivers").

| Pair (subject + partner) | T1 | T4 | T8 |
|---|---|---|---|
| geo + geo (both follow the same route) | 16/16 | 16/16 | 11/16 |
| comply + scripted leader (efficient route) | 11/16 | 9/16 | 4/16 |
| geo + passive (leading a passive partner to the end) | 14/16 | 13/16 | 8/16 |
| geo + scripted leader (two stubborn leaders) | 4/16 | 1/16 | 0/16 |
| comply + passive (nobody leads) | 0/16 (timeouts) | 0/16 | 0/16 |

The role-map pattern holds:
- complementary roles succeed;
- stubborn with stubborn fails;
- passive with passive times out.

Two limits are known and are next steps, not migration work:
- scripted leaders with a purely following partner still hit posts (the follower's end swings when only
  one robot steers the bar);
- T8 is hard for the scripts.

A small follow-test smoke (T1 + T4, 6 scenes each) gave comply 0.38–0.50 follow, with the rest "stuck"
(collision or detach before the decision); geo 0.

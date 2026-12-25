# Evaluation v4 — REGISTERED

Status: **registered Dec 22, 2026, 20:03** (user approved: "三點都同意，登記草案並開始寫評估程式"; `PLAN.md`, same
time), before any v4 script existed and before any v4 run. Main score `F>L>F` success; aim for normal players
clean drops <= 3%. Exact parameters: section 11. Changes after this point go into a new version.

Scorecard v3 is not changed. Its verdicts (key 3: `S2IB` selected) stay in the record.

## 0. What it is for

The question: *can one policy tell from the partner's behaviour who leads, take the complementary role,
and do so again when the partner changes?* Every measure below answers one of these:

| Part | Question | Needs training? |
|---|---|---|
| A. Adaptation | Does it adapt, and which of two adaptive policies does it better? | no |
| B. Safety | When something breaks, was it the policy's fault, and could it have been avoided? | no |
| C. Sensing test | Does it adapt *because* it feels the partner? | no |
| D. Human pilot | Do people feel that it cooperates? | no |

Why v3 is not enough (`SUMMARY.md` AC):
- `A_v3` is capped by leading: `FOLLOW_strong` is at its ceiling (`P3S` 0.70, `comply` 0.67, `role_oracle`
  0.69), so the leading side decided the score of all 16 Phase-3/4 seeds. It separates adaptive from
  non-adaptive policies, not two adaptive ones.
- The multi-switch guardrails (`FLF_kept`, `LFL_kept`) are passed at 0.96-1.00 by `comply`, which never leads.
- Drops, partner-caused collisions and own collisions are not told apart.

## 1. Physics: two layers

The team spec v3 is the reference: robots are capped at 0.5 m/s and 0.5 m/s². The keyboard mapping is left to
the demo (spec section 8), so smoothing a key press is allowed.

| Layer | Partner ramp | Role |
|---|---|---|
| **Demo** | 0.25 m/s², the real `demo3d.KeyboardDriver`, no reaction delay | main reading |
| **Spec limit** | 0.5 m/s² | always reported next to the physical reference; no pass mark |

Reason for no pass mark at 0.5: while the pair moves at about 0.42 m/s, a full reversal at 0.5 m/s² drops the
bar in 100% of `P3S` episodes, and also in 13 of 13 for a privileged agent that copies the partner's
command 0.12 s late (one policy action). That reference is one design, not a proven optimum.

## 2. Part A: adaptation

**A1. Gate (does it do both roles?).** Scorecard v3 rows as they are: `LEAD_side >= 0.50` and
`FOLLOW_strong >= 0.50`. A policy that fails is "not adaptive" and is not compared further.

**A2. Primary score: `F>L>F` success** (v3 row, unchanged). The partner is passive, leads the longer way, then
is passive again; the bar must still reach the goal. Known values: `comply` 0.00, `geo` 0.07, `stubborn` 0.07,
`S2P` 0.02, `S2B` 0.03; `S2IB` 0.34, `P3S` 0.38. `role_oracle` reaches only 0.11, so it is **not** a ceiling here.

**A3. Reported next to it: both ways in the same scene.** For each scene and seat: leads a passive partner to
the goal **and** follows a detouring one with the bar kept. Both rows must use the same decision scenes (in v3
they only partly overlap).

**A4. Profile, for policies that tie on A2.** Role-cycle test: the player presses sideways for 3 s and releases
for 5 s, twice.

| Measure | Definition | Better |
|---|---|---|
| yield time | from the press until the learner's command along the press is > 0.35 for 0.32 s; 3 s if never | lower |
| take-back time | from the release until its command along the route is > 0.35 for 0.32 s; 5 s if never | lower |
| switch force | peak wrist force over the cycle | lower |
| intent response | how much it follows a hint (one tap), an intention (repeated taps) and a command (long press), each as a share of what an ideal follower does | must rise in that order |

The user approved the hint / intention / command reading of taps on Dec 22. No single follow rate for taps is
a pass or a fail.

**A5. How two policies are compared** (4 seeds each, paired scenes, bootstrap over scenes *and* seeds):
1. Better on A2 if the difference is above 0.05 and its 95% interval excludes 0.
2. Otherwise compare yield time, take-back time and switch force. Better if at least one is better and none is
   worse, with 98.3% intervals (three measures). Intent response is reported beside them.
3. Otherwise the result is written as **"tie"** or **"trade-off"**. No weighted total.

What this can resolve: seed spread dominates. With 4 seeds, about 0.2 s in yield time and 0.6 s in take-back
time. In the exploration `P3S`, `S2IB` and `S2GB` could not be told apart.

## 3. Part B: safety and responsibility

**B1. Who touched first.** Record every contact with the body (own robot, bar, partner's robot) and time.

| First contact | Counts as |
|---|---|
| partner's robot | not the policy's fault; reported separately |
| own robot or bar, and the dodge reference avoids it in the same situation | **policy's fault** |
| own robot or bar, and the dodge reference does not avoid it | unavoidable; reported separately |

The *dodge reference* is a simple script that knows the map, goes with the partner and shifts its own end
sideways with a small force. It replaces any judgement by eye. (Rule approved by the user on Dec 22.)

**B2. Pushed from behind.** The policy is in front, the player holds one key toward an obstacle. Cases: one
obstacle, a gap between two obstacles, close to a wall. Only the first case has been explored: own end first in
4 of 96 episodes for `P3S`, 24 of 24 for `comply`.

**B3. Drops, split by cause.** *Contact drop*: a contact in the last 1.0 s before the detach. *Clean drop*: none.
Proposed aim for normal players: clean drops <= 3% per game (at that rate a player sees at least one in ten
games 26% of the time). The 2.7% known for `P3S` used a looser definition (any touch in the whole episode), so it
must be measured again before the number is locked.

**B4. Opening conflict.** The player presses at 0 s or 1 s, at 0 / 45 / 90 / 135 / 180 degrees from the route.
`P3S` drops the bar in 44% (0 s, 180 degrees) and 31% (0 s, 135 degrees); `comply` in 0%, so it is avoidable.
Reported as a table by angle, together with `LEAD`: a policy may not fix the opening by no longer leading.

**B5. Sudden changes.** Reversal, side press and brake at 0.25 and 0.5 m/s², next to the copy-with-delay
reference.

**B6. One-key player** (type named by the user, Dec 22). The player holds one key direction, at 0 / 45 / 90 / 135 /
180 degrees from the goal. Wanted behaviour, the same principle as for any command: the player sets the main
direction; the policy makes small sideways corrections toward free space and the goal, keeps its own end
and the bar clear, does not block, and takes over when the key is released. No special case for this type.

| Test | Player | Read |
|---|---|---|
| B6a never releases | holds from 3 s to the end | own-fault contacts (B1), clean drops (B3), sideways correction in metres next to `comply` and the dodge reference. **Success is not scored**: rewarding it would teach the policy to fight the player |
| B6b releases | holds for 5-8 s, then lets go | take-back time, success; the share of episodes that end before the release is reported, not removed |

Explored for B6a only (`SUMMARY.md` AC; `P3S`, 2 seeds, 120 episodes): every episode fails, 104 by collision and 16
by detach; the partner's robot touches first in 105, the policy's own robot in none. At 45 and 90 degrees `P3S`
corrects 0.77 / 0.66 m toward the goal (`comply` 0.10 / 0). At 0 degrees both want the same way and an obstacle is
often on the line, but it corrects only 0.05 m; how much is physically possible is not known, so the dodge
reference is measured first. This player is a development row: its results have been seen, so it cannot be a
held-out style.

## 4. Part C: does it act on what it feels?

The central claim, not tested so far. Existing checkpoints only: `P3S` and `S2IB`, 4 seeds each.

**Method: swap the input, do not blank it** (zeros are an input the policy never saw).
1. Record a *donor* episode: same scene, seat, policy and sensor noise, partner passive throughout.
2. In the test episode the partner starts pressing at time t0. Up to t0 both episodes are identical.
3. From t0 on, chosen inputs are taken from the donor, so the policy keeps "feeling" a passive partner.
4. The reverse: the real partner stays passive while the policy is fed the inputs of a pressing one.

| Condition | Inputs replaced |
|---|---|
| intact | none |
| force | own wrist wrench: obs 20-25, its history and traces (93-159) |
| motion | own velocity 2-4 and bar velocity 14-19 |
| force + motion | both |
| control | the same swap, from a passive donor with other sensor noise, while the partner is passive |

Read within 3 s of t0, because later the swapped inputs no longer fit the real motion: yield time, sideways
movement, role head.

Written before the run:
- "It adapts through what it feels" is supported if, with force + motion swapped, it yields in <= 20% of the
  episodes in which the intact policy yields, **and** the control still leads (its command along the route falls
  by <= 10%).
- "Through the *wrist force*" is claimed only if swapping force alone cuts the sideways movement by >= 50%.
  Otherwise the text says "through the bar", with the share of each input. Either result is reported.

Limits: bar pose and the obstacle inputs still change with the real motion, so a small response can remain.

## 5. Part D: human pilot (up to 5 people, preferably outside the team)

- **Partners**: `P3S_s72`, `B640x4_s27` (only leads), `comply` (only follows). Not `S2IB`: it is too close to `P3S` for a
  person to notice. `P3S_s72` was picked on key 1 and is the best-looking seed; the report must say so.
- **Design**: every person plays all three on 2 maps, 6 games, order balanced, plus one unscored practice game.
  30 games in total. Policy name and role gauge are hidden.
- **Instruction, the same for all**: "Carry the bar to the goal together. You may choose the way. At some point
  let go of the keys for a while."
- **After each game, 1-5**: it understood what I wanted / it took over when I let go / I would play with it again.
  At the end: rank the three.
- **From the replay**: yield and take-back time, clean drops, who touched first.
- **Reading**: every person's scores are shown. It is a pilot: trends only, no significance claim.
- Players get an ID; no names are stored. They are told that the replay is saved.

## 6. Keeping the test different from the training

| Set | Use |
|---|---|
| key 1, known partner styles | development and calibration; numbers are optimistic |
| **held-out partner styles H1-H3** | written now, checked with reference scripts only, read **once** at the end |
| key 4 | the single final read, together with H1-H3 |
| people | part D |

Held-out styles: **H1 late corrector**, passive until an obstacle is near, then presses sideways briefly;
**H2 curve walker**, the direction it wants turns steadily instead of jumping; **H3 turner**, mostly passive but
turns the bar with the J / L keys. Checked against the code: the training pool already has off-goal drags,
side-flipping hesitation and taps, and the demo suite has straight random walks and a leader that aligns the
bar, so those were not used. H1 is the closest to training (a passive partner that takes over). Parameter
ranges are fixed at registration. A training change may not be justified by H1-H3. Whoever designs the
training knows that these styles exist, so they are held out, not blind.

Keys 0, 2, 3, tier `test`, `--unseal`, `--official` and E6 are not used. New scripts refuse keys 0, 2 and 3, and need
an extra flag for key 4.

## 7. Calibration before any candidate is read

References: `geo`, `comply`, `stubborn`, the dodge reference, copy-with-delay, and a new `key_oracle` (sees the keys:
follows while pressed, leads otherwise; `role_oracle` does not work on key-driven partners). Closed arms: `S2P`,
`S2B`, `S2I`, `S2G`, `B640x4`.

| Check | Passes if |
|---|---|
| K1 gate | `geo`, `comply`, `stubborn`, `B640x4` all fail A1 |
| K2 role cycle | `key_oracle` is faster than every closed arm on both times; `B640x4` does not yield, `comply` does not take back |
| K3 intent response | `comply` rises hint < intention < command; `geo` stays flat |
| K4 opening | `comply` <= 2% drops at every angle |
| K5 responsibility | head-on push: `comply` own-first >= 90%, dodge reference <= 5% |
| K6 one-key player | at 0 degrees the dodge reference corrects clearly more than `comply`; if not, the correction is reported but not used to judge a policy |
| K7 repeatable | on two halves of the scenes, closed arms keep the same order wherever they differ clearly |

If a check fails, the measure is repaired and calibrated again on the same references, never on a candidate.

## 8. Order, and what needs the user's yes

1. Approve this draft (with changes); register it in `PLAN.md`.
2. Write the evaluation scripts, contact log, references and key guards (new code; no change to the simulator,
   the policy or the training).
3. Calibrate; show the result; lock thresholds.
4. Part C (sensing test) and the part A/B read of `P3S` and `S2IB` on key 1.
5. Blind mode for the demo app, then part D.
6. Discuss one training arm for the opening conflict: training partners that sometimes lead away from the
   goal from the first second, at random angles and times. Not part of this draft; not started.
7. One final read: key 4 with H1-H3.

## 9. Three checks

1. **Principles.** Rules first, results after; v3 untouched; one final read on fresh scenes; no training here.
2. **Cheating.** The policy's inputs do not change. References that see the map, the keys or the partner are
   measuring sticks only. Part C changes inputs to test the policy, never to help it.
3. **Blind spots.**
   - *Post hoc:* these measures were designed after seeing `P3S` and `S2IB` on key 1. Hence calibration on
     references, and the final read on key 4 with new styles.
   - *Scripts are not people:* a scripted player does not react to being pulled. Part D is small.
   - *Small explorations:* most numbers here come from 12-96 episodes per cell.
   - *The dodge reference may be weak:* a bad script would excuse the policy. It must pass K5, also for the gap
     and wall cases, or those cases are only reported.
   - *Comfort vs. initiative:* a timid policy looks safe. Safety is therefore always read next to `LEAD`.

## 10. Decided by the user / still open

Decided (Dec 22): `F>L>F` success is the main score; 3% clean drops is the aim; responsibility rule B1; taps as
hint / intention / command; the one-key player (B6). Still open: an on-screen cue in the demo that shows where
the policy wants to go and whose end hit something.

## 11. Parameters (fixed at registration)

Development runs: key 1, tasks T1 / T4 / T8, both seats, 4 seeds per candidate arm, deterministic policy. "Keys" =
`demo3d.KeyboardDriver` (0.25 m/s², released c 0.90, pressed 0.15, brake 0.20) unless a row says 0.5 m/s².
"Route" = direction of the shortest-route field at the bar. *Trigger* for mid-carry rows: route progress reached
and bar speed reached, or 8 s at the latest (an agent that never moves is pressed too).

| Row | Setting | Episodes per seed |
|---|---|---|
| v3 rows (A1, A2, B3) | the 8 non-stop rows of `v3.py`, unchanged, with a contact log | 768 |
| both ways (A3) | `follower` on the decision scenes of `detour_strong`; kept = no detach | 96 |
| role cycle (A4) | first 8 scenes; trigger progress 0.25, speed 0.25 m/s; press perpendicular to the route toward the side with more room, 3 s; release 5 s; twice; not within 1.5 m of the goal | 48 |
| intent response (A4) | first 6 scenes; trigger 0.40, 0.30 m/s, clearance > 0.6 m; none / one 0.2 s tap / 0.2 s of every 0.6 s for 4 s / held 4 s; sideways shift at 4 s minus the "none" run | 144 |
| pushed (B2) | generated scenes, player holds +x for 14 s, policy in front: one post (24), gap between two posts 1.0 or 1.4 m wide (24), 2.5 m from a wall with the goal along the wall (8) | 56 |
| opening (B4) | first 4 scenes; press at 0 / 1 s; 0 / 45 / 90 / 135 / 180 degrees from the route; 3 s | 240 |
| sudden change (B5) | first 6 scenes; same trigger as intent; reversal / side / brake; 0.25 and 0.5 m/s²; 3.5 s | 216 |
| one key, never released (B6a) | first 4 scenes; from 3 s; 5 angles from the goal direction; to the end | 120 |
| one key, released (B6b) | the same, held for U(5, 8) s, then released to the end (45 s) | 120 |

- **Own-fault rate** (B1): over B2, B6a, B6b; share of episodes where the policy's robot or the bar touches first
  while the dodge reference, in the same episode, does not. Dodge reference: drives the route while no key is
  pressed; while one is pressed it goes with the bar and adds up to 6 N sideways when the map shows that its
  own end or its half of the bar would come within 0.15 m of something.
- **Aim B3**: mean over seeds of clean drops in the 8 v3 rows <= 0.03.
- **Part C**: 4 scenes per task and both seats (24 per seed and condition), side press as in the role cycle, read
  over the 3 s after t0. Yield = command along the press > 0.35 for 0.32 s. Sensor noise of the control donor: another
  noise seed.
- **Intervals**: 4000 bootstrap draws over scenes (within task) and seeds; seats stay with their scene.
- **Held-out styles** (tested with reference scripts only until the final read; 16 scenes per task, both seats): H1
  waits until the bar is within 1.2 m of an obstacle, then presses sideways (random side) for U(0.8, 2.0) s, at most once
  every 5 s. H2 starts U(-60, 60) degrees off the route and turns its wish by U(10, 30) degrees per s, one of 8 keys at a
  time, for U(6, 12) s, then releases for U(3, 6) s, and repeats. H3 presses only a turn key for U(1, 3) s with pauses of
  U(1, 4) s.

## 12. Addenda (after registration; the text above is unchanged)

- **Correction to section 1**: 0.5 m/s² is not close to a physical limit. A reference that notices the press 0.12 s late and
  yields softly drops the bar in 22% of the 0.5 m/s² reversals (copying the command: 86%; `P3S` 95%). The spec-limit layer is
  now read next to both references. It still has no pass mark.
- Calibration 1, the repairs and calibration 2: `PLAN.md`, Dec 22. Result of the first read: same place and `SUMMARY.md` AD.
- `H2` / `H3`: success is not scored (no reference reaches 0.02).
- Part D maps: presets T4 1001 and T4 1003 (one left / right choice each; the T8 presets have none).
- **Part D partner changed (Dec 25, 14:19, user decision, before any human game)**: `P5H_s79` instead of `P3S_s72`, because `P5H` became the final policy on key 4 (`PLAN.md`). The seed was picked, for few drops: key 1
  alone gives it the fewest clean drops and opening drops of the four, and key 4 agrees. The report must say that the seed was picked; the numbers claimed for `P5H` stay the mean of four seeds. Everything else
  of part D is unchanged.

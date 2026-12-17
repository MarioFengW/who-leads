# carry3d results that still matter (as of Dec 17, 2026 ~00:45 Taipei)

Two simulated robots (Movers) carry one Bar to a goal without talking (MuJoCo, IPPO). Terms: `GLOSSARY.md`.
Every number traces to a ledger id in `runs/ledger-co-carry-lab.jsonl` (archive of co-carry-lab
`docs/runs/ledger.jsonl` @ c68431a) unless another source is named.

**Evidence tags.** **[locked]** = frozen code and robots, rules and bar written before data, fresh key.
**[prereg]** = eval-only test with a rule written before data, not a full locked test.
**[dev]** = gate or dev-key number (1 seed unless it says otherwise). Dev numbers are never claims
(lesson 0018). One-Post gate numbers are "BLOCKED x/32, CLEAR y/32" and are about ±10 points noisy.

## 0. The story in five lines
1. Pairs trained together invent a private, seed-arbitrary habit (which side of an obstacle) and clash with
   strangers. Seen on three tasks: Pillar (old repo), Open Floor, One-Post Floor.
2. With no tie to break (Open Floor), strangers already manage (84–100%); both locked tests of our methods lost.
3. With a post, strangers fail (17% with a stranger vs 49% with itself) — and, newest, two seeds of one recipe
   often cannot even carry the Bar together before the post (cross-follow test).
4. Robots do not read a push through the Bar as a signal unless trained to, and side-told training worked in
   only one of three seeds.
5. No trained-in design has a reliable stranger gain yet. The large gains all come from fixing the side clash
   by hand (mirroring one partner: 20% → 84%, Pillar).

## 1. Open Floor (no obstacle)

| Result | Numbers | Tag |
|---|---|---|
| Plain strangers already strong | Never-met plain pairs 84.3 and 97.2 (two groups of 8, ok25) | [locked] LT2 |
| Locked test 1: blind practice (A1lr6) vs plain twin (A0lr6) | gains per seed +15.2 / −9.3 / −11.0 / +27.2 pp; 1 of 4 seeds ≥ +20 → **NO WIN** | [locked] co-carry-lab `dev/openfloor:docs/runs-dec16/zoo-results.md` @ 0d023c4 |
| Locked test 2, Q1: symmetric brain vs plain | sym groups 92.3 / 99.8 (bar ≥ 95 both); sym − plain −4.9 never-blind (bar +15), +15.5 blind practice (bar +6); blocked permutation p = 0.297 (bar < 0.01) → **Q1 LOSS** | [locked] `runs/locked-test-2/score.md`, ledger `LT2_locked` |
| Locked test 2, Q2 (description only): partner pool vs plain blind practice | 97.2 vs 88.5 (+8.7; +5.0 vs never-blind strangers, +12.4 vs blind-practice strangers) | [locked, description only] |
| Symmetric + blind practice was near perfect | 99.8, worst pair 97.6 — a pattern, not a claim | [locked, description] |
| Failures come from a few weak robots, not bad luck everywhere | light rows in the LT2 pair matrix | [locked, description] |
| Judging on the 4 practice partners misleads | symmetric +18 to +28 there vs +1.4 on fresh partners (30%-blind); plain 71 → 97 on fresh seeds | [dev] `FZ_sym_falsifier` |
| Partner pool (no memory) | +12.7 vs plain 6M on 9 falsifier partners (LOO +11.1..+14.5) | [dev] `FZ_pool_nomem` |
| Pool add-ons | pool + symmetric +2.0 / +0.7 (bar +3); pool with mixed families +3.9 / −3.5 (bar +5) → not continued | [dev, 2 seeds] `EV_pool2M_sym_vs_nomem`, `MPool_mix_*` |
| FCP (practise with own past saves) | +16.5 at 3M, faded to +4.2 / +9.9 at 6M (bar +10) | [dev] `FCP0_s0`, `FCP1_s0` |
| One scripted stubborn ("habit") practice partner | 34.7% with real strangers (pool robots 82.6–90.8) | [dev] `FZ_scripted_habit` |

**Memory on Open Floor — no gain where reacting suffices** [dev]:
- Recurrent brain learns slower (53% vs 98% of training trips at 5M) and ends worse (74–96% vs 100%); it does
  use its memory (wiping it costs 15–32 of 144 trips).
- Memory across 3 trips with the same habit-driven partner (also larger memory, fresh start, extra passes):
  trips 2–3 at most 2 of 96 better than trip 1, and no better than with memory wiped (bar +10) (`MP_b3m64_s0`).
- Control without memory but told the partner's habit: 94–97% early — the information is worth having; the
  memory robots did not learn to extract it.
- "Room for memory" deadline test: knowing the habit vs reacting through the Bar −1 to +8 points (bar 30).
- Not yet tried on the post, where the side must be chosen before contact and memory may matter.

## 2. One-Post Floor: learning to get round the post

All [dev]: dev gate at 10M robot-steps unless noted, one seed per row; side = which side BLOCKED passes take.

| Recipe | Seed 0 | Seed 1 | Seed 2 | Side habit |
|---|---|---|---|---|
| R3 (old reference) | 12 / 26 | — | — | one side |
| plain75 (user's recipe, `OPu_big75r`) | 23 / 30 | 11 / 31 | 22 / 32 | s0 right only, s1 left lean, s2 both |
| big85 | 23 / 31 | 26 / 27 | — | s0 both, s1 left lean |
| sym75 (symmetric brain) | 23 / 31 | 27 / 31 | (s2 planned) | both sides every gate (left 33–35%) |
| maug75 (mirror augmentation) | 21 / 27 | killed at 8M: 3 / 31, falling | — | 82% right |
| st50 (side-told) | killed 8M: 16 / 32 | killed 8M: 9 / 31 | — | right only |
| stsym (side-told + symmetric) | 27 / 32 | 16 / 29 (failed 8M bar) | — | both |
| pgf (goal-line view, 50% recipe) | 27 / 32 | 19 / 32 | — | left only (both seeds) |
| pgf75 (goal-line view + 75%) | **32 / 32** (docking 31/32) | 14 / 32 (failed 8M bar) | — | s0 right only, s1 left only |
| continued to 16M | `OPc85_s0` 29 / 31 | `OPc85_s1` 20 / 30 | `OPpgf_c` 31 / 32 | right / both / left |

- Symmetric brains are far ahead early: 38% and 56% BLOCKED at 5M vs 3–13% for plain.
- 8 cm docking is weak for two-sided robots (sym75 10/32 and 19/32 BLOCKED) vs pgf75 s0 31/32.
- The bottleneck was *what the robots practise* (blocked share), not learner settings. Tuning the learner
  (entropy, learning rate, KL caps, fewer epochs, soft end cost, near-post starts) stayed at 0–11 of 32 BLOCKED;
  other learners: critic sees both robots (`OFm_mappo`) 7/27, self-imitation (`OFsil`) 14/23, one network for
  both robots (`OFc6_central`) 4/16 — so it is not a two-brain coordination problem.
- 100% blocked practice: BLOCKED 16 but CLEAR collapses to 6/32 (`OPu_big100`). 75% is the sweet spot so far.
- Carrying and steering are not the problem: given a waypoint beside the post, robots that never saw the post
  go 0 → 21/32 BLOCKED (`P1b_waypoint`). The problem is choosing and holding a side from the post input.
- Training is fully deterministic per seed (`OFbig75r_ms3` reproduced seed 0 exactly).

## 3. Why BLOCKED success plateaus below ~90% (`EVplateau`, 256 + 256 trips per robot) [dev, eval only]
- BLOCKED 253 / 238 / 208 / 212 / 188 of 256 for OPpgf75, OPc85_s0, OPu_big85, OPu_big75r, OPsym75_s1.
- 90–97% of failures are crashes into the post.
- **Each plain robot has one bad travel direction**: goal ahead for OPu_big75r / OPu_big85 (51% fail at 0–30°),
  goal behind for OPsym75_s1 (62% at 120–150°), worst when the post is 0.7–1.1 m from the start; the pair turns
  the Bar to point at the post and the leading Mover hits it.
- The **goal-line view (pgf) removes the bad direction** (0–7% fail in every bin) — but pgf75 seeds scored 32
  and 14, so it does not reliably fix BLOCKED across seeds. Longer training shrinks the bad cell (OPc85_s0 49 → 17%).
- Ruled out: grip loss, time limit, impossible scenes, side habit, post size.
- **The 32-trip gate is ±10 points noisy**: rank on ≥ 128 trips and ≥ 2 seeds.
- The physics is exactly front/back symmetric (180° twin test matched to 1e-13); `--mirror-aug` flips only
  left/right, so it cannot cover this hole.

## 4. Strangers on the post
| Result | Numbers | Tag |
|---|---|---|
| Cross-play of 6 good robots | self-play BLOCKED 49% / CLEAR 96%; strangers 17% on average; opposite strong habits 23% / 89%; same habit 30% / 63%; two seeds of plain75 4–12 of 64 BLOCKED; best stranger pair 45% (both prefer right) | [dev] `EVcross_onepost` (key 20261931) |
| Failures beyond the side choice | stranger pairs often stall near the goal and lose CLEAR scenes | [dev] same |
| **Cross-seed follow test** (OPstsym × OPstsym_s1) | rule outcome "too few passes" (14 and 20 passes < 40). Strangers: 84–89% of trips never pass the post (Bar stalls or crashes, median 0.95 m travelled), also with both told or none told. Twin s0 follows its told side in 76.5% of passes; twin s1 50.4% (coin flip) | [prereg] `EVcrossfollow`, `runs/cross-follow/PREREG.md` |
| Stranger zoo (16 robots, 7 recipes) | **running**; rule fixed before data | [prereg] `runs/stranger-zoo/` |

Reading: basic joint carrying does not transfer across seeds of the same recipe, before any side question.
This is why the user made "carry with strangers" step 1 of the new design (`findings/read-and-insist-brain.md`).


**Stranger zoo FINAL (Dec 17 01:38, `EVzoo1`, key 20261999, 14 robots, ~30,500 trips; rule as pre-registered):**
every recipe "no clear difference" vs plain75. Recipe scores (BLOCKED with strangers): pgf75 31.8, pgf 31.4, big85
30.0, stsym 29.6, sym75 28.6, plain75 27.4; seed spread inside recipes 6–24 points >> recipe gaps 1–4. Self-play
38–100% vs strangers 14–40%. **Seed family dominates:** different recipes sharing seed 0 score 61% together, seed 1
33%, different seeds ~20%, same recipe different seeds 24.5%. Stranger BLOCKED failures are mostly crashes (53–75%),
half before the post. Tables and plots: `runs/stranger-zoo/` (`tables.md`, `pair_matrix.png`, `recipe_ranking.png`). [dev, eval only]

**Pool-base final test (Dec 17 ~16:55, `EVpool1`, key 20261718, 64 BLOCKED + 32 CLEAR per order, both orders; rule
`runs/pool-base/PREREG.md` + `ADDENDUM-1.md`): verdict MIXED.** BLOCKED success with 7 unseen-family strangers:
POOLsym_s11 49.4% (scene bootstrap 95% 41-58%), POOLsym_s12 39.5% (32-47%); plain baselines OFbig75r_s1 19.9%,
OPu_big75r_s2 25.2%. Both learners are above both baselines (about 2x), neither reaches the 50% works bar, neither
falls to the 37% fail bar. Seen-family partners 51% / 46%. CLEAR with strangers 59-100%. Self-play BLOCKED 77% / 55%.
Stranger failures are still mostly crashes (split before the post). Full tables: workbench
`poolsym-eval/results/score.md`. [prereg]

## 5. Touch as a signal (push tests and side-told training)
| Result | Numbers | Tag |
|---|---|---|
| Plain robot ignores a sideways push | OPu_big75r: left-pushed trips passed left 3% (mild) / 8% (strong); strong push success 56 → 33/64, crashes 8 → 31 (drifts left, swings back into the post) | [dev] `EVnudge_big75r` |
| Symmetric brain, no side-told training | push shifts the side share by up to ~25 points among remaining passes, mostly by knocking trips into the post (strong push −16 successes of 128) | [dev] `EVnudge_OPsym75_s1` |
| Side-told + symmetric (OPstsym) | push moves the side choice 8–19 points with almost no crash cost; 80–90% of scenes keep their own choice | [dev] `EVnudge_OPstsym` |
| Plain side-told (st50, 2 seeds) | told "left", pair went left in 5–9% of trips; both killed at 8M by their bar | [dev, 2 seeds] `OPst50_s0/_s1` |
| OPstsym (seed 0) follows | told side 60% / 63% of passes at 8M (bar met just), 77% / 67% at 10M; both told 91%; gains mostly in near ties | [dev] `OPstsym`, `OPstsym_st10M` |
| OPstsym_s1 does not | 44% / 57% at 10M; told input has no visible effect | [dev] `OPstsym_s1` |

Reading: robots do not take a push as an instruction; side-told training produced following in 1 of 3 seeds,
and that following did not survive pairing with another seed (§4).

## 6. Corridor (8 x 2.2 m, post near the centre) [dev]
- From scratch: `CR_s0` 28/64 at 10M, west-bound only (east 0/32, stalls at the south wall); `CR_s1` learned
  nothing by 6.4M (killed).
- Warm-started from a One-Post robot: `CR_warm` 63/64 (passes on its right every time, even on the narrow side);
  `CR_warm_s1` (from the left-leaning `OFbig75r_s1`) 64/64, passes on its left every time.
- So the habit carries over, and the two are a ready-made opposite-habit stranger pair for the corridor (not yet
  cross-played as far as the ledger shows).

## 7. Pillar task (Dec 12–14, old repo `rpl-bimanual-chunk-commitment`), only what still matters
Source: co-carry-lab `docs/findings/RESULTS.md` @ c68431a (and the reports it cites).
- Stranger gap: own pairs 95%, cross pairs 11% (4 plain teams). [dev]
- Every learned team (31) goes the same side of the pillar at every offset; the pillar cue was tiny in the
  observation (±0.024 input units). Even with the pillar moved 0.35–1.15 m into the habitual lane, 4 of 5 teams
  kept their side and collided (exploratory) — the habit is an open-loop route.
- **Mirror proof (causal):** running one robot in the exact mirrored world lifts opposite-habit pairs 20% → 84%
  (wide check, all 8 assignments, fresh seed: 13% → 71%) and drops same-habit pairs 75% → 16%. [prereg, fresh seed]
- Partner-prediction head ("Playbook", 0.5 s ahead): no stranger benefit, twice (30% vs plain 33%; with
  opposite-habit strangers 22% vs 10%). [dev, 3 seeds]
- Role-mix shared brain: scripted partners 98% vs 9%, learned strangers 8% vs 16%. [dev]
- Test-time side adapter 37% → 60% and a shared side rule 36% → 67% held on pre-registered fresh seeds, but the
  user rejected both as pillar-specific, hand-made conventions. Two adapters together fail (30–32%).

## 8. Valuable failures (what each taught)
| Tried | What happened | Lesson |
|---|---|---|
| Choosing a method on its practice partners | Open Floor symmetric +18–28 there, +1.4 fresh | Never pick on the robots you test with; fresh seeds only |
| Memory of the partner (6 variants, Open Floor) | no gain | Reacting through the Bar suffices without a tie |
| Blind practice, FCP, scripted stubborn partner | no gain over 4 seeds; FCP faded; scripted 35% | Varying the partner alone did not make better partners for strangers |
| Sideways push at start | followed 3–8%, crashes 13% → 48% | Touch is not a signal unless trained |
| Side-told training | 1 of 3 seeds follows; not across seeds | Following learned with a twin can be a private handshake |
| 100% blocked practice | CLEAR collapses to 19% | Keep easy trips in practice |
| Learner-setting tweaks (~25 runs) | all 0–13 BLOCKED | Change what is practised, not the optimizer |
| Mirror augmentation alone | stays one-sided; seed 1 collapsed | Augmentation ≠ enforced symmetry |
| Partner-prediction head, role-mix, adapters (Pillar) | no gain / task-specific | Prediction alone does not help; hand rules are not the goal |
| Stacking hidden goal + noise + narrow doorway on day 0 (Hidden-Goal Doorway) | 0/60, task dropped Dec 15 | Easy baseline first (lesson 0052) |

## 9. Candidate poster story (open; the zoo decides)
"Strangers work on an open floor but fail at a post because each robot picks a lucky side — and two seeds of
one recipe often cannot carry together at all. Can a symmetric brain plus a partner pool and a learned reading
of the Bar fix it?" Fits the team's **Form 2 (symmetric convention)** in `../../README.md`; the push tests and
side-told results bear on **Form 1 (rigid authority)**.

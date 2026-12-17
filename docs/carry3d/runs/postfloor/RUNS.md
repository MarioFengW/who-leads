# Post Floor runs: table, guesses and bars (written before any data, Dec 17 ~04:00 Taipei)

Plan: `PLAN.md` (same folder). User OK Dec 17 ~03:45: waypoint bonus paid at success only (option b), keep the
12.5% -> 80% ramp of the in-the-way share, one quick check run, then a batch of up to ~10 runs across hosts.
Bars below are fixed; an override by the user is written next to the unchanged bar.

Recipe R = `--task postfloor --symmetric --post-goal-frame --both-informed-frac 1.0 --gamma 0.998 --trip-progress
--route-progress --route-margin 0.70 --robot-steps 10000000 --lanes 16 --n-steps 4096 --batch-size 16384
--eval-modes both --torch-threads 4 --blocked-share 0.125 --blocked-share-ramp 8000000 --blocked-share-final 0.8`
(launched with `scripts/carry3d/run_remote.sh ID CORES ...`: nice 19, taskset of 15 cores, 2 runs per host).

## 0. Quick check run (code check, not a result)
| Run | Host | Args | Pass bar (all must hold) |
|---|---|---|---|
| PFcheck_wp5 | ws4 | R + `--waypoint-bonus 5 --seed 99 --robot-steps 400000 --blocked-share-ramp 250000` | ends with exit 0; `progress.csv` `scene/blocked_frac` near 0.125 in the first rows (one row: about 0.0-0.35) and 0.65-0.95 in rows after 250k steps; `waypoint/<case>_n` present for end0 / end1 / both / none; end-of-run eval has rows for all 4 cases; saved `vecnormalize.pkl` records waypoint `pay_on = success` and task postfloor; speed measured (robot steps per second). Learning is not judged. |

Guess: passes; about 1,000-1,500 robot steps per second without numba. If it fails, fix the code and rerun the check
before any batch launch.

## 1. Batch (launch only after the check passes; at most one launch per host per 5-minute mark)
| Run | Host, cores | Args | Why |
|---|---|---|---|
| PF_base_s21 | ws2, 0-14 | R `--seed 21` | crux of the new task; plain partner |
| PF_base_s22 | ws3, 0-14 | R `--seed 22` | second seed |
| PF_base_s23 | ws4, 0-14 | R `--seed 23` | more plain partners for the later pool |
| PF_base_s24 | ws6, 0-14 | R `--seed 24` | (practice vs held-out split decided later, by seed) |
| PF_wp5_s25 | ws2, 15-29 | R `--waypoint-bonus 5 --seed 25` | does a robot pass its own spot and still finish? |
| PF_wp5_s26 | ws3, 15-29 | R `--waypoint-bonus 5 --seed 26` | second seed |
| PF_wp12_s27 | ws4, 15-29 | R `--waypoint-bonus 12 --seed 27` | firmer partner (wants its side more) |
| PF_wp12_s28 | ws6, 15-29 | R `--waypoint-bonus 12 --seed 28` | second seed |
| PF_wp1_s29 | ws7, 0-14 (after the POOLsym final test) | R `--waypoint-bonus 1 --seed 29` | gentle partner |
| PF_wp1_s30 | ws8, 0-14 (after the POOLsym final test) | R `--waypoint-bonus 1 --seed 30` | second seed |

The B = 1 / 5 / 12 runs build partners of different firmness for stage 4-5; they are not a ranking of B.

### Guesses (one line each, before data)
- PF_base: expect self-play BLOCKED success >= 50% at 10M (end-of-run eval, both informed); if < 10% and flat at
  3M, the bigger floor / larger posts are too hard at this budget (step back: smaller posts or a shorter trip first).
- PF_wp5: expect single-holder hit rate >= 60% with success within 10 points of PF_base at 10M; if hits stay near
  the matched probe's rate, the robot ignores the spot (bonus too small or input unused).
- PF_wp12: expect higher hit rate than wp5 and maybe a few points lower success; if success falls > 20 points below
  PF_base, the bonus is pulling the bar off the route even with pay-on-success.
- PF_wp1: expect hit rate between the probe's and wp5's; if equal to the probe's, B = 1 is too weak to matter.

### Bars
- 10-minute bar (each run): keep unless it crashes, logs NaN, or has no finished trips; kill only that run's printed,
  non-empty process list.
- 3M bar (about 1 h in): if a run's training success (all trips) is < 10% and flat over its last 1M steps, stop that
  run and bring the user the trajectory plots of 4 random rollouts (no automatic relaunch).
- 10M bars: the guesses above, read from the end-of-run eval. No ranking from these runs alone: ranking needs >= 2
  seeds and >= 128 test episodes per arm (`onepost_eval --task postfloor`, key 20261717, all waypoint cases), run
  after training. The final test key is not used until a pre-registered test.

## Results
(fill after data; never edit the bars above)

Read Dec 17 ~16:50 Taipei. All 8 batch runs and the check run ended `done (exit 0)` (06:00-06:27). PF_wp1_s29/s30
were not launched. End-of-run eval = self-play, both informed, 16 BLOCKED + 16 CLEAR per waypoint case, the same
16 scenes in every case (so the 4 waypoint rows of a run are not independent samples). Nobody watched the runs.

**Check run PFcheck_wp5:** exit 0; blocked share 0.30 -> 0.83 after the 250k ramp; `waypoint/<case>_n` present;
eval rows for all 4 cases. Passed (learning not judged: 0/128 at 400k steps, as expected).

**3M bar:** not triggered. Training success over all trips at 2-3M was 5-28% and rising in every run
(e.g. PF_base_s22 1% -> 5% -> 12% at 1-2 / 2-3 / 3-4M).

| Run | End eval BLOCKED success (per case: end0/end1/both/none) | CLEAR | Training BLOCKED success, last ~1M |
|---|---|---|---|
| PF_base_s21 | 10/16 | 16/16 | 61% |
| PF_base_s22 | 10/16 | 15/16 | 70% |
| PF_base_s23 | 13/16 | 16/16 | 73% |
| PF_base_s24 | 13/16 | 16/16 | 80% |
| PF_wp5_s25 | 15/15/15/15 of 16 | 16/16 | 94% |
| PF_wp5_s26 | 16/16/16/16 | 16/16 | 96% |
| PF_wp12_s27 | 9/9/9/8 | 16/16 | 58% |
| PF_wp12_s28 | 10/7/7/8 | 16/16 | 68% |

Waypoint hit (end eval, BLOCKED): holder hit = hidden probe hit in the "none" case in every run (wp5: 8/16 vs 8/16
both seeds; wp12: 5 vs 4, 6/3 vs 5). Training logs agree at every stage (e.g. PF_wp5_s25 at 9-10M: holder 39% / 29%
vs hidden probe 32%). Note: `waypoint/<end>_probe_hit` in the end0/end1 rows is the holder's own spot by
construction (`Waypoints.probe`), so the chance level to compare with is the "none" row only.

Rollout check (dev eval `EVpfdev`, PF_wp5_s25, key 20261717, 32 scenes, cases end0/end1/none, plot
`$WORKBENCH/scratch/who-leads/pf-results/plots/wp5_s25_4scenes.png`): in all 16 BLOCKED scenes the Bar passes the
post on the same side in all three cases; in 7 of 16 it passes on the side opposite the spot. Paths in the three
cases lie on top of each other.

Against the guesses (bars unchanged above):
- PF_base: **pass** (expected >= 50% BLOCKED at 10M; got 62-81%, 4 of 4 seeds).
- PF_wp5: **fails the hit part, by its own "if" branch**: hits equal the hidden probe's rate, so the robot ignores
  its spot. Success is not lower than PF_base (15-16/16; no ranking: 2 seeds x 16 scenes).
- PF_wp12: **same failure** (hits = probe). Success 50-56% vs PF_base 72% pooled: about 16-22 points lower, at the
  ">20 points" line; with 16 scenes this cannot be told apart.
- PF_wp1: not run.

## 2. Continuations (user, Dec 17 ~17:10: "continue the ones that are promising"; written before data)
Checkpoints are not resumable (lesson 0014), so each continuation is a new run warm-started with `--init-from` (weights
and normaliser; fresh optimizer). Chosen by the last-2M trend at the fixed 80% in-the-way share (training BLOCKED
success per 0.5M, 8.0 -> 9.5M): PF_base s21 .42->.63, s22 .56->.71, s23 .54->.76, s24 .51->.84 (still rising ~+10
points per 0.5M). Not continued: PF_wp5 (flat at ~96%), PF_wp12 (ignores its spot; waypoint models cannot be
warm-started yet), POOLsym (+1-2 points per 0.5M; left for the user to decide).

| Run | Host, cores | Args |
|---|---|---|
| PF_base_s21c | ws2, 0-14 | R without the ramp (`--blocked-share 0.8`), `--robot-steps 5000000 --seed 21 --init-from runs/who-leads/PF_base_s21` |
| PF_base_s22c | ws3, 0-14 | same, s22 |
| PF_base_s23c | ws4, 0-14 | same, s23 |
| PF_base_s24c | ws6, 0-14 | same, s24 |

Guess: expect training BLOCKED success >= 85% by +5M (end-of-run eval BLOCKED >= 13/16); if it stays flat at the
10M level (60-85%) within the first 2M, the plateau is near, as on One-Post (`RESULTS.md` §3), and more steps are not
the lever. A dip in the first ~0.5M is expected (fresh optimizer) and is not a failure.
Bars: 10-minute bar as in §1 (crash / NaN / no finished trips). No other kill bar.

**Result (Dec 17 18:05-18:08, all exit 0):** training BLOCKED success over the last ~6 logs 90 / 91 / 95 / 97%
(s21c-s24c; at 10M it was 61-80%); end-of-run eval BLOCKED 12 / 13 / 16 / 16 of 16, CLEAR 16 / 15 / 16 / 16.
Guess (>= 85% by +5M) **met**: more steps were the lever; the plateau is not yet reached at 15M total. These four are
now the best plain Post Floor robots (candidate frozen partners later).

## 3. Waypoint crux test + hidden-spot test (user OK Dec 17 ~17:15: "waypoint crux test sure, please run it; hidden spot as well"; written before data)
Why: in §1 every waypoint robot ignored its spot (hits = hidden-spot chance; same passing side with or without a
spot), yet PF_wp5 reached the goal more often than PF_base. Two questions, one run pair each.

**Crux (same spot):** "if BOTH robots see the same spot, they pass it." New waypoint case `same` (both ends hold the
matched spot; each end that hits it is paid B at success). If they pass it, the reward and input work and the hard part
is a partner that does not know; if they still ignore it, the input/bonus itself is not learned.
**Hidden spot:** PF_wp5's exact setup with slot 6 kept at 0 for both ends (`--waypoint-hidden`): the bonus is paid but
nobody sees the spot. Tests the user's idea that wp5 learned better from lucky hits (a route hint), not intention.

| Run | Host, cores | Args |
|---|---|---|
| PF_same5_s31 | ws7, 0-14 | R + `--waypoint-bonus 5 --waypoint-shares` same 0.75 / none 0.25 `--seed 31` |
| PF_same5_s32 | ws8, 0-14 | same, `--seed 32` |
| PF_hid5_s33 | ws7, 15-29 | R + `--waypoint-bonus 5 --waypoint-hidden --seed 33` (default shares, as PF_wp5) |
| PF_hid5_s34 | ws8, 15-29 | same, `--seed 34` |

Guesses:
- PF_same5: expect, on the end-of-run eval's matched BLOCKED scenes, spot hits in `same` >= 80% vs ~50% for the hidden
  probe in `none`; if `same` stays within 10 points of `none`, the robots cannot use the spot even with no
  disagreement (next: denser guidance toward the spot, not partner work).
- PF_hid5: expect BLOCKED success at 10M >= 90% (like PF_wp5, vs PF_base 62-81%) if lucky-hit bonus is a route hint;
  if it lands in PF_base's range, wp5's gain was seed luck or needed the input.
Bars: 10-minute and 3M bars as in §1. No ranking (2 seeds x 16 scenes); a follow-up eval with >= 128 trips per arm
on key 20261717 before any claim.

## 4. Waypoint design batch (user, Dec 17 ~17:25, before dinner: "spin up runs for all kind of waypoint design"; written before data)
**User override, recorded openly:** AGENTS.md says "one question at a time: no sweeps of one-change variants". The user
asked for a batch of waypoint designs at once. Debug mode: 1 seed per single-change arm (2 for the full combination),
no ranking from these runs; anything that looks alive gets a second seed and a >= 128-trip eval before any claim.
Bonus B = 5 throughout (below the hit-then-fail line: 15 x 0.998^~400 ~ 6.7 > 5; user: "if 5 is fine use it").

Design pieces (each is a new flag, built after §3's `same` / `--waypoint-hidden`):
- **now** `--waypoint-pay hit`: B paid on the hit decision (today: at the trip's success).
- **guide** `--waypoint-guide K`: potential-based guidance (Ng et al. 1999) for each spot holder until its spot is hit:
  F = gamma Phi(s') - Phi(s), Phi = -K x (Bar-centre distance to the spot); after the hit Phi is frozen; no terminal
  refund (a crash far from the spot must not pay). K = 1 per metre. Training reward only; the robot sees nothing new.
- **done** `--waypoint-done-flag`: slot 6 entry 103 becomes 1 once that end's spot is hit (today the spot keeps
  showing after it was passed, with no "done").
- **team** `--waypoint-shared`: a hit's bonus (and guidance) is paid to BOTH ends, so the partner gains from giving way.

| Run | Host, cores | Single change vs PF_wp5 (s25/s26) |
|---|---|---|
| PF_same5_s31 / s32 | ws7 / ws8, 0-14 | §3 crux: both ends hold the same spot (same 0.75 / none 0.25) |
| PF_hid5_s33 / s34 | ws7 / ws8, 15-29 | §3: spot paid but hidden |
| PF_now5_s35 | ws2, 15-29 | now |
| PF_guide5_s36 | ws3, 15-29 | guide |
| PF_done5_s37 | ws4, 15-29 | done |
| PF_team5_s38 | ws6, 15-29 | team |
| PF_full5_s39 / s40 | ws2 / ws3, 0-14 (after the continuations end) | now + guide + done + team |
| PF_solo5_s41 | ws4, 0-14 (after the continuations end) | now + guide + done (no team): separates the partner part |

Measure (end-of-run eval, matched scenes): single-holder spot hits vs the hidden probe in `none`; passing side follows
the spot; success vs PF_wp5 / PF_base; both-case "whose spot wins".
Guesses:
- now: hits rise a little above chance (<= +10 points); if success drops > 15 points, hit-then-fail is back.
- guide: the strongest single piece: single-holder hits >= 70% vs ~50% chance; if not, the input is the problem.
- done: alone, no change in hits (it only helps after a hit).
- team: hits rise above chance only if the partner was the blocker; within 5 points of chance means it was not.
- full: single-holder hits >= 80% with success within 10 points of PF_wp5; solo vs full: if full >> solo, the partner's
  incentive matters.
Bars: 10-minute and 3M bars as in §1.

### §4 3M check (Dec 17 19:31; bars unchanged)
All-trip training success, previous 1M -> last 1M (BLOCKED / CLEAR in the last 1M; single-holder hit vs hidden probe):
same5 s31 12->10% (B 2 / C 24), s32 29->46%; hid5 s33 15->25%, s34 20->45%; now5 6->18%; done5 15->24%;
team5 20->27%; guide5 1->3% (C 4); solo5 3->6% (C 10); full5 s39 0->0%, s40 1->0% (C 0). Hits = chance in all runs
so far. **Stopped by the 3M bar: PF_full5_s39 and s40** (19:32, verified process trees, exit 143). guide5 and solo5 are
below 10% but rising slightly: judged not flat, kept (orchestrator's call, user may override). Every run with
`--waypoint-guide` is far behind the rest (even on CLEAR); runs without it look like PF_base at the same stage.
Rollouts of PF_full5_s39 at 3M (4d03aba eval, key 20261717, 16 scenes, `plots/full5_s39_3M.png` in the workbench):
the Bar drifts slowly 1-2 m and then collides or times out; 0/16 successes in any case.

### §3-4 results (Dec 17 ~21:15; end-of-run eval of b7bbc1b/8ee6ac6 code: 16 BLOCKED + 16 CLEAR scenes, the same scenes in
every waypoint case; hits h0/h1 = spot hits by end 0 / end 1; p = the hidden matched spot's hits)
| Run | train BLOCKED (last 1M) | BLOCKED success end0 / end1 / both / none / same | hits: single holder vs `none` probe | CLEAR |
|---|---|---|---|---|
| PF_wp5_s25 (ref) | 94% | 15 / 15 / 15 / 15 | 8, 8 vs 8 | 16 |
| PF_wp5_s26 (ref) | 97% | 16 / 16 / 16 / 16 | 8, 8 vs 8 | 16 |
| PF_same5_s31 | 57% | 10 / 8 / 9 / 8 / 10 | same 5 vs 5; end0 4, end1 5 | 15-16 |
| PF_same5_s32 | 64% | 11 / 14 / 12 / 12 / 12 | same 1 vs 5; end0 2, end1 2 | 14-15 |
| PF_hid5_s33 | 81% | 15 / 15 / 15 / 15 | (hidden) 9 vs 9 | 16 |
| PF_hid5_s34 | 86% | 16 / 16 / 16 / 16 | (hidden) 3 vs 3 | 16 |
| PF_now5_s35 | 59% | 9 / 11 / 9 / 10 | 4, 6 vs 5 | 14-16 |
| PF_guide5_s36 | 57% | 12 / 11 / 11 / 10 | 3, 2 vs 2 | 12-14 |
| PF_done5_s37 | 51% | 8 / 7 / 8 / 6 | 2, 2 vs 2 | 16 |
| PF_team5_s38 | 83% | 12 / 13 / 11 / 13 | 8, 9 vs 9 | 16 |
| PF_solo5_s41 | (running) | | | |
| PF_full5_s39/s40 | stopped at 3M (bar) | | | |

Against the guesses (bars unchanged):
- **Crux (PF_same5): fails, by its own "if" branch.** With both robots holding the same spot, hits equal (s31: 5 vs 5)
  or fall below (s32: 1 vs 5) the hidden-spot chance rate: the robots cannot use the spot even with no disagreement,
  so the problem is the signal / input, not convincing a partner.
- PF_hid5: success 15-16/16 (training 81-86%), between PF_base (61-80% at 10M) and PF_wp5 (94-97%); 2 seeds x 16
  scenes, no ranking. Lucky-hit bonus as a route hint: not ruled out, not shown.
- now / guide / done / team: no run moves hits above chance (all within 1 of the probe). The guide run, behind at 3M,
  caught up to 57% BLOCKED in training by 10M.
**Three-fails rule (AGENTS.md):** every waypoint framing so far (§1 batch, §3, §4) leaves hits at chance -> skeptic
called before any new design.

### EVwp1 re-test (Dec 17 ~21:45; 4d03aba eval, key 20261717 (dev), 128 BLOCKED + 128 CLEAR per waypoint case, same scenes in every case)
| Run | BLOCKED success end0/end1/both/none(/same) of 128 | spot hits: end0 holder, end1 holder, `none` probe (, same) | passes on the spot's side: end0, end1, `none` probe (, same) | `both`: only end0 / only end1 / both / neither |
|---|---|---|---|---|
| PF_wp5_s25 | 123/122/122/122 | 53, 56, 59 | 58/124, 61/123, 64/123 | 54/55/0/19 |
| PF_wp5_s26 | 125/124/122/127 | 52, 54, 54 | 58/125, 62/124, 62/127 | 51/59/0/18 |
| PF_wp12_s27 | 93/93/93/88 | 32, 27, 29 | 48/94, 45/94, 44/88 | 25/26/0/77 |
| PF_wp12_s28 | 94/92/99/95 | 30, 31, 30 | 46/94, 45/92, 45/95 | 29/38/0/61 |
| PF_same5_s31 | 82/81/86/78/88 | 26, 23, 24, 23 | 50/100, 47/99, 53/105, 45/104 | 26/27/0/75 |
| PF_same5_s32 | 87/94/90/88/92 | 20, 18, 20, 17 | 42/90, 42/95, 39/89, 43/93 | 20/9/0/99 |
| PF_hid5_s33 | 111 (all cases) | 50 (hidden) | 58/113 | 50/53/0/25 |
| PF_hid5_s34 | 119 (all cases) | 38 (hidden) | 59/121 | 38/38/0/52 |
| PF_now5_s35 | 79/85/83/86 | 31, 31, 32 | 44/83, 44/90, 43/89 | 36/26/0/66 |
| PF_guide5_s36 | 73/76/78/74 | 28, 25, 26 | 41/80, 38/80, 39/78 | 26/31/0/71 |
| PF_done5_s37 | 74/68/73/72 | 26, 25, 25 | 36/74, 32/69, 36/73 | 28/23/0/77 |
| PF_team5_s38 | 116/115/116/113 | 49, 47, 50 | 58/116, 54/116, 58/116 | 49/49/0/30 |
| PF_solo5_s41 | 107/102/103/103 | 32, 31, 28 | 40/107, 43/104, 44/108 | 34/50/0/44 |
Reading: in every run the spot holder's hits and passing side equal the hidden-spot control (passing side ~50%); in
`both` neither end wins more often. No waypoint design changed behaviour. BLOCKED success (dev key, 1 seed per arm
mostly, no ranking): wp5 95-99%, hid5 87/93%, team5 ~90%, solo5 ~81%, wp12 ~72%, same5 64/70%, now5 ~65%,
guide5 ~59%, done5 ~56%.

### Why (eval-only probes, Dec 17 ~21:20; workbench `skeptic/` and `probe/`)
Skeptic (fresh context, same model family): the input does change actions (paths move 4-25 cm) but with no direction;
the habit side is the shorter way round the post in 12/16 scenes (the other side 0.24-1.41 m longer); the spot side is
worth only ~+1 discounted; new explanation (e): GAE lambda 0.95 x gamma 0.998 cannot carry a bonus paid 300-400
decisions after the side choice back to it. Probe of 7 waypoint models + 2 hidden + base: the waypoint input weights
grew 20-60% (unused inputs did not), but in 126 states before the post the sideways action leans toward the spot by ~0
(45-56% each way) and the critic's value for "spot on the side the pair takes" minus "other side" is ~0 or the wrong
sign (5 of 7; only now5 +0.2, vs ~1.6 for a correct value). Verdict: **credit never reached the side choice.**

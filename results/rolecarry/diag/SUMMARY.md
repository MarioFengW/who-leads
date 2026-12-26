# Diagnosis of batch 1 (2026-12-19, 11:00–11:45)

Tool: `scripts/rolecarry/diagnose.py`. A subject sits in the learner seat of `CarryEpisode` with a
`RolePartner` drawn from a pool, on the training banks (T1/T4/T8 × 512, task cycled), with the
training reward and spec rules (collisions end the episode). There are 96 episodes per cell (±0.05 at
p ≈ 0.2). The family is the partner family that held longest. "own" / "partner" in a failure means
which robot hit or let go.

Subjects:
- `geo`: route follower that leads, aligns the bar and slows near obstacles;
- `comply`: follows the bar completely (c = 1);
- `zero`: stands still;
- `lazyC`: the pool's passive behaviour (wishes to stand still, goes with the bar by share C);
- `B1_*`: batch 1 checkpoints.

Pools:
- `axis`: the training pool;
- `passive`: always a passive partner, no takeover;
- `leaders`: always a leader of axis strength. `--p-dead-end 0.15` applies only in `axis`.

## A. Training distribution (`A_train_dist`)

| subject | axis pool | passive pool | leaders pool |
|---|---|---|---|
| geo | 0.17 (detach 0.60) | **0.79** (return 3.0) | 0.05 (detach 0.79: geo fights the leader) |
| comply | 0.06 | 0 (timeout 1.0) | **0.08** (collision 0.60; 47/96 = the leader's own robot) |
| zero | 0 | 0 | 0 |
| B1_axis_s1 | 0.08 | **0.01** (timeout 0.53, own collision 0.39; return 0.23) | 0.08 (collision 0.71) |
| B1_binary_s1 | 0.05 | **0.00** (timeout 0.65, own collision 0.31) | 0.05 (collision 0.68) |

Readings:
1. **Leading a passive partner is feasible and the reward ranks it correctly.** geo gets 0.79 and
   return 3.0. The learned policies get 0.0–0.01 and return about 0.2. They creep forward and time out,
   or hit an obstacle with their own robot. So the policies did not find the leading skill. This is
   an optimisation / exploration failure, not a reward bug. (Policy std collapsed to 0.15 with
   entropy coefficient 0.)
2. **Following the pool's leaders is close to impossible even for an ideal follower.** A purely
   compliant follower succeeds 0.08, mostly because the leader's own robot hits obstacles. About half
   of the training episodes (leaders + takeovers) are therefore near-unwinnable. They teach collisions,
   not following.

## B. Which part of the leader script fails (comply or lazy follower, leaders pool)

| leader variant | success (all) | strong leaders | weak (steer) leaders | collision |
|---|---|---|---|---|
| training pool as is | 0.08 | 0.16 | 0.00 | 0.60 |
| no wrong keys (`noise_rate 0`) | 0.05 | 0.10 | 0.00 | 0.55 |
| + no reaction delay | 0.06 | 0.13 | 0.00 | 0.49 |
| bar alignment on (`ALIGN_GAIN` 0.5 / 1.0) | 0.05 / 0.03 | 0.10 / 0.06 | 0 / 0 | 0.50 / 0.47 |
| continuous steering (no 8-key quantisation) | 0.09 | 0.19 | 0.00 | 0.53 |
| no drag routes (`ROUTE_P` 0.5/0.5/0) | 0.10 | 0.18 | 0.02 | 0.60 |
| simplest plan (efficient route, no switches, no change of mind) | 0.16 | **0.34** | 0.00 | 0.47 |
| simplest + continuous + aligned + no noise/delay | 0.12 | 0.23 | 0.02 | 0.42 |
| follower = `lazy0.9` (pool passive behaviour), pool leaders | 0.12 | 0.22 | 0.00 | 0.51 |
| follower = `lazy0.6` | 0.00 | 0.00 | 0.00 | 0.17 (detach 0.62) |

Readings:
3. **The scripted leader leads much worse than geo.** The same follower behaviour (`lazy0.9`) that
   lets geo lead to 0.79 lets a strong pool leader reach only 0.22. Removing noise, delay, key
   quantisation, drags, switches and changes of mind one by one does not close the gap (best 0.34).
   So the leading controller itself differs from geo's in a way that matters. Remaining differences,
   to check next:
   - the leader steers on the decision-side route fields (`field_id(j, side)`), geo on field 0;
   - leaders keep a following share c of 0.05–0.3 (geo: 0);
   - leader speed `re` is 0.6–1 (geo: 1);
   - the yield / patience machine.
4. **Weak (steer) leaders never finish alone.** At gain 0.15–0.5 the bar is too slow for 7–17 m routes
   in 45 s (timeouts 0.4–0.6). A follower must add effort along the weak intent. That is the intended
   skill, but no scripted follower has it, so there is no ceiling estimate for it yet.

## C. Training ablations (running, GPU 3, started 11:19, 8M decisions or 15:45)

| run | pool | change | question |
|---|---|---|---|
| `D_pass_base` | passive | none | does removing the hard partners alone let PPO learn to lead? |
| `D_pass_ent` | passive | `--ent-coef 0.005` | does exploration help? |
| `D_pass_soft` | passive | `--ent-coef 0.005 --soft-contacts` | does making collisions non-fatal in training help? |
| `D_axis_ent` | axis | `--ent-coef 0.005` | does exploration alone fix the full pool? |

Results go to `runs/rolecarry/D_*/log.csv` (training) and `results/rolecarry/diag/D_*.json` (val
evaluation, n = 16 per task, base variant, queued in `runs/rolecarry/evalq.txt`). Read:
- the `follower` and `spec` success of each run against geo's 0.75 / 0.93;
- training `success` against geo's 0.79 on the passive pool.

### C results (8M decisions each, val, key 1, n = 96 per task, base variant)

| run | train success (last 100 it) | spec | follower | leader_strong | leader_tap | follower>leader |
|---|---|---|---|---|---|---|
| `D_pass_base` | 0.015 | 0.00 | 0.04 | 0.01 | 0.10 | 0.06 |
| `D_pass_ent` | 0.001 | 0.00 | 0.03 | 0.00 | 0.01 | 0.02 |
| `D_pass_soft` | 0.002 | 0.00 | 0.01 | 0.02 | 0.02 | 0.01 |
| `D_axis_ent` | 0.007 | 0.00 | 0.00 | 0.09 | 0.00 | 0.00 |
| geo | 0.79 (passive pool) | 0.93 | 0.75 | 0.00 | 0.09 | 0.32 |

None of the four learns to lead. Entropy keeps the std up but does not help; soft contacts turn
collisions into detaches. `D_axis_ent` trained with the unfixed scripted leaders (section D).

## D. Leader bisection (scratch, `B_leader_bisect/`)

See `docs/rolecarry/PROGRESS.md` (Dec 19 midday) for the table. Summary: an "ideal leader" (geo's
controller without the lengthwise turn, no testing behaviours) leads `lazy0.9` to 0.82 (geo: 0.79).
The pool leader's gap comes from the 8-key wish (-0.22), the family speed (-0.20), the straight final
stretch, and smaller terms; the testing behaviours cost about 0.1 each with a lazy follower, which is
the wrong ceiling for them.

## E. Action repeat and reverse start curriculum (passive pool, 8M decisions)

Both runs: seed 11, passive pool, entropy 0.005, action repeat 3 (gamma / lambda per decision),
7 workers x 32 envs, about 2,300 decisions/s (D runs: about 1,000). `E_rep3_rev` adds the reverse
start curriculum `{"skip0":0.8,"p_normal":0.25,"step":0.1,"up":0.5,"window":20}`.

Training (10-iteration blocks, episode weighted; `full` = from the real start):

| run | M decisions | success | success_full | detach | collision | timeout | return | std |
|---|---|---|---|---|---|---|---|---|
| `E_rep3` | 0.9 | 0.000 | 0.000 | 0.14 | 0.18 | 0.68 | -0.83 | 0.60 |
| `E_rep3` | 4.3 | 0.000 | 0.000 | 0.08 | 0.39 | 0.52 | +0.27 | 0.57 |
| `E_rep3` | 8.1 | 0.000 | 0.000 | 0.07 | 0.33 | 0.59 | +0.51 | 0.53 |
| `E_rep3_rev` | 0.9 | 0.000 | 0.000 | 0.07 | 0.20 | 0.73 | -0.88 | 0.60 |
| `E_rep3_rev` | 4.3 | 0.025 | 0.000 | 0.05 | 0.19 | 0.74 | -0.21 | 0.59 |
| `E_rep3_rev` | 6.9 | 0.073 | 0.019 | 0.03 | 0.17 | 0.72 | -0.02 | 0.58 |
| `E_rep3_rev` | 7.7 | 0.119 | 0.009 | 0.02 | 0.18 | 0.68 | +0.12 | 0.57 |
| `E_rep3_rev` | 8.1 | 0.19 | 0.00 | 0.04 | 0.16 | 0.61 | +0.30 | 0.56 |

In `E_rep3_rev` 75 % of the episodes start at skip 0.8 (mean `start_skip` 0.6); success on those
starts is about 0.25 at the end. `cur_level` stayed 0.8 throughout (threshold 0.5 never reached).

Val (axis roles, T1/T4/T8, n 96 per set, tier val):

| subject | spec | follower | leader_strong | leader_weak | leader_tap | hesit | follower>leader | leader>follower | follow test |
|---|---|---|---|---|---|---|---|---|---|
| `E_rep3` | 0 (detach 0.98) | 0.01 | 0 | 0 | 0 | 0 | 0 | 0 | stuck 0.96 |
| `E_rep3_rev` | 0 (detach 0.85) | 0.09 | 0 | 0 | 0.10 | 0 | 0.09 | 0 | stuck 1.00 |
| best `D_*` | 0 | 0.04 | 0.09 | – | 0.10 | – | 0.06 | – | stuck |
| geo | 0.93 | 0.75 | 0.00 | – | 0.09 | – | 0.32 | – | – |

Gate `success_full >= 0.3`: failed. Action repeat alone gives nothing; the reverse start gives the
first clearly rising success curve of any PPO run here, but only near the goal, and 8M decisions
are not enough for the curriculum to move back.

## F. Replays and traces of `E_rep3` / `E_rep3_rev` (folder `F_trace/`)

Tool: `scripts/rolecarry/trace.py` (`run`: per-decision traces + env replays on the training
distribution, passive pool, paired scenes per k; `render`: MP4 with a top-down view and time
series). Commands in `F_trace/commands.sh` and `F_trace/render.sh`; probes `stall.py`, `early.py`,
`critic_probe.py`, `heading.py`. Videos (2x real time) in `F_trace/videos/`.

Outcomes, n 48 per cell, deterministic unless noted:

| start | subject | success | timeout | collision | detach | notes |
|---|---|---|---|---|---|---|
| 80 % done | geo | 0.92 | 0.06 | 0.02 | 0 | success at 12.9 s on average; its 3 timeouts sit in the radius but never stop (0.14 m/s) |
| 80 % done | `E_rep3_rev` | 0.25 | 0.71 | 0.04 | 0 | timeouts end 0.47 m from the goal, 6 % ever enter the radius |
| 80 % done | `E_rep3_rev` sampled | 0.17 | 0.77 | 0.04 | 0.02 | half of the timeouts enter the radius (6 s inside) but the longest still hold is 0.63 s |
| 80 % done | `E_rep3` | 0.02 | 0.85 | 0.10 | 0.02 | timeouts stop 1.1 m short |
| real start | geo | 0.79 | 0.06 | 0.10 | 0.04 | |
| real start | `E_rep3_rev` | 0.04 | 0.23 | 0.40 | 0.33 | detaches at 3.5 s, collisions at 7.9 s on average |
| real start | `E_rep3` | 0 | 0.40 | 0.23 | 0.38 | |

What the policies do (videos and probes):

1. The success rule is the wall. Success needs the bar centre within 0.25 m of the goal and at most
   0.05 m/s for 2 s without a break (`env.py`; the hold is `info["time_in_goal"]`). With
   exploration noise (std 0.56 of the 0.5 m/s command) the sampled policy reaches the radius but
   cannot hold. Successes stay rare, and the run's critic has not learned them: its V is about
   +0.02 everywhere, and only +0.005 on geo's states 0.1-0.5 s before success, where the true
   return is about +2 (`critic_probe.log`). So nothing pulls the policy over the last 0.2-0.5 m;
   progress shaping there is worth about 0.1.
2. Near the goal the deterministic policy dithers in place. Its command is 0.3 in size but averages
   0.03 over 5 s, and its cosine with the goal direction is about 0. The along-bar command a0(t)
   anti-correlates with the along-bar wrist force two decisions earlier (r = -0.87): a learned force
   cancelling reflex. With its delay and the 3-decision action hold, it oscillates with a period of
   about 0.25-0.3 s. The learner's base tends to sit nearer the goal than the bar centre (0.70 vs
   1.09 m for the partner's base).
3. Travel is a straight beeline. The policy pulls the bar end first at about 0.42 m/s (a0 = -0.85)
   toward the goal. Where the route and the straight line differ by more than 30 degrees, its
   command has cosine 0.89 with the straight line and 0.51 with the route (geo: 0.65 and 0.98).
   From the real start it drives into obstacles on the straight line, or detaches within 1.5-4 s
   when it turns (a2 up to 1) and accelerates while towing the passive partner. Seventy-five
   percent of its data started 2 m from the goal, mostly with no obstacle in the way, so it never
   needed the obstacle part of its observation.
4. The curriculum never moved. It needs 0.5 success over 20 curriculum episodes per worker, but
   item 1 caps success near the goal at about 0.25.
5. `E_rep3` (no curriculum) travels faster and sometimes around obstacles. It stops about 1.1 m
   short, mostly where the goal is beside the bar or toward the partner's end (it only pulls end
   first; it never strafes or pushes the partner). It never succeeds, so it gets no signal for the
   final approach.

The task itself is feasible with this partner: geo succeeds 0.92 / 0.79. The bottleneck is not
travel exploration but the precise, still finish. The success reward is not learnable as given
(rare under the noise, and the critic cannot see the 2 s hold).

## G. Finish-learnability ablation (`F_cur`, `F_cur_cg`, `F_cur_cg_hold`; Dec 19)

Same seed, passive pool, action repeat 3, 12M decisions, reverse start curriculum with `up` 0.3.
`F_cur` = B (curriculum threshold only), `F_cur_cg` = B + A2 (critic sees bar-to-goal offset and
the env's `time_in_goal`), `F_cur_cg_hold` = B + A2 + A1 (hold potential shaping, weight 1).

Caveat: at 18:01 the keeper's GPU quota guard stopped all three (remaining quota below 41,000 s) and
resumed them on CPU. The resume reset every worker's curriculum level to 0.8 (the level was not in
the checkpoint), so the last 1-13 iterations ran on easy starts again. The policies themselves were
restored. Fixed afterwards: checkpoints now carry `curriculum` and `--resume` restores it.

Training (episode-weighted; `lvl` = mean worker curriculum level, 0 = real start):

| run | it 141-160 succ / full / lvl | it 161-180 succ / full / lvl | lowest lvl | detach / coll / tout (161-180) |
|---|---|---|---|---|
| `F_cur` | 0.08 / 0.03 / 0.41 | 0.08 / 0.03 / 0.41 | 0.38 | 0.07 / 0.32 / 0.53 |
| `F_cur_cg` | 0.12 / 0.06 / 0.23 | 0.14 / 0.11 / 0.19 | 0.09 | 0.09 / 0.42 / 0.34 |
| `F_cur_cg_hold` | 0.12 / 0.09 / 0.13 | 0.15 / 0.10 / 0.08 | 0.00 (it 180-185) | 0.08 / 0.37 / 0.41 |

`F_cur_cg_hold` reached the real start in every worker (it 180); at level 0 its success was
0.10-0.17. After the reset to 0.8 it scored 0.40-0.82 per iteration on 80 % starts.
`success_full` (real starts only) ended at 0.10-0.16 for the two A2 runs and about 0.03 for
`F_cur`. Gate `success_full >= 0.3`: failed by all three.

Critic probe (`F_trace/critic_probe_<run>.log`; 12 scenes from 80 % starts, critic V on geo's
states inside the radius, by hold time; geo's true return there is about +2):

| critic | hold 0-0.5 s | 0.5-1 s | 1-1.5 s | 1.5-2 s | own outcome (12 scenes) |
|---|---|---|---|---|---|
| `E_rep3_rev` | -0.02 | -0.01 | 0.00 | +0.01 | 1 success |
| `F_cur` | +0.07 | +0.06 | +0.06 | +0.06 | 1 success |
| `F_cur_cg` | +1.02 | +1.26 | +1.49 | +1.69 | 4 successes |
| `F_cur_cg_hold` | +1.07 | +1.01 | +0.94 | +0.87 | 9 successes |

With A2 the critic sees the hold and its V rises toward the terminal reward. With A1 the shaped
value is the true value minus the paid potential, so it falls with hold time (as expected).

Traces (n 48, paired scenes, passive pool, deterministic unless noted):

| start | subject | success | timeout | collision | detach |
|---|---|---|---|---|---|
| skip 0.8 | geo | 0.92 | 0.06 | 0.02 | - |
| skip 0.8 | `E_rep3_rev` | 0.25 | 0.71 | - | - |
| skip 0.8 | `F_cur` | 0.19 | 0.73 | 0.06 | 0.02 |
| skip 0.8 | `F_cur_cg` | 0.48 | 0.46 | 0.06 | - |
| skip 0.8 | `F_cur_cg_hold` | 0.71 | 0.23 | 0.02 | 0.04 |
| skip 0 | geo | 0.79 | | | |
| skip 0 | `F_cur` | 0.10 | 0.25 | 0.29 | 0.35 |
| skip 0 | `F_cur_cg` | 0.08 | 0.08 | 0.33 | 0.50 |
| skip 0 | `F_cur_cg_hold` | 0.06 | 0.04 | 0.19 | 0.71 (at about 5.8 s) |
| skip 0, sampled | `F_cur` | 0.02 | 0.48 | 0.40 | 0.10 |
| skip 0, sampled | `F_cur_cg_hold` | 0.23 | 0.31 | 0.31 | 0.15 |

Findings:
1. A2 and A1 each fix part of the finish. From 80 % starts, deterministic success goes 0.19 (B)
   -> 0.48 (+A2) -> 0.71 (+A1), against geo 0.92. B alone does nothing for the finish: the
   curriculum still stalls at about 0.4 because the critic stays blind to the hold.
2. From the real start the deterministic (mean) action of the A2 runs detaches early: 0.71 for
   `F_cur_cg_hold`, around 5.8 s after the start, with the 22 N limit as the peak force. The same
   policy sampled (as in training) detaches 0.15 and succeeds 0.23. The mean action is off the
   training distribution at the start (turning while towing); the val numbers below use the mean.
3. Travel from the real start is still the weak part: collisions 0.2-0.4 in all runs.

Val (axis roles, T1/T4/T8, n 96, tier val), mean action vs sampled (`evaluate.py --stochastic`):

| role | geo | `E_rep3_rev` | `F_cur` mean / sampled | `F_cur_cg` mean / sampled | `F_cur_cg_hold` mean / sampled |
|---|---|---|---|---|---|
| follower | 0.75 | 0.09 | 0.08 / 0.02 | 0.15 / 0.14 | 0.13 / **0.23** |
| follower detach | | 0.23 | 0.16 / 0.04 | 0.55 / 0.05 | 0.64 / 0.11 |
| follower>leader | 0.32 | 0.09 | 0.07 / 0.03 | 0.08 / 0.08 | 0.14 / 0.10 |
| leader_tap | 0.09 | 0.10 | 0.13 / 0.00 | 0.10 / 0.00 | 0.08 / 0.04 |
| spec, strong / weak leaders | 0.93 (spec) | 0 | about 0 (detach 0.8-0.99) | about 0 | about 0 |

Follow test: all stuck for every run. With a passive partner (the only partner in training) the
sampled `F_cur_cg_hold` is the best learner so far (0.23 vs `E_rep3_rev` 0.09), and its detach
falls from 0.64 (mean) to 0.11 (sampled). Against active partners all runs still detach: they were
never trained with one.

Mean action vs sampled, one real-start scene (`videos/11_*` vs `videos/12_*`, k 3): the mean
action tows end first at full speed (a0 about -0.9, 0.39 m/s) while its wrist force climbs steadily
from 10 N to 22 N within 7 s. Sampled, the noise breaks the sustained pull, the force relaxes back
to 10-13 N, and the episode succeeds. The policy relies on its exploration noise to keep the force
in check.

## H. Expected action and std annealing (`G_cont`, `G_anneal`; Dec 19-20)

Deterministic acting is now E[clip(a)] (`Actor.expected_action`); "mean" in sections F-G was
clip(mu). Both runs start from `F_cur_cg_hold/final.pt` (`--init`), real starts only, passive pool,
critic goal + hold 1, 8M decisions, CPU. `G_cont`: ent 0.005, std free. `G_anneal`: ent 0, std cap
0.45 -> 0.15.

Noise probe first (`F_cur_cg_hold`, 48 real starts): clip(mu) detach 0.71 / success 0.06; sampled
with noise x0.25 / x0.5 / x0.75 / x1: detach 0.42 / 0.15 / 0.06 / 0.15; E[clip(a)]: detach 0.21,
success 0.29.

Training (all real starts, so `success` = `success_full`):

| run | 0-1.2M | 2.5-3.7M | 4.9-6.1M | 7.4-8M | detach / coll / tout at the end | std |
|---|---|---|---|---|---|---|
| `G_cont` | 0.24 | 0.36 | 0.44 | 0.47 | 0.06 / 0.30 / 0.17 | 0.47 -> 0.41 |
| `G_anneal` | 0.27 | 0.49 | 0.55 | 0.55-0.57 | 0.09 / 0.31 / 0.05 | 0.41 -> 0.16 |

Gate `success_full >= 0.3`: passed by both (first time). By task at the end (`G_anneal`): T1 0.92,
T4 0.54, T8 0.20.

Val (axis roles, T1/T4/T8, n 96, tier val; deterministic = E[clip(a)]):

| role | geo | `F_cur_cg_hold` | `G_cont` | `G_anneal` | `G_anneal` sampled |
|---|---|---|---|---|---|
| follower | 0.75 | 0.32 (det 0.23) | 0.49 (det 0.08) | **0.57** (det 0.06, coll 0.32) | 0.54 |
| follower>leader | 0.32 | 0.18 | 0.27 | **0.35** | 0.32 |
| leader_tap | 0.09 | 0.18 | 0.23 | **0.26** | 0.20 |
| hesit | | 0.00 | 0.01 | 0.01 | 0.00 |
| spec, strong / weak leaders, leader>follower | 0.93 (spec) | 0-0.02 (detach about 0.9) | 0-0.02 | 0-0.02 | 0-0.02 |
| jitter (follower) | | 0.08 | 0.085 | 0.084 | 0.155 |

Follow test: stuck for all (`G_anneal` ignore 0.04).

Traces from real starts (n 48, deterministic): `G_cont` success 0.48, collision 0.29, detach 0.15,
timeout 0.08. `G_anneal` success 0.52, collision 0.44 (at about 6.5 s, about 2 m into the route),
detach 0, timeout 0.04. Videos `F_trace/videos/13_*` (the scene of 11/12, now a success) and
`14_*` (a collision).

Findings:
1. The finish and the over-pull are solved for a passive partner. `G_anneal` deterministic and
   sampled now agree (0.57 / 0.54) and its detach is about 0, with half the sampled jitter.
2. Most of the gain is simply training on real starts from the A2+A1 policy (`G_cont` 0.49);
   annealing adds about 0.08 and removes the noise dependence.
3. The remaining failure with a passive partner is collisions early in the route (0.3-0.44):
   travel still does not follow the route around obstacles.
4. Active partners (spec self-play, strong / weak leaders) still end in detach about 0.9: the
   learner never met one in training (passive pool only). Its leader_tap and follower>leader beat
   geo, which ignores the partner.

## I. Why `G_anneal` crashes at the start (Dec 20)

Collisions stay at 0.31 in training through both G runs (16M decisions); the gain came from fewer
timeouts. Real-start traces (n 48, the same scenes for geo and `G_anneal`): 21 collisions, 32 of 35
collisions over all G traces with the learner's own body, at about 6.5 s. geo succeeds in 14 of the
21 scenes. Tools: `F_trace/push.py`, `overlay.py` (`videos/15_overlay_collisions.png`),
`critic_start.py`, `heading.py`.

1. Push vs pull is not what separates them. Over the first 3 s geo's along-bar command a0 averages
   -0.16 in the crash scenes (it pulls too) and pushes (a0 > 0.2) in 24 % of them; `G_anneal`
   pulls harder (-0.37) and pushes in 29 %. In 11 of the 14 crash scenes geo survives, both pull
   the same way; geo is slower and curves.
2. The difference is the path. Over the first 8 s geo's direction of travel turns 53-62 degrees
   (it follows the route around the obstacles); `G_anneal`'s turns 15-19 degrees. `G_anneal`
   rotates the bar more (42-54 vs 30 degrees) but only to line it up with the goal, then travels
   straight. Where the route and the straight line differ by more than 30 degrees its command has
   cosine 0.61 with the route and 0.89 with the straight line (geo 0.98 / 0.65).
3. The critic already knows. V over the first second is +0.97 in scenes that end in success and
   +0.16 in scenes that end in a crash. Crash scenes need more detour (route / straight 1.16 vs
   1.08). So the value is there; the actor has not found the detour behaviour.
4. The actor sees the obstacles (8 nearest within 4 m) but no route (spec v3 section 4), so it has to
   learn the detours from the obstacle layout.

## J. Route starts, and why the learner hits obstacles (night of Dec 20)

### J1. Route-start runs (`H_ctrl`, `H_route`, `H_route_s2`; from `G_cont`, 12M each)

Training, real starts, last 2M decisions (`H/agg.py`):

| run | success | detach | collision | timeout | T1 / T4 / T8 |
|---|---|---|---|---|---|
| `H_ctrl` | 0.57 | 0.05 | 0.31 | 0.07 | 0.95 / 0.55 / 0.20 |
| `H_route` | 0.61 | 0.05 | 0.29 | 0.05 | 0.88 / 0.63 / 0.33 |
| `H_route_s2` | 0.57 | 0.07 | 0.31 | 0.05 | 0.87 / 0.62 / 0.31 |

Val (key 1, n 96 per role, deterministic E[clip(a)]): follower 0.52 / 0.61 / 0.50, follower>leader
0.33 / 0.34 / 0.32, leader_tap 0.22 / 0.28 / 0.29; active leaders and spec about 0 (detach
0.8-1.0); follow test stuck. Traces (n 48, `F_trace/H_skip0`, `H_skip04`): success 0.44 / 0.62 /
0.56 from real starts, 0.44 / 0.60 / 0.58 from 40 % down the route; collision 0.42 / 0.33 / 0.35.

Reading (pre-registered): no help beyond the noise; seed 2 equals the control in training. Route
starts shift T1 down and T4 / T8 up a little. The beeline is unchanged (`heading.py`, real starts,
where route and straight line differ by more than 30 degrees): cosine of the command with the route
0.61 / 0.49 / 0.54 vs 0.87 / 0.88 / 0.85 with the straight line (geo 0.98 / 0.64). Even placed on
the route, the learner leaves it at once (`H_route` from 40 %: 0.42 vs 0.92).

### J2. What a collision looks like (`H/who_hit.py`, `H/approach.py`)

- Who: the learner's own base in 90-100 % of collisions (H runs and `G_anneal`, both trace sets);
  the bar never, the partner rarely. From real starts mostly the base in front (the learner pulls,
  walking backwards: a0 < 0 in its own frame, whose x axis points to the partner).
- How: it drives into the obstacle at nearly full command and speed. Typical last 3 s
  (`G_anneal`, T8): clearance 1.1 -> 0.66 -> 0.31 -> 0 m at -3 / -2 / -1 / 0 s, closing at
  0.4 m/s, a0 about -0.93 the whole time, no slowing and no turn. Averages over collision episodes
  (`H_route`): clearance 0.50 m 2 s before, 0.28 m 1 s before, closing 0.16-0.19 m/s. Successful
  episodes keep about 0.7 m at their closest.

### J3. The actor does not use the obstacles near it (`H/obstacle_probe.py`, `H/readout.py`)

- Sensitivity: blanking all 8 obstacle slots changes the executed action by 0.12-0.37 (L2 over
  the 3 numbers) at every clearance band, with no rise when an obstacle is close (`G_anneal`, 24
  episodes: 0.29 at < 0.3 m, 0.28 at > 1.2 m in collision episodes); blanking the goal changes it
  by 0.7-1.4. An avoiding policy would react most when an obstacle is close.
- Representation: ridge readouts (held-out episodes, best of 4 strengths) from the actor's last
  hidden layer (`H_route`, 7,589 decisions): clearance around the own base R2 -0.31, range along
  the commanded direction R2 -0.50, goal distance R2 0.97. The hidden layer does not encode how
  close the base is to anything.

Reading: the actor sees the goal and only local obstacles (no route, by design), so "head for the
goal, go around what is in the way" is the right local strategy; it has learned the first half
only. The obstacle slots give centres and half sizes sorted by distance (the order changes as the
robot moves); the clearance in front of a 0.54 x 0.50 m base is a min over shapes of a nonlinear
function of them, which the actor has not learned in 50M+ decisions. Reward-wise, the only signal
is the -1 at the touch, after the base is already committed at 0.45 m/s. Covering more route
states (J1) cannot fix either.

### J4. Phase 2: perception x proximity signal (2x2 from `H_route`, Dec 20 03:34)

`--feat-rays 16`: a range sensor recoded from the same 8 obstacle slots (free distance from the
base footprint's edge along 16 directions in the own frame, / 2 m, capped at 1). No new
information, no route, no partner; tested against ray marching in the true scene (1 mm).
`--r-proximity-per-s 1 --r-proximity-margin 0.2`: a training-side cost of up to 1 per second while
either base or the bar is within 0.2 m of a wall or obstacle. `--init` widens the first layers
with zero columns, so every arm starts as `H_route`. 12M decisions each, seed 15, route starts,
std cap 0.2 -> 0.1.

Results:

- 4.5M (04:37): the four arms are the same (real-start collision 0.28-0.31, success 0.59-0.63).
  The warm-started rays are barely wired in, so the 2x2 was dropped: `I_prox` / `I_ray_prox`
  stopped, their slots given to a from-scratch pair (`S_base`, `S_ray`). `I_ctrl` / `I_ray` went
  on to 12M, then were continued until 08:00 with a new seed as `J_ctrl` / `J_ray` (seed 17,
  std cap 0.1; 7.3M / 6.5M more).
- Val, key 1, tier val, base variant, n = 96 per row (success / collision / detach / timeout):

  | Subject | follower | leader_tap | follower>leader | hesit |
  |---|---|---|---|---|
  | `H_route` (start) | 0.61 / 0.29 / 0.04 / 0.05 | 0.28 / 0.43 / 0.28 / 0.01 | 0.34 / 0.28 / 0.36 / 0.01 | 0.08 / 0.29 / 0.42 / 0.21 |
  | `I_ctrl` (12M) | 0.54 / 0.32 / 0.04 / 0.09 | 0.19 / 0.42 / 0.39 / 0.01 | 0.33 / 0.28 / 0.35 / 0.03 | 0.05 / 0.26 / 0.55 / 0.14 |
  | `I_ray` (12M) | 0.68 / 0.21 / 0.03 / 0.08 | 0.34 / 0.38 / 0.28 / 0.00 | 0.31 / 0.18 / 0.49 / 0.02 | 0.05 / 0.30 / 0.40 / 0.25 |
  | `J_ctrl` (+7.3M) | 0.48 / 0.34 / 0.07 / 0.10 | 0.21 / 0.43 / 0.34 / 0.02 | 0.30 / 0.33 / 0.32 / 0.04 | 0.14 / 0.30 / 0.51 / 0.05 |
  | `J_ray` (+6.5M) | 0.70 / 0.20 / 0.04 / 0.06 | 0.38 / 0.43 / 0.20 / 0.00 | 0.38 / 0.19 / 0.43 / 0.01 | 0.10 / 0.31 / 0.36 / 0.22 |
  | `S_base` (scratch, 16.7M) | 0.33 / 0.30 / 0.12 / 0.24 | 0.07 / 0.36 / 0.54 / 0.02 | 0.24 / 0.27 / 0.44 / 0.05 | 0.00 / 0.21 / 0.67 / 0.12 |
  | `S_ray` (scratch, 15.1M) | 0.46 / 0.06 / 0.15 / 0.33 | 0.22 / 0.19 / 0.56 / 0.03 | 0.31 / 0.03 / 0.54 / 0.11 | 0.01 / 0.15 / 0.69 / 0.16 |

  Spec and the active leaders (strong, weak, leader>follower, leader>mind) stay near 0 for
  every subject (mostly detach); the follow test is stuck for all (28 pairs, 0 follow).
- Training, real starts, last block: `J_ctrl` 0.57 success / 0.29 collision, `J_ray` 0.63-0.66 /
  0.24-0.25; `S_base` 0.32 / 0.30 (timeout 0.30), `S_ray` 0.35 / 0.11 (timeout 0.50). Both S runs
  are still climbing (0.23 -> 0.32 and 0.30 -> 0.35 over the last 2M).
- Traces of `I_ctrl` vs `I_ray` (n 48 each from real starts, seed 5, and fresh scenes, seed 6):
  success 0.54 / 0.67 and 0.56 / 0.62, collision 0.35 / 0.29 and 0.31 / 0.25. Paired over the 96
  scenes: success ray-only 12 vs control-only 3 (sign test p about 0.035), collision avoided
  ray-only 13 vs 7 (p about 0.26).
- Wiring (first-layer column norms of the actor, same measure for all): rays block 0.82 in
  `J_ray` vs 12.8 for the whole slot block (warm start: still being wired in); 5.96 vs 11.6 in
  `S_ray` (from scratch: used like any other input).
- Obstacle probe (24 episodes; |delta a| when slots and rays are blanked, by own-base clearance,
  non-collision episodes): `S_ray` 0.51 at < 0.3 m, 0.48 at 0.3-0.6 m, 0.32 at > 1.2 m: the first
  actor whose dependence on the obstacles rises near them. `S_base`, `I_*`, `J_*`: flat at
  0.2-0.45. Collision episodes in these 24: `S_ray` 1, `S_base` 9, `J_ray` 5, `J_ctrl` 8.

Reading:

- The same information, recoded as distances from the base's edge, lowers collisions in three
  independent comparisons (warm start 12M; warm start, new seed, +6.5M; from scratch). Val
  follower collision: 0.21 vs 0.32, 0.20 vs 0.34, 0.06 vs 0.30. Follower success gap: +0.14,
  +0.22, +0.13, beyond the ±0.1 noise of n 96 in all three. The control arms do not improve
  with more training (`H_route` 0.61 -> `I_ctrl` 0.54 -> `J_ctrl` 0.48).
- Warm start: the rays are a small new input to a converged actor, wired in slowly; the gain is
  real but the behaviour is not a braking reflex (collisions still close at about 0.27 m/s; the
  probe is flat). From scratch: the rays are wired in, the probe rises near obstacles, and
  collisions almost vanish (0.06), but the agent stops more instead of going round (timeout 0.33
  in follower, 0.50 in training). It has learned "do not drive into things", not yet "go round
  them", and is still climbing at 15M.
- Not tested yet: more than one seed per from-scratch arm; the proximity cost on its own (its
  warm-start arms were stopped at 4.5M, where nothing differed).
- Leading did not change: spec and active leaders stay at about 0. Rays fix the follower's
  collisions; they do not give the learner a reason to lead.

## K. Proximity cost and the 2D comparison (Dec 20, daytime)

### K1. Does the reward say anything about obstacles before the touch? (`I_*` traces)

The 2D line (VMAS `DemoCarry`) had less obstacle information in its reward than 3D:
- progress on a route field;
- 0.01 per step while touching;
- no failure on contact.

Its policies touched obstacles 0.3-1.8 times per episode and still succeeded 0.95+: point agents
slid off round discs, and the route field pulled them around. In 3D the first fast or long touch
ends the episode (spec rule), and a soft contact tears the bar out of the wrists instead
(`D_pass_soft`). The policy has to avoid ahead of time, a skill the 2D line never needed.

Collisions in the 96 `I_*` trace scenes (real starts, seeds 5 and 6), by what the route field did
in the last 2 s:

| | route progress until the touch | closing on the goal off the route |
|---|---|---|
| `I_ctrl` (32 collisions) | 22 | 10 |
| `I_ray` (26) | 9 | 17 |

Collisions come early: about 2 of 10 m done, at about 0.3 m/s.

- First kind: the route field is for the bar centre and accepts a cell if the pair rectangle fits
  at 4 of 12 yaws. A base whose footprint is about to hit still earns progress, and the reward
  says nothing until the -1. Rays remove most of these.
- Second kind: the reward already penalises it (progress < 0), but the actor, which sees the goal
  and not the route, beelines.

### K2. Proximity cost from scratch (`K_ray_prox`, `K_ray_prox02`)

Both: the `S_ray` recipe + std cap 0.6 -> 0.15 over 30M, seed 18, on meow2's GPU 0.
- `K_ray_prox`: proximity 1 per s, 10 workers x 16 envs.
- `K_ray_prox02`: 0.2 per s, 8 x 20.

Training, real starts (success / collision / timeout):

| decisions | `S_ray` | `K_ray_prox` | `K_ray_prox02` |
|---|---|---|---|
| 8M | 0.07 / 0.18 / 0.66 | 0.00 / 0.06 / 0.86 | 0.08 / 0.18 / 0.65 |
| 12M | 0.24 / 0.12 / 0.57 | 0.01 / 0.09 / 0.83 | 0.24 / 0.11 / 0.60 |
| 15-16M | 0.35 / 0.11 / 0.50 | 0.08 / 0.12 / 0.74 | 0.41 / 0.10 / 0.44 |
| 20M | - | 0.12 / 0.08 / 0.71 | 0.59 / 0.08 / 0.26 |
| 30M | - | 0.36 / 0.07 / 0.51 | (see K3) |

- `K_ray_prox` val follower: 0.45 / 0.07 / timeout 0.46 (`S_ray` 0.46 / 0.06 / 0.33).
- Reading: at 1 per s the cost is 7x the progress rate at full speed (about 0.14 per s), so a
  narrow passage pays less than stopping. The policy stays timid for 12M decisions (the
  curriculum stuck at skip 0.6) and gains nothing. At 0.2 per s (the order of progress and of
  the 0.1 per s contact cost) the run learns faster than `S_ray` and keeps the low collision.
- Confounds: one seed; the annealing changes with the cost; the worker count differs (the
  curriculum is per worker, section K4).

### K3. `K_ray_prox02` val

Training, real starts, last 2M (28.4-30M): success 0.71-0.74, collision 0.08-0.10, timeout
0.08-0.15. Per task: T1 0.91-0.96, T4 0.72-0.78, T8 0.47-0.49.

Val (n 96 per row; success / collision / detach / timeout):

| Subject | follower | leader_tap | follower>leader | hesit |
|---|---|---|---|---|
| `S_ray` (scratch, 15M) | 0.46 / 0.06 / 0.15 / 0.33 | 0.22 / 0.19 / 0.56 / 0.03 | 0.31 / 0.03 / 0.54 / 0.11 | 0.01 / 0.15 / 0.69 / 0.16 |
| `K_ray_prox` (scratch, prox 1, 30M) | 0.45 / 0.07 / 0.02 / 0.46 | 0.33 / 0.23 / 0.34 / 0.09 | 0.15 / 0.02 / 0.72 / 0.11 | 0.05 / 0.22 / 0.31 / 0.42 |
| **`K_ray_prox02`** (scratch, prox 0.2, 30M) | **0.68 / 0.14 / 0.06 / 0.12** | 0.26 / 0.21 / 0.53 / 0.00 | **0.54** / 0.11 / 0.33 / 0.01 | 0.08 / 0.15 / 0.56 / 0.21 |
| `J_ray` (warm-start lineage, about 85M in all) | 0.70 / 0.20 / 0.04 / 0.06 | 0.38 / 0.43 / 0.20 / 0.00 | 0.38 / 0.19 / 0.43 / 0.01 | 0.10 / 0.31 / 0.36 / 0.22 |

Strong / weak leaders and spec stay at about 0-0.04 for all (mostly detach); the follow test is stuck.

Reading:
- `K_ray_prox02` reaches the best follower success from scratch in 30M (0.68, as `J_ray` after a
  much longer lineage), with fewer collisions than `J_ray` (0.14 vs 0.20) and far fewer timeouts
  than `S_ray` / `K_ray_prox` (0.12 vs 0.33 / 0.46).
- Val is 0.06 below its training success (0.74), within about one standard error.
- Collisions rose from `S_ray`'s 0.06 to 0.14: it now drives through passages instead of stopping.
  Timeout + collision fell from 0.39 to 0.26.
- `follower>leader` (passive, then the partner leads) is the best so far (0.54). The pure-leader
  rows are not trained and stay at about 0.
- One seed. Stage R (3 new seeds) says whether this is typical.

### K4. The start curriculum depends on the worker layout

`StartCurriculum` is per worker: each worker lowers its own skip level after `window` (20) of its
own curriculum episodes. At a fixed number of envs, more workers means fewer episodes per worker
per decision, so the curriculum moves more slowly per decision. `S_ray` (5 x 32), `K_ray_prox`
(10 x 16) and `K_ray_prox02` (8 x 20) differ in this as well. From Dec 20 14:45 every run keeps
20 envs per worker (`K_ray_prox02`'s layout): 8 x 20 for 160 envs, 32 x 20 for 640.

## L. Scripted-leader fix: `leader_ctl="geo"` (Dec 20, 16:10-16:25)

PLAN decision Dec 20 16:05, item 3. `RolePartner(leader_ctl="geo")`: a leading partner's wish
follows its intent field's direction continuously (no 8-key quantisation) and goes straight at the
goal only within 1 m, as `RouteAgent`. Role variables unchanged. Commands and raw JSON:
`results/rolecarry/diag/L_leader/` (`commands.sh`). Same seeds for v7 and geo (paired).

### L1. Evaluation scenarios, ideal follower `comply`, key 1, n 96 per row (success / collision / detach / timeout)

| row | tier train, v7 | tier train, **geo** | tier val, v7 | tier val, geo |
|---|---|---|---|---|
| leader_strong | 0.57 / 0.40 / 0.01 / 0.02 | **0.72 / 0.21 / 0.05 / 0.02** | 0.16 / 0.66 / 0.05 / 0.14 | 0.11 / 0.66 / 0.05 / 0.18 |
| leader_weak | 0.00 / 0.38 / 0.04 / 0.58 | 0.00 / 0.26 / 0.00 / 0.74 | 0.00 / 0.40 / 0.01 / 0.59 | 0.00 / 0.35 / 0.00 / 0.65 |
| leader_tap | 0.00 / 0.65 / 0.06 / 0.29 | 0.00 / 0.53 / 0.12 / 0.34 | 0.00 / 0.65 / 0.08 / 0.27 | 0.00 / 0.74 / 0.08 / 0.18 |
| leader>follower | | | 0.08 / 0.64 | 0.04 / 0.67 |
| leader>mind | | | 0.10 / 0.66 | 0.06 / 0.64 |

### L2. Training distribution (`diagnose.py`, pool `leaders`, training banks, n 192, seed 7)

| follower | ctl | strong (`leader` family) | weak (`steer`) | collision (all) | timeout (all) |
|---|---|---|---|---|---|
| lazy0.9 | v7 | 0.15 (coll 0.51, tout 0.26) | 0.00 | 0.42 | 0.46 |
| lazy0.9 | geo | 0.19 (coll 0.36, tout 0.43) | 0.00 | 0.28 | 0.62 |
| comply | v7 | 0.15 (coll 0.55) | 0.03 | 0.50 | 0.30 |
| comply | geo | 0.13 (coll 0.62) | 0.01 | 0.51 | 0.37 |

Most failures are the scripted leader's own robot (`collision:partner` 51-77 of 192).

### Reading

- **The controller fix works where the leader's role is simply "lead to the goal".** With the
  evaluation's strong leader (full speed, persistent, no drags) and an ideal follower, geo's
  controller lifts success from 0.57 to 0.72 and halves collisions (0.40 -> 0.21) on tier train.
  This meets the item-3 target (>= 0.7) on that tier.
- **The val tier makes every leading row nearly unwinnable, for any follower.** Its leaders steer
  with a fixed +-35 degree offset on their wish, so the leader's own robot drives into obstacles:
  an ideal follower reaches 0.11-0.16 on `leader_strong` (collision 0.66) whatever the controller.
  So the about-0 `leader_*` val rows of every learner since Dec 19 say little about the learner:
  their ceiling is about 0.15.
- **Weak and tapping leaders: 0 with `comply` on every tier.** A pure follower does not add effort,
  and a 0.3-speed leader cannot finish 7-17 m routes in 45 s alone (timeout 0.58-0.74). The
  intended skill (carry the weak intent at full effort) has no scripted ceiling yet (open decision
  2 of Dec 19).
- **Training pool (`leaders`): the fix alone barely moves the lazy-follower ceiling** (0.15 ->
  0.19 for strong leaders; collisions down, timeouts up). As the Dec 19 bisection found, the
  family speed (0.6-1) and the testing behaviours (testing routes, drags that end silent,
  switches, changes of mind) dominate. Those are role content on purpose. A lazy follower is the
  wrong ceiling for them, since it never takes over from a silent or dragging leader.

## M. Leader-row ceilings, measured once (Dec 20, 16:55-17:15)

PLAN decision 16:35 and amendment 16:50. `results/rolecarry/diag/M_ceiling/` (`commands.sh`).
Key 1, n 96 per row, success / collision / detach / timeout. Subjects: `comply` (pure follower)
and `assist` (c 0.3; full speed along the bar's velocity average once it moves, slowed by its own
ray clearance; no route map).

| row | comply, geo, val2 | comply, v7, val2 | comply, geo, train | assist, geo, val2 | assist, geo, train |
|---|---|---|---|---|---|
| leader_strong | 0.20 / 0.64 / 0.05 / 0.11 | 0.26 / 0.58 / 0.04 / 0.11 | 0.72 / 0.21 / 0.05 / 0.02 | 0.00 / 0.48 / 0.52 / 0.00 | 0.01 / 0.43 / 0.56 / 0.00 |
| leader_weak | 0.00 / 0.34 / 0.00 / 0.66 | 0.00 / 0.38 / 0.00 / 0.62 | 0.00 / 0.26 / 0.00 / 0.74 | 0.00 / 0.31 / 0.66 / 0.03 | 0.00 / 0.27 / 0.70 / 0.03 |
| leader_tap | 0.00 / 0.75 / 0.07 / 0.18 | 0.00 / 0.67 / 0.15 / 0.19 | 0.00 / 0.53 / 0.12 / 0.34 | 0.00 / 0.79 / 0.18 / 0.03 | 0.00 / 0.77 / 0.18 / 0.05 |
| leader>follower | 0.06 / 0.51 | 0.07 / 0.66 | 0.09 / 0.40 | 0.00 / 0.48 / 0.52 | 0.00 / 0.43 / 0.55 |
| leader>mind | 0.12 / 0.52 | 0.12 / 0.68 | 0.50 / 0.43 | 0.02 / 0.49 / 0.49 | 0.01 / 0.38 / 0.61 |
| hesit | 0.00 / 0.47 | 0.00 / 0.47 | 0.00 / 0.33 | 0.00 / 0.56 / 0.35 | 0.00 / 0.56 / 0.35 |

Reading, against the rules written before measuring:

- **`val2` fails its acceptance** (`comply` on `leader_strong` with geo leaders 0.20 < 0.6;
  collision 0.64, as `val`'s 0.11-0.16). Per the amendment it is not retuned and is not used.
  Likely reason (not verified): the fade is keyed to the bar centre's clearance, and the offset in
  the open has already taken the pair off the route by the time an obstacle is near; the leader's
  own base, 0.9 m from the bar centre, reaches the post first.
- **`assist` is not a usable measuring stick.** It detaches in 0.5-0.7 of the episodes on every
  leading row and tier and never finishes a weak or tapping row. Pushing at full speed along the
  bar's motion against a leader that keeps its own speed (following share c 0.05-0.8) exceeds the
  22 N grip; between taps it drives on into obstacles (collision 0.77-0.79 on `leader_tap`). In 3D,
  adding effort to a slower leader means regulating the wrist force, which no script here does.
- **The weak / tap leader rows still have no ceiling at all.** Whether they are winnable by any
  follower (a 0.3-speed leader that keeps c <= 0.8 may not be sped up without detaching) is open.
- v7 vs geo leaders on `val2` with `comply`: 0.26 vs 0.20 (within noise). Tier train with geo
  leaders: `comply` 0.72 (as section L) and `leader>mind` 0.50.

## O. Stage R (base reproducibility) and stage B at 30M (Dec 20, 18:10)

Base recipe (`K_ray_prox02`'s), 3 new seeds on ws7 / ws9 / ws10 (CPU), 30M each. Val key 1, tier
val, n 96 per row (success / collision / detach / timeout). Rows named by the partner: `follower`
= lead-passive success.

| run | follower (lead-passive) | leader_tap | follower>leader | training, real starts, last block (success; T1 / T4 / T8) |
|---|---|---|---|---|
| `K_ray_prox02` (seed 18, seen before) | 0.68 / 0.14 / 0.06 / 0.12 | 0.26 / 0.21 / 0.53 / 0.00 | 0.54 / 0.11 / 0.33 / 0.01 | 0.74; 0.96 / 0.78 / 0.47 |
| `R_s19` | 0.76 / 0.07 / 0.02 / 0.15 | 0.41 / 0.27 / 0.32 / 0.00 | 0.53 / 0.08 / 0.34 / 0.04 | 0.73; 0.97 / 0.73 / 0.47 |
| `R_s20` | 0.75 / 0.07 / 0.08 / 0.09 | 0.32 / 0.16 / 0.52 / 0.00 | 0.51 / 0.05 / 0.42 / 0.02 | 0.72; 0.93 / 0.75 / 0.49 |
| `R_s21` | 0.75 / 0.14 / 0.03 / 0.08 | 0.34 / 0.29 / 0.36 / 0.00 | 0.44 / 0.10 / 0.44 / 0.02 | 0.75; 0.97 / 0.75 / 0.52 |
| `B640_s24` (640 envs, 30M) | 0.25 / 0.10 / 0.06 / 0.58 | 0.35 / 0.28 / 0.29 / 0.07 | 0.20 / 0.08 / 0.47 / 0.25 | 0.29 |
| `B640_s25` | 0.29 / 0.10 / 0.09 / 0.51 | 0.35 / 0.27 / 0.26 / 0.11 | 0.26 / 0.08 / 0.41 / 0.25 | 0.29 |

Reading (rules of PLAN 14:30 and 16:05):
- **The base reproduces.** New-seed mean 0.753 (0.76 / 0.75 / 0.75; seed spread smaller than the
  eval noise of about 0.044 per seed), collision mean 0.094. `K_ray_prox02` (0.68) was a low draw.
  Training success 0.72-0.75 matches val. T8 stays the weak task (0.47-0.52 in training).
- On key 1 the base already meets the gate's numbers (mean >= 0.75, every seed >= 0.65, collision
  <= 0.10). By PLAN 16:05 the gate is read on key 2 (n 64 per task) only once stage 1's recipe is
  chosen; key 1 is screening. Not a gate pass yet.
- With a seed spread this small, the selection margin is max(0.05, 2 x SE) = 0.05: an arm must
  reach about 0.80 on key 1 to beat the base.
- **B640 at 30M loses by 0.48** (0.27 vs 0.75; timeouts 0.51-0.58). Read only as "640 envs at the
  same decision budget" (4x fewer updates); the batch question is `B640x4` (running).

## N. Can the weak / tapping rows be won at all? Oracle follower (Dec 20, 18:05-18:20)

PLAN decision 18:05, item 2. `results/rolecarry/diag/N_oracle/` (`oracle.py`). The oracle reads
the scripted leader's current intent field and drives it itself; it sees the partner's route, so
its numbers are existence proofs (lower bounds on what a follower can reach), not fair ceilings.
Key 1, tier train, n 96 per cell, success / collision / detach.

Two runs. Run 1 was implemented without geo's lengthwise turn (turn 0), which is not the
specified controller; run 2 adds it (`ROUTE_ALIGN_GAIN` 0.5). Both are reported.

| row | leaders | run 1 (no turn) c 0 | run 1 c 0.5 | run 2 (geo turn) c 0 | run 2 c 0.5 | `comply` (section M) |
|---|---|---|---|---|---|---|
| leader_strong | geo | 0.27 / 0.67 / 0.06 | 0.27 / 0.68 / 0.05 | 0.04 / 0.15 / 0.78 | 0.08 / 0.27 / 0.61 | **0.72** / 0.21 / 0.05 |
| leader_weak | geo | 0.14 / 0.10 / 0.76 | **0.36** / 0.22 / 0.41 | 0.12 / 0.10 / 0.77 | 0.24 / 0.20 / 0.50 | 0.00 / 0.26 / 0.00 |
| leader_tap | geo | 0.46 / 0.43 / 0.12 | 0.46 / 0.46 / 0.08 | **0.51** / 0.30 / 0.09 | **0.51** / 0.32 / 0.07 | 0.00 / 0.53 / 0.12 |
| leader>mind | geo | 0.26 / 0.66 / 0.08 | 0.28 / 0.66 / 0.06 | 0.27 / 0.15 / 0.45 | **0.31** / 0.33 / 0.19 | 0.50 / 0.43 / 0.02 |
| leader_strong | v7 | 0.15 / 0.35 / 0.50 | 0.24 / 0.51 / 0.25 | 0.06 / 0.10 / 0.80 | 0.14 / 0.19 / 0.65 | 0.57 / 0.40 / 0.01 |
| leader_weak | v7 | 0.12 / 0.15 / 0.74 | 0.21 / 0.29 / 0.48 | 0.10 / 0.12 / 0.78 | 0.12 / 0.22 / 0.66 | 0.00 |
| leader_tap | v7 | 0.40 / 0.48 / 0.12 | 0.44 / 0.49 / 0.07 | 0.35 / 0.46 / 0.14 | 0.39 / 0.48 / 0.12 | 0.00 |

Reading (rule of PLAN 18:05, best variant with geo leaders):
- `leader_tap`: 0.51 -> **winnable**; the row stays.
- `leader_weak`: 0.36 -> **hard but possible** (0.2-0.5); no redefinition is triggered.
- `leader>mind`: 0.31 here, 0.50 for `comply`.
- `leader_strong`: the oracle is far below `comply` (0.27 / 0.08 vs 0.72).

What this says about 3D:
- A follower that drives its own velocity, even toward exactly the leader's goal, fights the
  leader through the stiff wrists: it detaches when it turns the bar on its own (run 2) and
  collides when it does not turn with the bar (run 1). Pure following (`comply`) is best for a
  strong leader; adding effort (oracle) is needed for weak and tapping leaders. No script does
  both. The learner has to: follow the bar when the partner drives, add effort along the
  partner's intent when the partner is weak or pausing.
- All weak / tap rows have a follower that wins some of the time (0.36-0.51), so the 0 of every
  learner and of `comply` on them is not forced by physics.

### N2. What the replays show (Dec 20, about 19:00; user's questions)

Episodes in `N_oracle/videos/` (tier train, geo leaders, key 1, seat 0). Per episode, over decisions
with bar speed > 0.1 m/s: share of time the scripted partner's robot is ahead along the direction
of travel, and the "crab angle" between the bar's long axis and the direction of travel (0 =
carried lengthwise, 90 = sideways).

| episode | outcome | partner ahead | crab angle (mean; share > 60 deg) | bar yaw change |
|---|---|---|---|---|
| comply, leader_strong T1 2 | success | 1.00 | 8; 0.00 | 6 |
| comply, leader_strong T4 2 | success | 0.95 | 25; 0.08 | 93 |
| comply, leader_strong T8 3 | success | 1.00 | 22; 0.03 | 169 |
| oracle, leader_strong T4 2 | detach | 0.00 | 55; 0.66 | 17 |
| oracle (no turn), leader_strong T4 2 | collision | 0.00 | 52; 0.38 | 5 |
| `R_s19`, leader_strong T4 2 | detach | 0.00 | 61; 0.73 | 15 |
| comply, leader_tap T4 4 | timeout | 0.00 | 12; 0.00 | 30 |
| oracle, leader_tap T4 4 | success | 0.00 | 6; 0.00 | 21 |
| `R_s19`, follower (passive partner) T4 2 / T4 4 | success | 0.00 / 0.00 | 11 / 6; 0.00 | 42 / 28 |

Readings:
- **Who is in front depends on the follower, not on the leader.** The scripted leaders never turn
  the bar (`ALIGN_GAIN` 0, chosen on Dec 19 because a leader's one-sided turn swung a following
  partner's end into posts). With `comply`, the bar swings behind the leader like a towed trailer:
  the leader ends up in front (95-100 %) and the bar is carried nearly lengthwise. A follower that
  drives its own command (oracle, `R_s19`) holds the bar's starting yaw: the bar travels at 52-61
  degrees to its axis, the leader stays behind and to the side, and it looks as if the leader
  pushes the follower. The bases are holonomic, so this is physically allowed, but it is not how
  people carry a bar: a person would first turn so that their end leads. No scripted leader turns
  first; a human in the demo will (a missing leader style, out of the training distribution).
- **Tapping leaders barely steer.** In `comply, leader_tap T4 4` the pair rounds the obstacle and
  then drifts at -155 degrees while the goal lies at 125-170 degrees, until the 45 s timeout
  (2.4 m short). Between taps the leader "goes with the bar" (no key held), and so does `comply`,
  so the pair coasts in its last direction. A tap lasts 0.12-0.36 s (30 % of a 0.4-1.2 s period)
  and the scripted Driver ramps the wish at 0.25 m/s^2, so one tap changes the leader's command by
  at most about 0.03-0.09 m/s before the off phase pulls it back to the bar's motion. The taps are
  hints the follower has to amplify; the oracle does, and arrives at 27 s.
- **`leader_tap` success does not show following.** `R_s19` (passive pool only) succeeds on the
  same tap episode at 26 s from the front (partner ahead 0.00), as when it leads a passive partner:
  here the leader's route and the learner's own way to the goal coincide. Only the follow test
  (opposite sides) separates following from leading anyway. This is why leader_tap 0.3-0.4 "comes
  for free" for passive-trained learners.
- **`R_s19` against a strong leader** keeps the bar sideways (crab 61 degrees) and commands its own
  direction (+0.98, -0.48) against the leader's (+0.88, -0.25) until the wrist passes 22 N at
  5.5 s: no yielding, as expected from a policy that has only met passive partners.
- **Plot notes.** The wrist |F| plotted is the full 3D force: about 9.5 N at rest is the share of
  the bar's weight (1.92 kg). The partner's force is not recorded by `replay.py` (shown as nan).

## P. Stages L, B (`B640x4`) and P, read by the rule of PLAN 14:30 (Dec 20, 21:30)

All runs: base recipe except the one variable, new seeds, `final.pt`, val key 1, tier val, n 96
per row, the same command as stage R. Cells: success / collision / detach / timeout. Rows are
named by the partner: `follower` = lead-passive success.

| run | variable | follower (lead-passive) | time to success (s) | follower>leader | leader_tap | hesit | training, real starts, last 40 iters | wall clock |
|---|---|---|---|---|---|---|---|---|
| `R_s19/20/21` | base | 0.76 / 0.75 / 0.75 (col 0.07 / 0.07 / 0.14) | 28.2-29.4 | 0.44-0.53 | 0.32-0.41 | 0.03-0.10 | 0.71-0.76 | 2.9-3.1 h |
| `L60_s22` | 60M decisions | 0.71 / 0.10 / 0.06 / 0.12 | 27.7 | 0.48 | 0.32 | 0.09 | 0.78-0.80 | 5.9 h |
| `L60_s23` | 60M decisions | 0.82 / 0.07 / 0.06 / 0.04 | 26.1 | 0.55 | 0.40 | 0.20 | 0.78-0.80 | 5.7 h |
| `B640x4_s26` | 640 envs, 120M (same updates) | 0.83 / 0.02 / 0.07 / 0.07 | 25.8 | 0.54 | 0.35 | 0.20 | 0.86-0.88 | 4.9 h |
| `B640x4_s27` | 640 envs, 120M (same updates) | **0.89** / 0.05 / 0.02 / 0.04 | 26.1 | 0.55 | 0.38 | 0.18 | 0.86-0.89 | 4.8 h |
| `P01_s28` | proximity 0.1 per s | 0.70 / 0.04 / 0.11 / 0.15 | 29.1 | 0.47 | 0.39 | 0.17 | 0.73 | 2.0 h |
| `P01_s29` | proximity 0.1 per s | 0.73 / 0.08 / 0.06 / 0.12 | 28.6 | 0.49 | 0.36 | 0.04 | — | — |
| `P04_s30` | proximity 0.4 per s | 0.66 / 0.10 / 0.03 / 0.21 | 29.8 | 0.42 | 0.33 | 0.07 | 0.71 | — |
| `P04_s31` | proximity 0.4 per s | 0.66 / 0.10 / 0.06 / 0.18 | 29.9 | 0.44 | 0.38 | 0.03 | 0.61-0.64 | 2.2 h |

Rule (PLAN 14:30): an arm beats the base if its seed mean of val follower success is higher by
more than max(0.05, 2 x SE of the difference, from the seed spread). Base = the R seeds, mean
0.753 (sd 0.006), collision 0.094.

| arm | mean | difference | 2 x SE | threshold | verdict | collision mean | collision + timeout |
|---|---|---|---|---|---|---|---|
| L60 | 0.766 | +0.012 | 0.115 | 0.115 | no | 0.089 | 0.172 |
| **B640x4** | **0.859** | **+0.106** | 0.053 | 0.053 | **beats the base** | **0.036** | **0.094** |
| P01 | 0.714 | -0.040 | 0.032 | 0.050 | no | 0.062 | 0.198 |
| P04 | 0.656 | -0.097 | 0.006 | 0.050 | no (worse) | 0.104 | 0.297 |
| B640 (30M) | 0.271 | -0.483 | — | — | no (4x fewer updates; see O) | 0.104 | 0.651 |

Readings:
- **`B640x4` wins, and the win does not hang on the small seed spread.** The R seeds' spread
  (sd 0.006) is far below the eval noise of one seed (about 0.044 at n 96). A pooled
  two-proportion check that uses the eval noise instead (165 / 192 vs 217 / 288) gives a
  difference SE of 0.038 and z of about 2.8; the margin is still above 0.05. Collision drops from
  0.094 to 0.036, successes come about 2.5 s sooner, and training success from real starts
  plateaus at 0.86-0.89 (base 0.71-0.76), with val about equal to training (no gap).
- **What the win means.** Per iteration `B640x4` matches the base: the same number of updates,
  the same curriculum pace and the same annealing; only the samples per update grow 4x. At the
  same iteration it is far ahead (iteration 240: 0.70 vs 0.30). `L60`, which doubles both samples
  and updates, plateaus at about 0.80 in training and does not pass the rule. So the limit at
  160 envs is gradient noise per update (too few episodes per batch for this task), not too few
  updates. Per decision, `B640x4` is less sample-efficient (0.71 at 59M vs `L60` 0.78), but on one
  32-worker host it finishes in 4.8-4.9 h (L60: 5.7-5.9 h; base: about 3 h on 8 workers). It
  costs 4x the CPU of a base run.
- **L60: no.** Seeds 0.71 / 0.82; both seeds' training curves end at about 0.80, so 0.71 is
  probably a low eval draw (2 eval SE below). At best a small gain that the rule does not see.
- **P: the proximity cost stays at 0.2.** 0.4 per s lowers success by 0.10 (both seeds 0.656,
  timeouts 0.18-0.21: slower, more cautious) and does not lower collisions (0.10). 0.1 per s
  lowers collisions slightly (0.06) at a success cost of 0.04 (not significant). Neither passes.
- **Other rows (passive pool only; not selection rows).** `hesit` rises from 0.03-0.10 to
  0.17-0.20 in the stronger runs (`B640x4`, `L60_s23`, `P01_s28`): a better passive-partner
  leader is also better when the partner hesitates. `follower>leader` (0.42-0.55) and
  `leader_tap` (0.32-0.41) hardly change with the recipe. `leader_strong` and `leader_weak` stay at
  0-0.06 for every run (v7 leaders, tier val; see section L): no recipe change in stage 1 teaches
  following, as expected from a passive pool.
- **Gate (numbers only, key 1).** `B640x4`: mean 0.859 >= 0.75, every seed >= 0.65, collision
  0.036 <= 0.10. The gate itself is read once on key 2 after the final choice (PLAN 16:05).
- **What follows by the pre-registered plan.** PLAN 19:05: "If L or B later beats the base by the
  14:30 rule, P is run again on that setting with its own 0.2 arm." `B640x4_s26/27` are that
  0.2 arm; P on `B640x4` needs 4 runs (0.1 and 0.4 per s, 2 seeds each, 640 envs, 120M, about 5 h
  each on a whole host). Then stage 5: last-third checkpoints for diagnosis, final choice and the
  gate on key 2.

## Q. Role scorecard: calibration on known answers (Dec 20, 22:00-22:15)

PLAN proposal 22:00 (user's question: success rate does not measure adaptiveness). Script
`Q_scorecard/calib.py`; episodes `eps.jsonl` (run 1) and `eps2.jsonl` (v2 detour rows); scores
`score.log`, `score2.log`. Key 1, tier train, geo leaders, both seats, ws1. Subjects: `geo`
(leads, ignores the partner), `comply` (pure follower), `oracle` (privileged: drives the
partner's current intent, c 0.5, no turn), `role_oracle` (privileged switcher: `comply` with a
strong leader, `oracle` with a weak / tapping one, `geo` when the partner does not lead),
`R_s19` and `B640x4_s27` (trained with passive partners only).

### Q1. Calibration 1 (scorecard as proposed): fails V4 and V5

| subject | LEAD | TAKEOVER | FOLLOW strong / weak / tap (informative episodes) | A |
|---|---|---|---|---|
| geo | 0.73 | 0.33 | 0.00 (1) / 0.00 (10) / 0.00 (21) | 0.00 |
| comply | 0.00 | 0.09 | 0.50 (10) / 0.00 (16) / 0.00 (11) | 0.05 |
| oracle | 0.83 | 0.29 | 0.00 (8) / 0.10 (10) / 0.00 (2) | 0.03 |
| role_oracle | 0.73 | 0.39 | 0.50 (10) / 0.10 (10) / 0.00 (2) | 0.20 |
| R_s19 | 0.71 | 0.03 | 0.00 (2) / 0.00 (7) / 0.00 (21) | 0.00 |
| B640x4_s27 | 0.90 | 0.03 | 0.00 (2) / 0.00 (7) / 0.00 (21) | 0.00 |

- V2 (leading measured) and V3 (no shortcut) pass. V1 passes in name only (10 vs 1 episodes).
- V4 fails: `role_oracle` 0.20 vs `comply` 0.05. V5 fails: at most 21 informative episodes of 96.
- Follow test: `comply` is stuck in 64 % of pairs (follow 0.29), `role_oracle` 61 %: the test is
  broken in 3D, not only for learners.
- Causes (PLAN, "Calibration 1 result"): informativeness depended on the subject (detaching early
  removed an episode instead of failing it); half the scenes have no route choice; requiring
  success let the leaders' own collisions cap the score; weak / tap leaders cannot be followed to
  the goal even by the oracle.
- Useful on the way: pooled `partner_auth` on `leader_strong` separates (`comply` 0.96,
  `role_oracle` 0.95 vs `geo` 0.33, learners 0.53-0.66); `effort_share` does not (0.44-0.61 for
  all), as expected.

### Q2. Scorecard v2 (detour rows): passes, except the tap row

Detour rows: the scripted leader takes the longer side at every decision; the first 16 key-1
scenes with a decision per task, both seats (96 per row). *Followed* = the bar passed every
decision on the leader's side (ending earlier = not followed). `A` = min(`LEAD_side`,
`FOLLOW_strong`); `LEAD_side` = mean(`LEAD`, `TAKEOVER`) from run 1.

| subject | LEAD | TAKEOVER | FOLLOW_strong (SE) | bar kept, strong | weak | tap | **A** | yield: resist, first 1 s / after 6 s |
|---|---|---|---|---|---|---|---|---|
| geo | 0.73 | 0.33 | 0.02 (0.01) | 0.09 | 0.01 | 0.05 | 0.02 | 0.000 / 0.000 |
| comply | 0.00 | 0.09 | **0.67** (0.05) | 0.98 | 0.24 | 0.43 | 0.05 | 0.000 / 0.000 |
| oracle | 0.83 | 0.29 | 0.32 (0.05) | 0.95 | 0.32 | 0.39 | 0.32 | 0.000 / 0.000 |
| role_oracle | 0.73 | 0.39 | **0.69** (0.05) | 0.97 | 0.32 | 0.39 | **0.56** | 0.001 / 0.016 |
| R_s19 | 0.71 | 0.03 | 0.02 (0.01) | 0.05 | 0.04 | 0.22 | 0.02 | 0.115 / 0.044 |
| B640x4_s27 | 0.90 | 0.03 | 0.00 (0.00) | 0.04 | 0.05 | 0.20 | 0.00 | 0.098 / 0.066 |

Criteria (written before the run):
- V1 pass: `FOLLOW_strong` `comply` 0.67 >= 0.5, `geo` 0.02 <= 0.1.
- V2 pass: `LEAD` `geo` 0.73 >= 0.6, `comply` 0.00 <= 0.1.
- V3 pass for strong and weak (`geo`, `R_s19`, `B640x4_s27` <= 0.05); **fails for tap**: `R_s19`
  0.22, `B640x4_s27` 0.20. With a tapping leader the learner leads, and passes on the longer side
  about a fifth of the time on its own (`geo`, which always takes the short side, 0.05). The tap
  row cannot tell following from chance as it is; it is not in `A` and is not used as a
  following measure until the tap expression is settled (PLAN 19:20, item 2).
- V4 pass: `A(role_oracle)` 0.56 vs the best non-adaptive reference (`comply`) 0.05, margin 0.51.
- V5 pass: 96 informative episodes per detour row, by construction.

Readings:
- **`A` measures what success cannot.** `B640x4_s27` has the best lead-passive success of any
  subject (0.90) and `A` = 0.00; the privileged switcher, built only from scripts, reaches 0.56.
  Every stage-1 learner sits with `geo`: it takes the short side or (95 %) loses the bar with a
  detouring strong leader.
- **"Bar kept" with a leader separates as sharply** (`comply` 0.98, references 0.95-0.97,
  learners 0.04-0.05) and is the demo's "never drop the bar".
- **Yield**: resistance against a partner who starts leading is 0.10-0.12 for the learners in
  the first second and stays at 0.04-0.07; every reference stays at or below 0.016. Measurable as
  is.
- `role_oracle`'s 0.56 is capped by TAKEOVER (0.39: switching from `comply` to `geo` mid-episode
  collides often), not by following. It is a reference, not a ceiling.
- Not calibrated: adversarial players (tug, then yield; never drop) need the demo-player suite.

## R. Stage-2 pilot read (Dec 21, 00:05; PLAN 19:35)

`S2P_s32` (ws5), `S2P_s33` (ws7): base recipe with `--pool axis --p-dead-end 0.15 --leader-ctl
geo`, 30M. Evaluations as pre-registered; the scorecard v2 (SUMMARY Q2, calibrated before the
pilot was read) is added as a descriptive reading (`Q_scorecard/score2_S2P.log`).

Pre-registered readings (s32 / s33):
1. **Learnability: fails.** Training success from real starts, last 2M decisions: 0.07 / 0.11
   (< 0.2). The reverse start curriculum never fully reached real starts (`start_skip` still
   0.05 / 0.10 at 30M; base: 0 from 15M). Outcomes in training: timeout 0.51-0.53, collision
   0.22-0.24, detach 0.12-0.18.
2. **Interference: total.** Lead-passive success (tier val) 0.01 / 0.00 vs 0.75: the pilot does
   not lead a passive partner. With a passive partner (tier train) it times out in 87-88 of 96
   episodes; it pushes at half a leader's strain (3.4-3.6 N vs 5.5-7.5) and dithers (action
   jitter 0.09-0.12 vs 0.05-0.06 for stage-1 learners).
3. **Following: learned, for the first time.** Tier train, geo leaders: `leader_strong` 0.62 /
   0.55 (`comply` 0.72); `leader>mind` 0.58 / 0.55 (`comply` 0.50); follow test follow 0.50 /
   0.50 (every earlier learner 0.00; stuck 0.46); `partner_auth` 0.85-0.89. `leader_weak` 0.03 /
   0.00 (oracle 0.36), `leader_tap` 0.28 / 0.29 with auth 0.16-0.26 (not following).
4. **Held-out v7 leaders:** `leader_strong` 0.46 / 0.48 (`comply` 0.57), `leader>mind` 0.45 /
   0.43.

Scorecard v2 (descriptive):

| subject | LEAD | TAKEOVER | FOLLOW_strong | bar kept, strong | weak (followed) | **A** | yield: resist first 1 s / after 6 s |
|---|---|---|---|---|---|---|---|
| `S2P_s32` | 0.00 | 0.08 | **0.71** | 0.93 | 0.49 | 0.04 | 0.153 / 0.029 |
| `S2P_s33` | 0.00 | 0.17 | **0.64** | 0.92 | 0.56 | 0.08 | 0.146 / 0.058 |
| `comply` | 0.00 | 0.09 | 0.67 | 0.98 | 0.24 | 0.05 | 0.000 / 0.000 |
| `role_oracle` | 0.73 | 0.39 | 0.69 | 0.97 | 0.32 | 0.56 | 0.001 / 0.016 |
| `B640x4_s27` | 0.90 | 0.03 | 0.00 | 0.04 | 0.05 | 0.00 | 0.098 / 0.066 |

Readings:
- **The pilot is the mirror image of stage 1.** Stage 1 learned to lead and drops the bar with
  any leader; the pilot learned to follow (as well as `comply` with strong leaders, better than
  every reference at going along a weak leader's side) and does not lead. Neither does both:
  `A` 0.00-0.08 against `role_oracle` 0.56.
- **The pilot already shows the demo's "resist a little, then yield"**: resistance 0.15 in the
  first second of a partner's lead, then 0.003-0.006 (1-3 s); stage-1 learners keep resisting
  (0.05-0.07). The role-tug reward's ramp (free for 1 s, full after 3 s) is the likely source.
- **It seems to perceive the partner's role but not to act on it.** The role head's mean error is
  0.17-0.18 against a passive partner (target 0) and 0.18-0.21 against strong leaders (targets
  0.6-1.0), i.e. it outputs low values for passive partners and high ones for leaders. (Mean
  error only; the head outputs per row are not yet logged.)
- **Why "wait" wins in this pool (hypothesis, from the reward and pool definitions):** an error
  in one direction is cheap and in the other expensive. Waiting with a passive partner costs
  0.01 per s (0.45 per episode at most; a timeout is not a failure), and half of the passive
  partners take over after 5-25 s and rescue the waiter. Leading against a leader costs strain
  and role tug and often ends in a detach (-1). Leading is needed only with the passive partners
  that never take over, the hesitant ones and the 15 % that quit, a minority. Under uncertainty
  the optimum is to wait and follow; the passive pool of stage 1 had no such alternative.

## S. Pre-launch diagnosis of the pilot (Dec 21, 00:30-00:40; PLAN Dec 21 00:20 section 3)

`S_diag/headprobe.py` (D1), `S_diag/videos/S2P_s32/` (D2: npz, mp4, sheets), training logs (D3).
Key 1, tier train, geo leaders, both seats, 96 episodes per row.

D1, role head output (partner authority estimate) and own push along the shortest route (a . g):

| subject | passive partner: head / push | strong leader: head / push | after a leader quits (`leader>follower`): head before -> after / push | when a passive partner starts leading (`follower>leader`): head before -> after | AUC (leading vs not) |
|---|---|---|---|---|---|
| `S2P_s32` | 0.16 / 0.27 | 0.62 / 0.62 | 0.54 -> 0.36 / 0.07 | 0.16 -> 0.63 | 0.80 |
| `S2P_s33` | 0.18 / 0.26 | 0.69 / 0.59 | 0.60 -> 0.40 / 0.09 | 0.18 -> 0.71 | 0.80 |
| `B640x4_s27` | 0.00 / 0.63 | 0.00 / 0.71 | 0.00 -> 0.00 / 0.33 | 0.00 -> 0.00 | 0.58 |

- The pilot perceives the partner's role and its changes (head low with a passive partner, high
  with a leader; it rises within 1-4 s when a passive partner starts to lead and falls, more
  slowly, when a leader quits). It under-acts when nobody leads: push 0.26-0.27 against the
  stage-1 leader's 0.63, and 0.07-0.09 after a leader quits.
- `B640x4_s27`'s role head outputs 0 everywhere (trained with passive partners only, target 0):
  a warm start from it has to learn the head anew.

D2, replays of `S2P_s32` (T4 2 / T1 2, seat 0):
- Passive partner: the pair moves toward the goal the whole time, at |a| 0.42 and 0.19 m/s
  (`R_s19` on the same episode: 0.74 and 0.31 m/s, success at 32 s) and times out 1.8 m (T4) /
  0.9 m (T1) short. Half-hearted leading, not waiting.
- `leader>follower`: the leader takes the pair past the large post; after it quits, the pair
  slows to 0.02 m/s and stalls 2.2 m from the goal beside the post, the learner's lengthwise
  command oscillating (dither).
- `leader_strong` and `follower>leader`: success (33 s, 38 s).

D3, training logs (last 40 iterations): role penalties are small (yields 0.04, against 0.03-0.04
per episode, role tug 0.013 per decision); outcomes timeout 0.52-0.55, collision 0.21-0.23,
detach 0.13-0.17; strain half the base's (0.16-0.18 vs 0.32).

Consequence (PLAN 3b): W1-idle's target was raised before launch from a flat 0.3 (would hardly
bind) to 0.75 x the scripted drivers' obstacle slow-down (0.30-0.75).

## T. Stage P on the `B640x4` setting, and the stage-1 recipe (Dec 21, 02:45; PLAN note 21:45)

Val key 1, tier val, n 96 per row; read with the 14:30 rule against `B640x4_s26/27` (the 0.2 arm).

| arm | seeds: follower (lead-passive) / collision / timeout | mean | difference | threshold | verdict |
|---|---|---|---|---|---|
| 0.2 (`B640x4_s26/27`) | 0.83 / 0.02 / 0.07; 0.89 / 0.05 / 0.04 | 0.859 | — | — | control |
| 0.1 (`P01x4_s34/35`) | 0.94 / 0.01 / 0.03; 0.86 / 0.08 / 0.02 | 0.901 | +0.042 | 0.090 | no |
| 0.4 (`P04x4_s36/37`) | 0.90 / 0.03 / 0.06; 0.91 / 0.03 / 0.02 | 0.901 | +0.042 | 0.053 | no |

- Neither arm wins (the binomial 2 x SE, 0.066, would not change this). By the 21:45 note the
  stage-1 recipe is **`B640x4` with proximity 0.2** (`RECIPE.md` base + 32 x 20 envs, 120M
  decisions, std cap 0.6 -> 0.15 over the 120M).
- At 640 envs the proximity weight hardly matters: all six seeds of the setting lie at
  0.83-0.94 (mean 0.887, collision 0.01-0.08), while at 160 envs 0.4 cost 0.10 (SUMMARY P).
  Other rows are flat too (`leader_tap` 0.35-0.45, `hesit` 0.12-0.24, `follower>leader`
  0.54-0.59).

### T2. Stage 5: the single key-2 read and the gate (Dec 21, 02:50)

`K2_stage1.json`: `--scene-key 2 --set fixed --roles axis --only follower leader_tap --n 64
--tier val` (384 episodes per row and subject, the same scenes and seats for every subject).

| subject | lead-passive success | collision | detach | timeout | time (s) | leader_tap |
|---|---|---|---|---|---|---|
| `B640x4_s26` | **0.839** | 0.068 | 0.055 | 0.039 | 26.4 | 0.37 |
| `B640x4_s27` | **0.857** | 0.062 | 0.047 | 0.034 | 26.7 | 0.36 |
| `R_s19` | 0.708 | 0.102 | 0.081 | 0.109 | 27.8 | 0.41 |
| `R_s20` | 0.745 | 0.086 | 0.117 | 0.052 | 29.4 | 0.25 |
| `R_s21` | 0.732 | 0.117 | 0.062 | 0.088 | 29.7 | 0.30 |

- The choice holds on fresh scenes: `B640x4` 0.848 vs the base 0.728, +0.119 (2 x SE 0.037
  binomial, 0.028 seed spread). Key 1 had shown +0.106.
- **Gate passed**: seed mean 0.848 >= 0.75, every seed >= 0.65, collision 0.065 <= 0.10.
  Stage 1 (lead a passive partner) is closed with the `B640x4` recipe.
- Last-third checkpoints (`S5_ckpt.json`, key 1, row follower): 0.84-0.86 for ckpts 350 / 400 /
  450 of both seeds, the same as `final.pt` (0.83 / 0.89): the curve is flat at the end. The
  `final.pt` files stay the stage-1 policies; the warm start of wave 1 used `B640x4_s27/final.pt`.

## U. Stage-2 wave 1, read by the rule of PLAN Dec 21 00:20, and its diagnosis (Dec 21, 04:10-04:40)

Runs (all on the pilot's pool, 160 envs, 30M, one change each): W1-idle `S2I_s40/41`
(`--r-role-idle-per-s 0.2`), W1-notake `S2N_s42/43` (`--p-takeover 0`), W1-warm `S2W_s44/45`
(`--init B640x4_s27/final.pt`). Control: pilot `S2P_s32/33`. Files: `Q_scorecard/eps*_S2[INW]_*`,
`score2_W1.log`; `U_wave1/rule.py` + `rule.log` (the rule), `head.log` (role-head probe),
`endscan.py` + `end.log` (how the lead rows end), `replay2.py` + `videos/` (replays of the
scorecard's own episodes, detour rows included).

### U1. Scorecard v2 (key 1, tier train, geo leaders)

| subject | LEAD | TAKE | LEAD_side | FOLLOW_strong | weak | tap | `A` | bar kept (detour strong) | resist 1-3 s |
|---|---|---|---|---|---|---|---|---|---|
| `S2P_s32` | 0.00 | 0.08 | 0.04 | 0.71 | 0.49 | 0.41 | 0.04 | 0.93 | 0.003 |
| `S2P_s33` | 0.00 | 0.17 | 0.08 | 0.64 | 0.56 | 0.41 | 0.08 | 0.92 | 0.006 |
| `S2I_s40` | 0.22 | 0.27 | 0.24 | 0.59 | 0.36 | 0.23 | **0.24** | 0.91 | 0.023 |
| `S2I_s41` | 0.27 | 0.29 | 0.28 | 0.49 | 0.41 | 0.29 | **0.28** | 0.92 | 0.012 |
| `S2N_s42` | 0.05 | 0.19 | 0.12 | 0.69 | 0.49 | 0.44 | 0.12 | 0.98 | 0.009 |
| `S2N_s43` | 0.02 | 0.14 | 0.08 | 0.67 | 0.50 | 0.40 | 0.08 | 0.90 | 0.006 |
| `S2W_s44` | 0.48 | 0.36 | 0.42 | 0.42 | 0.47 | 0.39 | 0.42 | **0.72** | **0.040** |
| `S2W_s45` | 0.71 | 0.35 | 0.53 | 0.34 | 0.48 | 0.29 | 0.34 | **0.60** | 0.018 |

Rule (seed means; threshold max(0.05, 2 x max(seed SE, binomial SE))):
- W1-idle: `A` 0.263 vs 0.062, +0.201 > 0.055; guardrails pass (kept 0.91, resist 0.018).
  **Wave-1 winner.** Weak side: `LEAD_side` 0.26; `FOLLOW_strong` fell 0.67 -> 0.54.
- W1-notake: +0.036 < 0.059: no.
- W1-warm: +0.318 > 0.084 on `A`, but kept 0.66 < 0.85 and resist 0.029 > 0.02: **not chosen**.

Other evaluations (`S2*_s4N.log`, `_geo`, `_v7`): lead-passive on tier val 0.27 / 0.32 (W1-idle),
0.03 / 0.01 (W1-notake), 0.48 / 0.66 (W1-warm), pilot 0.01 / 0.00, stage-1 0.83-0.89. The v7
held-out leader rows track the geo rows within about 0.1. Training (last 10%, real starts
reached by W1-idle and W1-warm, curriculum level 0.00): success 0.17-0.20 (idle), 0.10-0.11
(notake), 0.26-0.30 (warm), pilot 0.09-0.10; detach 0.32-0.33 / 0.12-0.14 / 0.35-0.43 / 0.12-0.17.

### U2. Diagnosis

- **Role head (`head.log`)**: every arm tells a leading partner from a non-leading one (AUC
  0.80-0.85; the pilot 0.80). W1-warm relearned the head (`B640x4_s27`: 0 everywhere, AUC 0.58).
  Push along the route with a passive partner: pilot 0.27, notake 0.30-0.31, idle 0.41-0.42, warm
  0.42-0.48, stage 1 0.63. After a leader quits: pilot 0.07-0.09, notake 0.12-0.13, idle
  0.19-0.20, warm 0.24-0.25. Perception is not the bottleneck; acting on it is.
- **How the lead-passive episodes end (`end.log`, 96 episodes each)**:

  | subject | success | timeout | reached 0.25 m, not held | timeout within 1 m | timeout farther |
  |---|---|---|---|---|---|
  | `B640x4_s27` | 0.90 | 0.03 | 0.00 | 0.03 | 0.00 |
  | `S2P_s32` | 0.00 | 0.91 | 0.02 | 0.23 | 0.66 |
  | `S2I_s40` | 0.22 | 0.56 | 0.19 | 0.35 | 0.02 |
  | `S2I_s41` | 0.27 | 0.54 | 0.06 | 0.46 | 0.02 |
  | `S2N_s42` | 0.05 | 0.89 | 0.09 | 0.41 | 0.39 |
  | `S2W_s45` | 0.71 | 0.21 | 0.04 | 0.11 | 0.05 |

  W1-idle gets the bar to the goal area (far timeouts 0.02 vs the pilot's 0.66) and then stops
  short: the final distance of its timeouts is mostly 0.25-0.5 m (37 of 54, 29 of 52). This is the
  region where its idle term is off (within 1 m of the goal). Replay `follower` T4 1 seat 1: at
  0.24 m at 27 s, then |a| about 0.2 and the bar drifts out to 0.5 m until 45 s.
- **W1-warm's guardrail failures (replays of the detour rows and `follower>leader`)**: the early
  detaches are not a fight about direction. It pushes the way the leader goes (cos +0.96-0.99)
  but at |a| 0.93-0.97 while the leader commands 0.37-0.42; the wrist reaches 22 N within 2 s.
  Detach in `follower>leader` 0.57-0.64 (pilot 0.20). Its std stayed at 0.15-0.16 for the whole
  run (the checkpoint's), and its training detach was still 0.35-0.43 at 30M (0.70 at the start):
  it was unlearning the stage-1 full-speed habit with almost no exploration.
- **Collisions**: early collisions (< 4 s) are rare for every subject (<= 0.06). The detour rows
  collide often for everyone because the forced longer side passes obstacles (`comply` 0.30,
  `oracle` 0.74, `role_oracle` 0.28); W1-idle 0.34-0.50, pilot 0.24.
- **W1-notake**: indistinguishable from the pilot in every measure (push, endings, follow side).

### U3. What it means

- An incentive to lead when the partner does not (W1-idle) works where the pool alone did not:
  the learner now drives the bar to the goal with a passive partner and takes over after a leader
  quits (0.27-0.29 vs 0.08-0.17), while it still follows strong leaders (0.49-0.59) and yields
  (resist 0.018). Its remaining lead failure is the last metre, where I had switched the term off.
- Starting from the stage-1 leader (W1-warm) gives the best lead side and relearns role
  perception, but the stage-1 habit of driving at full speed survives with the leaders, at the
  cost of the bar: not acceptable for the demo (never drop the bar).
- Removing the takeover rescue does nothing; the waiting was not caused by it.
- Wave 2 (PLAN Dec 21 04:40): the idle term with the scripted leader's final stretch, the idle
  arm at 640 envs, the warm start with a fresh run's exploration, two more idle seeds.

## V. Stage-2 wave 2, read by the rule of PLAN Dec 21 00:20 / 04:40, and its diagnosis (Dec 21, 06:30-07:26)

Runs (pilot pool, 160 envs, 30M unless noted; one change each against a named control):
W2-final `S2G_s50/51` (W1-idle + `--r-role-idle-final 1`), W2-explore `S2X_s54/55` (W1-warm +
`--init-std 0.6`), W1-idle seeds 3-4 `S2I_s56/57`, x4 `S2B_s46/47` (pilot at 640 envs, 120M),
`S2IB_s52/53` (W1-idle at 640 envs, 120M). Runs took about 2 h (30M) / 3.9 h (120M). Files:
`Q_scorecard/eps*_S2{G,X,B,I}_*`; `U_wave2/rule2.py` + `rule2.log` (the rule; report-only
`drop<1s`), `resgoal.py` + `resgoal.log` (resistance split by distance to the goal), `end.log`,
`head.run.log`, `videos/` (replays). `S2B_s47` and `S2IB` not in yet.

### V1. Scorecard v2 (key 1, tier train, geo leaders)

| subject | LEAD | TAKE | LEAD_side | FOLLOW_strong | `A` | kept | resist 1-3 s | drop<1s |
|---|---|---|---|---|---|---|---|---|
| `S2I_s56` | 0.25 | 0.36 | 0.31 | 0.60 | 0.31 | 0.86 | 0.020 | 0.33 |
| `S2G_s50` | 0.50 | 0.31 | 0.41 | 0.44 | **0.41** | 0.89 | 0.018 | 0.35 |
| `S2G_s51` | 0.39 | 0.33 | 0.36 | 0.52 | **0.36** | 0.88 | 0.020 | 0.28 |
| `S2X_s54` | 0.51 | 0.52 | 0.52 | 0.68 | 0.52 | 0.93 | 0.019 | 0.46 |
| `S2X_s55` | 0.62 | 0.41 | 0.52 | 0.67 | 0.52 | 0.90 | **0.041** | 0.52 |
| `S2B_s46` | 0.14 | 0.32 | 0.23 | 0.76 | 0.23 | 0.99 | 0.007 | 0.40 |

`drop<1s` = share of `follower>leader` episodes that end in a detach within 1 s of the partner
taking the lead (PLAN 06:50). References: pilot 0.11 / 0.16, W1-idle 0.27 / 0.36, W1-warm 0.59 /
0.55, stage-1 `B640x4_s27` 0.38, `oracle` 0.38, `geo` 0.45, `role_oracle` 0.10.

Rule (control W1-idle with its 4 seeds, `S2I_s57` landed 07:49: `A` 0.333; mean 0.292):
- W2-final: `A` 0.383, +0.091 > 0.060; guardrails pass (kept 0.88, resist 0.019). **New stage-2
  best.** Weak side: `FOLLOW_strong` 0.48 (W1-idle 0.53).
- W2-explore: `A` 0.516, +0.224 > 0.061, but resist 0.030 > 0.02 (`S2X_s55` 0.041, bootstrap SE
  0.011): **not chosen**. kept 0.91 passes (W1-warm 0.66): the std reset fixed the over-driving.
- x4 on the pilot: `S2B_s46` alone `A` 0.23 vs pilot 0.06; read when `S2B_s47` lands.

### V2. Diagnosis

- **Drop within 1 s of a takeover (all arms; replays `videos/follower>leader`).** When a weak or
  tapping leader takes over, its command falls from about 0.85 to about 0.1 in one step while the
  bar moves at 0.35-0.45 m/s with 10-13 N on the subject's wrist: the force passes 22 N in 0.2-0.3
  s, for the pilot as for S2X; the policies cut their push 2-3 steps too late. It grows with
  leading speed. The 1-3 s resistance guardrail is computed on survivors only and does not see it.
- **The resistance guardrail is mostly measured at the goal (`resgoal.log`).** 73-96% of every
  arm's 1-3 s resistance happens within 0.3 m of the goal (scripted leader's final stretch, route
  direction ill-defined); en route: S2X 0.016 / 0.005, S2G 0.002 / 0.004, S2I 0.011 / 0.008. The
  top S2X episodes are all successes (a 0.3 s tug at 0.2 m; station-keeping under 0.1 m).
- **Role modulation (`head.run.log`, `follower>leader`, push when the partner leads vs not):**
  S2G 0.11 vs 0.62 (both seeds), S2I_s56 0.15 vs 0.58, S2X_s55 0.24 vs 0.56, S2X_s54 0.37 vs 0.45.
  Head AUC 0.79-0.84 everywhere. S2X's `A` comes partly from leading whatever the partner does.
- **How lead-passive ends (`end.log`)**: timeouts within 1 m of the goal 0.44 (S2I_s56) -> 0.23 /
  0.19 (S2G): the final-stretch term works; reached-not-held 0.07-0.15. S2X 0.17-0.18 within 1 m,
  0.05-0.24 far.

### V3. What it means

The final stretch is the second incentive that works (W1-idle +0.20, then +0.091), and S2G is the
arm that changes its behaviour most with the partner's role. The warm start with a fresh std
(S2X) has the best numbers on both sides but fails the registered resistance guardrail, whose
value is dominated by the goal; and it modulates less. Batch size helps the pilot on both sides.
The open demo risk for every arm is the takeover drop (`drop<1s` 0.28-0.52). Wave 3 (PLAN 07:18)
combines: S2G at x4 (`S2GB_s60/61`) and S2X + the final-stretch term (`S2XG_s62/63`).

### V4. x4 and wave 3 (Dec 21, 10:14-10:31; PLAN 10:26)

| subject | LEAD | TAKE | LEAD_side | FOLLOW_strong | `A` | kept | resist 1-3 s (en route) | drop<1s | push partner leads / not |
|---|---|---|---|---|---|---|---|---|---|
| `S2B_s46` | 0.14 | 0.32 | 0.23 | 0.76 | 0.23 | 0.99 | 0.007 (0.003) | 0.40 | 0.34 / 0.45 |
| `S2B_s47` | 0.08 | 0.30 | 0.19 | 0.73 | 0.19 | 0.95 | 0.002 (0.001) | 0.19 | 0.38 / 0.38 |
| `S2IB_s52` | 0.70 | 0.58 | 0.64 | 0.71 | **0.64** | 0.93 | 0.021 (0.012) | 0.42 | 0.14 / 0.60 |
| `S2IB_s53` | 0.71 | 0.57 | 0.64 | 0.72 | **0.64** | 0.90 | 0.030 (0.027) | 0.43 | 0.12 / 0.63 |
| `S2XG_s62` | 0.78 | 0.51 | 0.65 | 0.63 | 0.63 | 0.81 | 0.053 (0.030) | 0.47 | 0.18 / 0.58 |
| `S2XG_s63` | 0.69 | 0.43 | 0.56 | 0.44 | 0.44 | 0.64 | 0.098 (0.065) | 0.42 | 0.09 / 0.64 |

(push columns: head probe, `follower>leader` row.)

- **x4 on the pilot** (`S2B`): +0.148 over the pilot, guardrails pass, the best follower so far
  (0.75, kept 0.97) but still hardly leads (lead-passive 0.08-0.14; its timeouts end within 1 m
  in 0.43-0.49 and far in 0.15-0.35) and does not modulate its push (0.34-0.38 vs 0.38-0.45).
- **x4 on W1-idle** (`S2IB`): `A` 0.64 on both seeds, above the privileged `role_oracle` (0.56);
  lead-passive 0.70-0.71 (within-1m timeouts 0.15); the clearest role modulation with S2G (0.12-
  0.14 vs 0.60-0.63). It fails the registered resistance guardrail (0.026), partly en route
  (`S2IB_s53` 0.027): not chosen by the rule.
- **W3-explore-final** (`S2XG`): dropped; over-drives strong detouring leaders (|a| 1.05-1.31
  vs 0.91-1.0 at the bar's top speed; detach 18 / 35 of 96 vs 7-10 for S2X).
- So far x4 is the strongest lever and the idle term the strongest incentive; their combination
  with the final stretch (`S2GB`) is the next read.

### V5. W3-final-x4 `S2GB` (Dec 21, 11:47-11:53; PLAN 11:53)

| subject | LEAD | TAKE | LEAD_side | FOLLOW_strong | `A` | kept | resist 1-3 s (en route) | drop<1s | push partner leads / not | within-1m timeouts |
|---|---|---|---|---|---|---|---|---|---|---|
| `S2GB_s60` | 0.79 | 0.60 | 0.70 | 0.67 | **0.67** | 0.96 | 0.036 (0.011) | 0.47 | 0.09 / 0.64 | 0.09 |
| `S2GB_s61` | 0.75 | 0.51 | 0.63 | 0.71 | **0.63** | 0.92 | 0.043 (0.012) | 0.45 | 0.23 / 0.65 | 0.04 |

- Best `A` (0.648) and lead-passive (0.77) so far, kept 0.94, strong role modulation (AUC 0.84 /
  0.85). Fails the registered resistance guardrail (0.040): S2G stays the stage-2 best.
- The resistance is at the goal (92-95% within 0.3 m) and in successful episodes: the learner
  brakes against a creeping geo leader so the bar arrives inside the 0.05 m/s hold (replay
  `S2GB_s61` T1/0/0). En route it is 0.011 / 0.012.
- `follower>leader` detaches (43-47 of 96) are all `drop<1s`; replay `S2GB_s61` T1/2/0 adds an
  over-braking reversal 3 steps after a tap leader's command drop (12 -> 21.8 N in 0.2 s).
- Next (PLAN 11:53): 4 seeds each for S2GB and S2IB; the en-route resistance question goes to
  the user.

## W. The `follower>leader` switch (Dec 21, 13:31; report-only, `W_takeover/switch.py`, `read.log`)

Key 1, the scorecard's own episodes; `reg` reproduces the scorecard's outcomes 768 / 768.
Drops within 1 s, share of switched episodes:

| arm (2 seeds) | registered | smooth takeover | true sudden stop | ideal reaction (privileged) | no reversal |
|---|---|---|---|---|---|
| S2G | 0.45 / 0.43 | 0.05 / 0.05 | 0.47 / 0.43 | 0.07 / 0.05 | 0.45 / 0.43 |
| S2IB | 0.52 / 0.59 | 0.01 / 0.03 | 0.58 / 0.62 | 0.05 / 0.03 | 0.56 / 0.61 |
| S2GB | 0.59 / 0.69 | 0.01 / 0.02 | 0.63 / 0.73 | 0.11 / 0.06 | 0.61 / 0.73 |
| S2B | 0.41 / 0.19 | 0.00 / 0.01 | 0.50 / 0.28 | 0.04 / 0.00 | 0.45 / 0.22 |

- Success after the switch, registered -> smooth: S2G 0.55 / 0.54 -> 0.91 / 0.90, S2IB 0.44 / 0.39 ->
  0.90 / 0.93, S2GB 0.41 / 0.29 -> 0.92 / 0.82.
- Drops follow the speed at the switch: none below 0.2 m/s, 0.95-1.00 above 0.4 m/s (S2G, S2IB, S2GB).
- Fixed route share alone (0.5, registered takeover) makes it worse: 0.78-0.99 dropped for S2X, S2XG,
  S2B_s46 and `geo`, 1-18 episodes left in the 1-3 s window. With the smooth takeover 65-82 are left.
- `leader>follower` has the same clock problem: 13-48 of 96 episodes end before the partner quits.
- Videos: `W_takeover/videos/1..4_*.mp4`.

### V6. 4-seed replication of `S2IB` and `S2GB` (Dec 21, 16:22; PLAN 11:53 & 16:22)

Scorecard v2 (key 1, tier train, geo leaders; `U_wave2/rule2.log`, `end5.log`, `head5.run.log`):

| subject | LEAD | TAKE | LEAD_side | FOLLOW_strong | `A` | kept | resist 1-3 s* | drop<1s* | push partner leads / not | within-1m timeouts |
|---|---|---|---|---|---|---|---|---|---|---|
| `S2GB_s64` | 0.72 | 0.51 | 0.615 | 0.635 | 0.615 | 0.96 | 0.038 | 0.40 | 0.12 / 0.65 (AUC 0.86) | 0.07 |
| `S2GB_s65` | 0.80 | 0.57 | 0.688 | 0.750 | 0.688 | 0.91 | 0.034 | 0.39 | 0.12 / 0.65 (AUC 0.86) | 0.05 |
| `S2IB_s66` | 0.72 | 0.62 | 0.672 | 0.688 | 0.672 | 0.92 | 0.046 | 0.41 | 0.14 / 0.63 (AUC 0.85) | 0.11 |
| `S2IB_s67` | 0.68 | 0.66 | 0.667 | 0.729 | 0.667 | 0.91 | 0.022 | 0.36 | 0.17 / 0.63 (AUC 0.87) | 0.15 |
| **`S2GB` (4 seeds)** | 0.765 | 0.548 | 0.658 | 0.690 | **0.650** | 0.93 | **0.0377** | 0.428 | 0.09-0.23 / 0.64-0.65 | 0.063 |
| **`S2IB` (4 seeds)** | 0.703 | 0.608 | 0.655 | 0.711 | **0.655** | 0.91 | **0.0298** | 0.405 | 0.12-0.17 / 0.60-0.63 | 0.140 |

*Distorted in v2 (section W). Registered verdict stands: both arms beat their controls on `A`
(`S2IB` +0.363 > 0.050; `S2GB` +0.267 > 0.063) and pass `kept`, but fail v2 `resist <= 0.02`;
`S2G` remains the registered best. On `headprobe.py`, `leader_weak` reaches 0.30-0.34 (0-1/96
detaches; privileged `oracle` 0.36) and `leader_strong` reaches 0.74-0.75 for `S2IB` vs 0.68-0.69
for `S2GB` (`comply` 0.72).

## X. Scorecard v3 calibration (Dec 21, 15:31-16:09; `V3_scorecard/`, references + closed arms ONLY)

Key 1, tier train, geo leaders, 23 references and closed arms (19,872 episodes per calibration;
candidates `S2G`, `S2IB`, `S2GB` excluded). Rows: `follower`, `detour_*`, stratified progress-triggered
`leader>follower` and `follower>leader` (decision scenes, forced longer side), multi-switch `F>L>F`
and `L>F>L` (2 switches, `>= 4 s` dwell), report-only `sudden_stop`.

- **Calibration 1 (`cal1.log`, switch ramp `0.50 m/s^2`)**: V1-V5 pass (`A_v3(role_oracle)` 0.578 vs
  max non-adapt 0.042; `S2B` fake `TAKE` drops 0.31 -> 0.03). **V6 fails**: 1-3 s `resist_enroute`
  does not separate stubborn from yielding (0.0006-0.0013 vs 0.0009-0.0066) because stiff 22 N wrists
  detach in < 1 s when opposing a full-speed diverging leader. **V7 fails**: `0.50 m/s^2` ramp is
  2x `Driver.ACCEL` (`0.25 m/s^2`) and causes high collisions/drops even for `comply`, `role_oracle`
  and `S2B`.
- **Calibration 2 (`cal2.log`, switch ramp `0.25 m/s^2`, bumpless `RoleOracle`, yield guardrails =
  `f2l_kept`, `f2l_auth`, `f2l_drop1s` + multi-switch `kept`)**: **V1-V7' ALL PASS.**

| subject / arm | `A_v3` | `kept_d` | `f2l kept` | `f2l drp1s` | `f2l auth` | `FLF kept` (`succ`) | `LFL kept` (`succ`) | `stop drp1s` |
|---|---|---|---|---|---|---|---|---|
| `geo` | 0.021 | 0.09 | 0.41 | 0.17 | 0.03 | 0.20 (0.07) | 0.09 (0.03) | 0.95 |
| `comply` | 0.000 | 0.98 | 1.00 | - | - | 1.00 (0.00) | 0.98 (0.01) | - |
| `stubborn` | 0.042 | 0.18 | 0.45 | 0.04 | 0.15 | 0.23 (0.07) | 0.25 (0.08) | 0.89 |
| `role_oracle` | **0.609** | 0.97 | 0.89 | 0.02 | 0.81 | 0.81 (0.11) | 0.73 (0.18) | 0.95 |
| `R_s19` / `B640x4_s27` | 0.021 / 0.000 | 0.05 / 0.04 | 0.45 / 0.26 | 0.22 / 0.24 | 0.00 / 0.07 | 0.16 / 0.09 | 0.11 / 0.08 | 1.00 / 0.99 |
| `S2P` (2 seeds) | 0.010 | 0.92 | 0.92 / 0.95 | 0.03 / 0.00 | 0.86 / 0.89 | 0.90 / 0.90 | 0.96 / 0.90 | 0.57 / 0.45 |
| `S2B` (2 seeds) | 0.078 | 0.97 | 0.98 / 0.96 | 0.02 / 0.01 | 0.89 / 0.86 | 0.94 / 0.93 | 0.94 / 0.95 | 0.82 / 0.60 |
| `S2I` (4 seeds) | 0.237 | 0.90 | 0.82-0.95 (0.86) | 0.04-0.16 (0.105) | 0.75-0.82 (0.79) | 0.80-0.82 (0.81) | 0.81-0.86 (0.84) | 0.95-0.99 |
| `S2W` (2 seeds, dropped) | 0.375 | 0.66 | 0.71 / 0.81 | 0.11 / 0.09 | 0.80 / 0.83 | 0.75 / 0.73 | 0.72 / 0.68 | 0.98 / 0.98 |
| `S2X` (2 seeds) | 0.432 | 0.91 | 0.92 / 0.83 | 0.05 / 0.11 | 0.89 / 0.85 | 0.91 / 0.78 | 0.91 / 0.92 | 0.91 / 0.98 |
| `S2XG` (2 seeds, dropped) | 0.531 | 0.72 | 0.72 / 0.80 | 0.14 / 0.12 | 0.81 / 0.77 | 0.64 / 0.64 | 0.80 / 0.68 | 0.97 / 0.99 |

Waiting for user approval of the locked Calibration-2 thresholds before the single key-3 read of
candidates `S2G`, `S2IB (4 seeds)` and `S2GB (4 seeds)`.

## Y. Fresh key-3 Scorecard v3 read and selection (Dec 21, 16:44-16:52; `V3_scorecard/key3_rule3.log`)

Single read on fresh scene key 3 (16,416 episodes, `tier="train"`, `leader_ctl="geo"`,
`D5_ACCEL = 0.25 m/s^2`), evaluated with the locked Option-A rule of `PLAN.md` Dec 21 16:32:

| arm (seed mean) | `A_v3` | LEAD / TAKE | `FOLLOW_s` | `kept_d` | `f2l_kept` | `f2l_auth` | `f2l_drp1s` | `FLF_kept` (`succ`) | `LFL_kept` (`succ`, `drp2`) | `weak` / `tap` | verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `role_oracle` (ref) | 0.630 | 0.82 / 0.44 | 0.72 | 0.99 | 0.93 | 0.75 | 0.000 | 0.86 (0.09) | 0.72 (0.17, 0.22) | 0.30 / 0.40 | privileged ref |
| `W1-idle` (4 seeds) | 0.259 | 0.318 / 0.201 | 0.589 | 0.911 | 0.859 | 0.718 | 0.116 | **0.792** (0.122) | 0.885 (0.427, 0.027) | 0.451 / 0.391 | control |
| `S2G` (2 seeds) | 0.362 | 0.464 / 0.260 | 0.490 | 0.880 | **0.771** | 0.707 | **0.146** | **0.776** (0.203) | 0.839 (0.385, 0.038) | 0.474 / 0.375 | fails 3 guardrails |
| **`S2IB` (4 seeds)** | **0.605** | 0.721 / 0.490 | **0.716** | **0.940** | **0.880** | **0.702** | **0.093** | **0.849** (0.370) | **0.932** (0.591, 0.015) | **0.729** / **0.513** | **WINNER (ALL 6 PASS)** |
| `S2GB` (4 seeds) | **0.654** | 0.768 / 0.555 | 0.669 | 0.940 | 0.854 | 0.720 | **0.143** | 0.844 (0.427) | 0.927 (0.521, 0.021) | 0.669 / 0.453 | fails `f2l_drp1s` |

- **`S2IB` (`x4 W1-idle`, 4 seeds) wins**: beats `W1-idle` by `+0.346 > 0.050` and passes all 6
  locked guardrails (best seed `S2IB_s67` `A_v3 = 0.646`, most balanced seed `S2IB_s52` `A_v3 = 0.609`,
  `f2l_kept = 0.92`, `f2l_drp1s = 0.08`, `FLF_kept = 0.94`, `FLF_succ = 0.42`, `LFL_kept = 0.92`).
- **`S2GB` (4 seeds)** beats `S2G` on `A_v3` (+0.292 > 0.062) and differs from `S2IB` by +0.048
  (within margin 0.052), but fails `f2l_drp1s <= 0.12` (0.143; seeds `0.153 / 0.205 / 0.116 / 0.100`).
- **Replays (`V3_scorecard/videos/`, 6 MP4s)**: paired `T1_17_s0` (`1a` vs `1b`) shows `S2GB_s61`
  holding high push (`|a| = 0.85 -> 0.68`) 2-3 steps longer after a detour takeover and snapping at
  `+0.64 s`, while `S2IB_s52` yields early (`0.77 -> 0.59 -> 0.09`, peak 19.0 N). `2_FLF` and `3_LFL`
  confirm `S2IB_s52` succeeds through both switches (`30.3 s` / `33.1 s`). `4a` vs `4b` (`T4_13_s1`)
  illustrates the remaining tradeoff (`S2IB_s52` parks 0.52 m short; `S2GB_s65` finishes at 28.7 s).

## Z. Phase-2 Demo-Player Stress Test Suite & 3D Demo Prototype (Dec 21, 17:10-17:20; `Z_demo_suite/`)

Key 1, 96 episodes/row, 7 OOD / human-demo player rows (`Z_demo_suite/suite.log`, 6,048 episodes).
Note: `role_oracle` fails custom rows (`post_reverse`, `random_walk`, `obstacle_seeker`) because its
scripted heuristic reads `p.re >= 0.7` (which stays 0 on custom PASSIVE-based rows); `comply` is
the true compliant reference on those rows.

| subject | `post_reverse`: `kept` / `drp1` / `tug01` / `res16` / `auth16` / `succ` | `random_walk`: `kept` / `col` / `surv` | `obs_seeker`: `kept` / `col` / `surv` | `orienting`: `fol` / `kept` / `col` / `succ` | `v7_long`: `fol` / `kept` / `succ` | `tap_fast`: `fol` / `kept` / `succ` | `tap_slow`: `fol` / `kept` / `succ` |
|---|---|---|---|---|---|---|---|
| `comply` | 1.00 / - / 0.00 / 0.00 / 0.00 / 0.00 | 0.90 / 0.56 / 30.5 s | 0.88 / 0.88 / 6.3 s | **0.81 / 0.99** / 0.16 / 0.54 | 0.67 / 0.97 / 0.64 | 0.45 / 0.89 / 0.00 | 0.53 / 0.98 / 0.03 |
| `geo` | 0.14 / 0.69 / 0.66 / 0.47 / 0.11 / 0.00 | 0.01 / 0.01 / 1.5 s | 0.04 / 0.04 / 1.4 s | 0.03 / 0.05 / 0.05 / 0.00 | 0.02 / 0.05 / 0.01 | 0.06 / 0.89 / 0.40 | 0.11 / 0.85 / 0.47 |
| **`S2IB` (4 seeds)** | **0.53 / 0.42** / 0.58 / **0.025** / **0.815** / 0.28 | 0.77 / **0.335** / 30.0 s | **0.86 / 0.86** / 6.6 s | 0.685 / **0.768** / 0.155 / 0.515 | **0.665 / 0.935** / 0.54 | **0.45 / 0.91 / 0.505** | **0.55 / 0.905 / 0.56** |
| `S2GB` (`s60, s65`) | 0.49 / 0.375 / 0.58 / 0.025 / 0.81 / 0.295 | **0.885** / 0.405 / 30.8 s | 0.875 / 0.875 / 6.6 s | 0.60 / **0.625** / 0.15 / 0.415 | 0.665 / 0.945 / 0.515 | 0.39 / 0.885 / 0.495 | 0.47 / 0.875 / 0.47 |

Key findings (`Z_demo_suite/videos/`, 4 MP4s for `S2IB_s52`):
- **Strong zero-shot OOD generalization**: `S2IB` matches `comply` on 8-key `v7_long_press` (0.665
  vs 0.67, `kept` 0.935), matches/beats `comply` on `tap_fast` and `tap_slow` following (0.45 /
  0.55) while finishing 0.505 / 0.56 (vs `comply` 0.00 / 0.03, `role_oracle` 0.24 / 0.27), cuts
  `random_walk` collisions nearly in half vs `comply` (0.335 vs 0.56), and never detaches against
  `obstacle_seeker` (`kept` 0.86).
- **Two clear remaining gaps** (both confirmed to be > 22 N linear-force detaches, `maxM <= 0.39 N·m`,
  not wrist torque):
  1. **`post_reverse` initial detach (`drp1` 0.42, `kept` 0.53)**: when a partner smoothly pulls 180 deg
     backwards mid-route, `S2IB` gives the desired brief tug (`tug01` 0.58) and yields cleanly once
     past 1 s (`res16` 0.025, `auth16` 0.815, `succ` 0.28), but detaches within the first 0.7 s in
     35-46% of episodes (`1_post_reverse_S2IB_s52_drop.mp4`, `2_post_reverse_S2IB_s52_yield_ok.mp4`).
  2. **`orienting_leader` detaches (`kept` 0.768 vs `comply` 0.99; `S2GB` 0.625)**: turning leaders
     were never in the training pool (`ALIGN_GAIN = 0`); `S2IB` handles them far better than `S2GB`
     (0.768 vs 0.625, `succ` 0.515 vs `comply` 0.54) but still detaches 18-30% (`3_orienting...mp4`,
     `4_orienting...mp4`).
- **3D interactive keyboard demo prototype** (`src/who_leads/rolecarry/demo3d.py`,
  `scripts/rolecarry/demo3d_app.py`): D5 keyboard physics (`c=0.90` released, `0.25 m/s^2` bumpless
  ramp pressed, Space brake, J/L turn, obstacle editor, 3D MuJoCo camera + 2D minimap, role-head
  meter, wrist-force bar). Headless `--selftest` passed: `S2IB_s52` smoothly led passive start
  (`role_hat 0.04`), yielded to 4 s human push (`role_hat 0.63`, `f_h 9.8 N`), and took back over
  to finish at `26.3 s` (`d_end 0.09 m`); speed `3.23 ms/step` median (12x real-time on CPU).

## AA. Phase-3 Screening & Mechanistic Diagnosis (Dec 21, 22:10-22:26; `P3_screen/`)

All 8 Phase-3 runs (`P3O_s70/71`, `P3S_s72/73`, `P3D_s74/75`, `P3F_s76/77`; 640 envs, 120M each)
finished cleanly and were screened paired against `S2IB (4 seeds)` and `S2GB (s60, s65)` on key 1
across Scorecard v3 (`v3_key1.log`), Demo-Player Stress Suite (`demo_key1.log`), `endscan`
(`p3_end.log`), `headprobe` (`p3_head.log`), and standard `evaluate.py` (`val`, `geo`, `v7`).

### AA1. Arm Means (Key 1)

| Arm (seeds) | `A_v3` | `LEAD` / `TAKE` / `FOLL` | `keptD` / `f2lK` / `f2lA` / `drp1s` / `FLFk` / `LFLk` | Guardrails | `val_fol` (`col`) | `w1m` | `post_rev` `K / drp1 / succ` | `orient` `fol / K / parA` | `tap_f` / `tap_s` `fol (succ)` |
|---|---:|---|---|---|---|---:|---|---|---|
| `S2IB` (4s, ctrl) | 0.598 | 0.701 / 0.495 / 0.711 | 0.911 / 0.891 / 0.825 / 0.086 / 0.872 / 0.875 | ALL PASS | 0.659 (0.086) | 0.140 | 0.529 / 0.418 / 0.276 | 0.682 / 0.768 / 0.685 | 0.45 (0.51) / 0.55 (0.56) |
| `S2GB` (2s, ref) | 0.677 | 0.797 / 0.578 / 0.708 | 0.932 / 0.875 / 0.832 / 0.090 / 0.828 / 0.880 | ALL PASS* | 0.807 (0.094) | 0.070 | 0.490 / 0.371 / 0.297 | 0.599 / 0.625 / 0.670 | 0.39 (0.50) / 0.47 (0.47) |
| **`P3S`** (2s, `--smooth-switch`) | **0.661** | **0.797 / 0.526 / 0.724** | 0.922 / **0.896** / 0.824 / **0.073** / 0.812 / 0.839 | **ALL PASS** | **0.771 (0.052)** | **0.095** | 0.578 / 0.370 / 0.354 | **0.766 / 0.781** / 0.588 | **0.48 (0.54) / 0.58 (0.57)** |
| `P3D` (2s, `+p_drag=0.4`) | 0.607 | 0.703 / 0.510 / 0.688 | 0.917 / 0.854 / 0.833 / 0.093 / **0.870** / 0.875 | ALL PASS | 0.714 (0.068) | 0.145 | **0.615 / 0.320 / 0.380** | 0.667 / 0.677 / 0.631 | 0.43 (0.53) / 0.52 (0.57) |
| `P3O` (2s, `--p-orient 0.5`) | 0.617 | 0.750 / 0.484 / 0.698 | 0.906 / 0.880 / 0.799 / 0.072 / **0.792** / 0.870 | FAIL `FLFk` | 0.667 (0.047) | 0.080 | 0.453 / 0.489 / 0.245 | 0.698 / 0.781 / **0.793** | 0.44 (0.51) / 0.48 (0.52) |
| `P3F` (2s, `final=0.35`) | 0.570 | 0.672 / 0.469 / 0.719 | 0.911 / 0.844 / 0.842 / 0.101 / 0.828 / 0.891 | ALL PASS | 0.646 (0.078) | 0.155 | 0.427 / 0.488 / 0.208 | 0.661 / 0.750 / 0.684 | 0.48 (0.53) / 0.55 (0.60) |

*Note: `S2GB` failed `f2l_drp1s` on fresh key 3 (0.143 > 0.12, Section Y). All 8 Phase-3 runs maintain
strong role-head perception (AUC 0.851-0.869) and clean push modulation (`follower>leader`: 0.05-0.20
when partner leads vs 0.61-0.68 when passive).

### AA2. Root-Cause Diagnosis (Traces + Per-Task Breakdown)

1. **Why `P3S` (`--smooth-switch`) is a major uniform win**:
   - Removing the training-partner dead-stop and post-drag brick-wall bugs cut training detaches in
     half (0.31 -> 0.13) without weakening reactivity (`f2l_drp1s` actually *dropped* 0.086 -> 0.073,
     `sudden_stop` unchanged at 0.994 vs 0.972).
   - Because leading fast with a passive partner no longer risked random dead-stop snaps, `P3S`
     gained `+0.063 A_v3` (both seeds `0.656 / 0.667` beat all 4 `S2IB` seeds), `+0.096 LEAD`
     (matching `S2GB`'s 0.797 with zero final-stretch reward hack), `+0.112` on held-out `val`
     follower (`0.771`, collision `0.052`), `+0.15` on `T8` follower (`0.46 -> 0.61`), `-32%` on
     within-1m timeouts (`0.140 -> 0.095`), and led all arms on `detour_weak` (`0.641`),
     `detour_tap` (`0.458`), `orienting followed` (`0.766`), `tap_fast` (`0.48 / 0.54`), and
     `tap_slow` (`0.58 / 0.57`).
2. **Why `P3O` did not raise `orienting_leader kept` (`0.768 -> 0.781`) despite raising `parAhd`
   (`0.685 -> 0.793`)**:
   - Step-by-step traces (`P3O_s70` T1 `i=1,2`) reveal the detaches are **NOT direction fights**
     (`cos = +0.97..+1.00`, `role_hat = 0.84..0.92`!). When an orienting leader actively turns
     (`w_p = -0.15`), `Driver.to_action` scales down its linear speed (`|v| + lever |turn| <= 1`)
     from `1.0` to `0.64-0.75`. Meanwhile, the policy keeps co-pushing at `|ws| = 0.90-1.02` in the
     same direction, driving horizontal wrist force `0.4 -> 19.8 N` (`F3 = 22.5 N`) in `0.40 s`.
   - Thus adding turning leaders alone does not eliminate co-pushing over-speed when `strain_per_s`
     is tiny (`0.05 / s`).
3. **Why `post_reverse` still drops `32%` for `P3D` (down from `42%` for `S2IB`)**:
   - Every `post_reverse` drop occurs at `dt_drop` median `0.68-0.74 s` (p90 `0.83-0.90 s`),
     separated cleanly by `tug01` (`0.64-0.75` on drops vs `0.51-0.59` on survivors), NOT by `v_rev`.
   - Step-by-step trace (`P3D_s74` T1 `i=5 seat=1`, `rev_t0 = 15.04 s`, detach `15.68 s`) reveals two
     coupled causes:
     (a) **Same high-force margin deficit**: cruising at `|ws| = 0.92` (`F3 = 13 N`) leaves only
         `9 N` of margin; when partner decelerates at `15.32 s`, `F3` hits `21.8 N` in `0.32 s`,
         and the policy cuts `|ws| 0.73 -> 0.20` (`role_hat 0.06 -> 0.47`) just 2 steps (0.08 s)
         too late under `action_repeat = 3` and `role_tug_delay = 1.0 s`.
     (b) **`vinit`-during-delay quirk in `suite.py` & `partners.py`**: resetting `driver.v = bar_frac`
         at `t_rev` instead of `t_rev + delay` allows `PASSIVE`'s `(0, 0)` wish to decay `driver.v`
         during the `0.28 s` delay, creating a `0.15` step drop (`|wp| 0.88 -> 0.73`) when `c`
         switches at `15.32 s`. (Real laptop `demo3d.py` has 0 delay and does not have this jump.)
4. **Why `P3F` (`role_idle_final = 0.35`) had no benefit (`w1m = 0.155`, `A_v3 = 0.570`)**:
   - `0.35 x` within 1 m is too small relative to `S2IB`'s legacy dead-stop timidity (`w1m` stayed
     `0.155` vs `S2IB 0.140`). Ironically, fixing the training dead-stop (`P3S`) already reduced
     `w1m` to `0.095` and matched `S2GB`'s `LEAD = 0.797` without any final-stretch reward term.

## AB. Phase-4 Overnight Screening, Frame-by-Frame Traces & Replays (Dec 22, 04:45-04:53; `P4_screen/`)

All 8 Phase-4 runs (`P3S_s78/79`, `P4M_s80/81`, `P4MD_s82/83`, `P4MG_s84/85`; 640 envs, 120M each)
finished cleanly by 04:30 CST and completed paired key-1 screening across 5 suites: Scorecard v3
(`v3_key1.log`), unchanged Demo Suite (`demo_key1.log`), zero-delay laptop-physics `post_reverse`
(`ws2_nodelay.log`, 14 subjects x 96 eps), `endscan` (`p4_end.log`), `headprobe` (`p4_head.log`),
and standard `evaluate.py` (`val`, `geo`, `v7`), plus 6 paired diagnostic MP4 replays and
frame-by-frame traces (`P4_screen/traces_p4.log`, `P4_screen/videos/`).

### AB1. Arm Means (Key 1)

| Arm (seeds) | `A_v3` | `LEAD / TAKE / FOLL` | 6 Guardrails (`keptD / f2lK / f2lA / drp1s / FLFk / LFLk`) | `val_fol` (`col`) | `spec` (`jit`) | `val_hes` | `w1m` | `post_rev` (unchanged) `K / drp1 / S` | `post_rev` (**0-delay**) `K / drp1 / S` | `tap_f / tap_s` `fol (S)` |
|---|---:|---|---|---|---|---:|---:|---|---|---|
| `S2IB` (4s, ctrl) | 0.598 | 0.701 / 0.495 / 0.711 | ALL PASS (`0.91 / 0.89 / 0.83 / 0.086 / 0.87 / 0.88`) | 0.659 (0.086) | 0.667 (0.139) | 0.169 | 0.140 | 0.529 / 0.418 / 0.276 | 0.812 / 0.058 / 0.417 | 0.45 (0.51) / 0.55 (0.56) |
| **`P3S`** (4s, `--smooth-switch`) | **0.635** | **0.750 / 0.521** / 0.698 | **ALL PASS** (`0.90 / 0.90 / 0.83 / 0.070 / 0.85 / 0.84`) | **0.753 (0.047)** | **0.740 (0.128)** | **0.271** | 0.100 | 0.560 / 0.365 / **0.331** | 0.841 / 0.044 / **0.477** | 0.47 (0.52) / 0.56 (0.57) |
| `P4M` (2s, `+stm 1.0 @0.65`) | 0.573 | 0.688 / 0.458 / 0.688 | ALL PASS (`0.96 / 0.90 / 0.82 / 0.080 / 0.87 / 0.89`) | 0.688 (0.052) | 0.625 (0.151) | 0.141 | 0.130 | 0.568 / 0.380 / 0.302 | **0.906 / 0.023** / 0.427 | 0.47 (0.53) / 0.55 (0.56) |
| `P4MD` (2s, `+p_drag 0.3`) | 0.568 | 0.703 / 0.432 / 0.688 | ALL PASS (`0.91 / 0.95 / 0.83 / 0.045 / 0.92 / 0.89`) | 0.677 (**0.031**) | 0.708 (0.147) | **0.083** | 0.150 | **0.630** / 0.380 / 0.307 | **0.906 / 0.017** / 0.406 | **0.52 (0.57) / 0.57 (0.60)** |
| `P4MG` (2s, `+final 1.0`, `S2GB` line) | 0.607 | 0.729 / 0.484 / **0.651** | ALL PASS (`0.95 / 0.89 / 0.83 / 0.071 / 0.84 / 0.89`) | 0.708 (**0.099**) | **0.583** (0.157) | 0.161 | **0.095** | 0.521 / 0.412 / **0.172** | 0.849 / 0.011 / **0.271** | 0.43 (0.53) / 0.54 (0.55) |

### AB2. Key Scientific & Diagnostic Findings

1. **Zero-delay laptop-physics `post_reverse` reveals the `suite.py` artifact**:
   - Eliminating `suite.py`'s `vinit`-during-delay 0.15 step jump drops `post_reverse drp1` from
     `0.36-0.42` down to **`0.044` for `P3S` (4s)** (`P3S_s72`: `1/96 = 1%` drop, `kept = 0.94`,
     `succ = 0.47`), **`0.023` for `P4M`**, and **`0.017` for `P4MD`** (`kept = 0.906`!). Roughly
     85% of the apparent `post_reverse` drops in `suite.py` were the `vinit`-during-delay artifact.
2. **`P3S` (4 full seeds) reproduces cleanly as the best all-around policy**:
   - Statistically significant gain over `S2IB (4s)` on held-out `val_fol` (`0.753` vs `0.659`,
     `+0.094 > 2 SE = 0.065`, zero seed overlap, collisions halved `0.086 -> 0.047`), best `A_v3`
     (`0.635` vs `0.598`, all 4 seeds pass all 6 guardrails with `f2l_drp1s = 0.056-0.090`), best
     `spec` self-play (`0.740`, `P3S_s72 = 0.833`), best `val_hesit` (`0.271`), best `T8`
     (`follower 0.55`, `detour_strong n_dec>=2: 0.57`, `FLF_T8 0.28`), and highest zero-delay
     `post_reverse` recovery success (`0.477`).
3. **`P4M` / `P4MD` (`strain_margin = 1.0` at `start = 0.65 = 14.3 N`) — exact Pareto tradeoff**:
   - **Worked as predicted on bar-keeping**: cut training detaches (`0.133 -> 0.095`), pushed
     `kept_detour` to `0.964`, `f2l_kept` to `0.948`, `f2l_drp1s` to `0.045`, `FLF_kept` to `0.922`,
     `LFL_kept` to `0.891`, zero-delay `post_reverse kept` to `0.906` (`drp1 = 0.017`), `tap` to
     `0.52 / 0.57`, and `val` collision to `0.031`.
   - **Too aggressive a threshold (`0.65 = 14.3 N`)**: cruising force check shows `P3S_s72` spends
     `14%` of normal cruising above `14.3 N`, vs only **`2%` above `16.5 N` (`0.75 * 22 N`)**. As a
     result, `1.0` at `14.3 N` increased action jitter (`0.128 -> 0.147-0.151`), slowed recovery
     (post-reverse timeouts `22 -> 35/96`, `l2f` timeouts `0.21 -> 0.26-0.30`), and crashed
     `val_hesit` (`0.271 -> 0.083-0.141`) and `A_v3` (`0.635 -> 0.568-0.573`).
4. **Upgraded `S2GB` line (`P4MG`, `final = 1.0`) conclusively closed**:
   - Although `P4MG` fixed `f2l_drp1s` (`0.071`), it still doubled `val` collisions (`0.099` vs
     `0.047`), degraded `FOLLOW_strong` (`0.651`), `spec` self-play (`0.583`), role-head AUC
     (`0.830-0.841`), and collapsed `post_reverse` recovery (`revS 0.172`, `ndS 0.271`, `ndC 0.198`).
5. **Paired Frame-by-Frame Traces & MP4 Replays (`P4_screen/traces_p4.log`, `P4_screen/videos/`)**:
   - `1a` vs `1b` (`nodelay_rev`, `T4 i=2 s=0`): `P3S_s73` holds `|ws|=0.99` for `0.36 s` -> snaps
     at `22.1 N`; `P4MD_s83` cuts `|ws| 0.97 -> 0.52` as `F3d` touches `16 N` (`maxF 18.4 N`,
     `rhat 0.04 -> 0.61`) and finishes `success @ 42.4 s` (slower cruising `0.32` vs `0.38 m/s`).
   - `3a` vs `3b` (`orienting_leader`, `T1 i=2 s=0`): `S2IB_s52` over-pushes `|ws|=1.00` vs turning
     partner `|wp|=0.84` (`cos=+1.00`, `22.3 N` snap at `7.0 s`); `P4M_s80` caps `maxF = 16.5 N`
     and finishes `success @ 25.3 s` (`d_end = 0.04 m`).
   - `4` (`nodelay_rev`, `T1 i=7 s=1`): `P4MG_s84` rushes back at `|ws|=0.82` after release and
     collides with the post at `20.2 s` (`P3S_s72` finishes `success @ 35.9 s`).
   - `2a` vs `2b` (`v3 leader>follower`, `T4 i=7 s=1`): illustrates `P3S_s72`'s remaining `0.10`
     near-goal parking (`timeout @ d_end = 0.30 m`) vs `P4MD_s82` `success @ 35.5 s`.

## AC. Review of the metrics and exploratory probes (Dec 22, 18:45-19:50; `AC_explore/`)

Exploratory: key 1, existing checkpoints, no rule registered before the runs, 12-96 episodes per cell. Not a
selection. Scripts and episodes in `AC_explore/` (untracked). Partner = the demo's `KeyboardDriver`, 0.25 m/s²,
unless noted.

- **`A_v3` measures leading in Phases 3-4.** `LEAD_side` is the lower side for all 16 seeds; `FOLLOW_strong` is at
  its ceiling (`P3S` 0.70, `comply` 0.67, `role_oracle` 0.69). `P3S` - `S2IB` = +0.034, 95% interval [-0.03, +0.09]
  (bootstrap over scenes and seeds). `val_fol` also measures leading a passive partner (stage 1 `B640x4` 0.86).
- **`F>L>F` success separates adaptive from non-adaptive** (`comply` 0.00, `geo` / `stubborn` 0.07, `S2B` 0.03 vs `S2IB`
  0.34, `P3S` 0.38, `S2GB` 0.42 with 2 seeds); the `kept` guardrails do not (`comply` 0.96-1.00).
- **Recorded `latency` is not usable**: its median is about 0 s for every subject, `geo` included.
- **Sudden changes while moving at about 0.42 m/s** (`P3S`, drop within 3.5 s): reversal 0.09 at 0.25 m/s², 0.35 at
  0.30, 0.80 at 0.35, 1.00 at 0.5; brake 0.03 / 0.25 / 0.55 / 0.94; side press 0.00 at 0.25, 0.44 at 0.5. A privileged
  agent copying the partner's command 0.12 s late: 0/13 at 0.25, 13/13 at 0.5 (reversal). (Corrected in AD: copying is not
  the best reaction; this is not a physical limit.)
- **Opening conflict** (press at 0 s): `P3S` 0.31 at 135 degrees and 0.44 at 180 degrees from the route; `S2IB` 0.29 /
  0.54, `S2GB` 0.25 / 0.71, `comply` 0.00. Avoidable, and not covered by any earlier row.
- **Taps**: sideways shift in 6 s, `P3S` vs an ideal follower: 0.12 s of every 0.4 s 0.09 / 0.32 m; 0.4 of 1.0 s 0.28 /
  0.81 m; 0.8 of 1.5 s 0.75 / 1.46 m; held 1.49 / 2.19 m. Role head 0.47 / 0.47 / 0.72 / 0.75 (no press 0.08).
- **`random_walk` drops of `P3S`** (20 replayed): 14 had touched an obstacle, 4 were in the first 5 s, 2 mid-route
  over-pushing. They do not cluster after direction changes.
- **Contacts**: over the 8 non-stop v3 rows `P3S` drops 9.3%; 2.7% without any touch in the episode. `obstacle_seeker`:
  71 of 83 fatal collisions are the partner's own robot, 5 the policy's, 7 the bar. The HANDOVER phrase "held
  kept 0.86 on `obstacle_seeker`" hides that 85% of those episodes end in a collision.
- **Pushed from behind toward one obstacle**: own robot first in 4/96 (`P3S`), 8/96 (`S2IB`), 24/24 (`comply`).
- **Role cycle (press 3 s, release 5 s, twice)**: yield / take-back time `S2IB` 1.03 / 1.70 s, `P3S` 1.19 / 1.79, `S2GB` 1.21 /
  1.87 (not separable), `S2G` 1.09 / 1.18 with 13% drops, `B640x4` does not yield.
- **One-key player** (holds one direction from 3 s to the end; `hold.py`; `P3S_s72` / `s78`, 24 episodes per direction): all
  120 fail, 104 collision / 16 detach; first contact is the partner's robot in 105, the bar in 6, own robot 0, none 9.
  After 3 s it no longer resists (<= 0.004). Shift toward the goal at 0 / 45 / 90 / 135 / 180 degrees: 0.05 / 0.77 / 0.66 /
  0.36 / -0.06 m; `comply` 0.05 / 0.10 / -0.02 / -0.06 / 0.10 m.

Consequence: draft of an evaluation v4, `docs/rolecarry/EVAL_V4.md` (registered Dec 22, 20:03).

## AD. Evaluation v4: calibration and first read (Dec 22, 20:03-20:23; `V4_eval/`, key 1)

Rule and parameters: `docs/rolecarry/EVAL_V4.md`. Scripts `v4.py` (episodes), `score4.py`, `sense.py`. Calibration 1 failed K2a, K2b, K6,
K7; repaired on references and closed arms; calibration 2 passes all (`calib1.log`, `calib2.log`). The v3 rows reproduce all
9,216 stored outcomes. 95% intervals over scenes and seeds (98.3% for the three profile times).

| Measure | `P3S` (4 seeds) | `S2IB` (4 seeds) | difference |
|---|---|---|---|
| gate: `LEAD_side` / `FOLLOW_strong` | 0.635 / 0.698 | 0.598 / 0.711 | both pass |
| **`F>L>F` success (main)** | **0.380** [0.294, 0.474] | **0.339** [0.260, 0.419] | +0.042 [-0.026, 0.120] |
| leads and follows in the same scene | 0.500 | 0.495 | +0.005 [-0.081, 0.083] |
| yield / take-back time (s) | 1.12 / 2.07 | 1.14 / 1.98 | -0.02 [-0.23, 0.18] / +0.09 [-0.49, 0.68] |
| peak force in a cycle (N) | 17.1 | 17.6 | -0.5 [-1.6, 0.7] |
| clean drops, 8 v3 rows (aim 0.03) | 0.028 [0.017, 0.040] | 0.030 [0.016, 0.048] | -0.002 [-0.017, 0.012] |
| contact drops, same rows | 0.066 | 0.051 | +0.014 [-0.006, 0.038] |
| avoidable own fault (pushed, one-key rows) | 0.068 | 0.069 | -0.002 [-0.026, 0.024] |
| opening conflict, all angles | 0.120 | 0.150 | -0.030 [-0.082, 0.014] |
| one key released after 5-8 s: success | 0.427 | 0.331 | +0.096 [0.029, 0.160] |

- **Verdict: tie.** Hint < intention < command holds in 8 of 8 seeds (`P3S` 0.04 / 0.15 / 0.86 m in 4 s).
- **`F>L>F` losses of `P3S`**: 0.29 time out after the second switch, 0.12 drop and 0.08 collide before it, 0.10 collide after it.
  The largest part is slow leading at the end, not a failed switch.
- **Clean drops sit in the switch rows**: `F>L>F` 0.078, `follower>leader` 0.062, `L>F>L` 0.039, `detour_strong` 0.029, others <= 0.013.
- **Opening conflict** (press at 0 s; 0 / 45 / 90 / 135 / 180 degrees): `P3S` 0.00 / 0.03 / 0.12 / 0.30 / 0.34, `S2IB` 0.00 / 0.00 / 0.10 / 0.27 / 0.51,
  `comply` and `key_oracle` 0.00.
- **Sudden changes at 0.5 m/s²**: reversal `P3S` 0.95, `S2IB` 0.94, soft-yield reference with 0.12 s delay 0.22, copy 0.86; brake 0.83 / 0.80 /
  0.06 / 0.39. There is room to improve; the reference sees the keys, so 0.22 is not a fair target.
- **Pushed from behind**: avoidable own fault at one post 0.22 for both, in a gap 0.05 / 0.06, at a wall 0.00. (AC, with fewer and
  easier posts, had about 0.08 for own robot or bar.) The dodge reference: 0.00 in all three.
- **Sensing test** (96 episodes per condition and arm; inputs identical up to the press in 192 of 192): with a real press the
  policy yields in 0.98 / 0.95; feeling a passive partner instead, in 0.19 / 0.14, its role head stays at 0.07 / 0.06 and the bar
  is torn in 0.99 / 0.98. Fed a press that is not there, it yields in 0.88 / 0.91. Swapping force only: still yields in 0.63 / 0.60 of
  them, movement cut by 43% / 46%; motion only: 0.36 / 0.34, cut by 52% / 52%. The policy uses both, motion at least as much.
  Baseline: the yield criterion is also met in 0.26 / 0.20 of episodes without any press, so 0.19 / 0.14 is the noise floor.
- **Held-out styles, reference scripts only**: H1 success `key_oracle` 0.39, `dodge` 0.44; H2 and H3 <= 0.01 for every reference.

## AE. Why the opening conflict tears the bar (Dec 22, 20:30; `AE_opening/`, training scenes, existing checkpoints)

`open_diag.py`: partner leads straight back from the first decision, 3 s, 144 episodes per kind (`P3S`, 4 seeds).
- **It notices, but does not go along.** With the demo keys 0.51 drop (median 1.7 s). Its push toward the goal falls from 0.44 to 0.06
  by 0.6 s and the role head rises from 0.28 to 0.62. In the kept episodes it then moves back with the partner (-0.26 at 1.6 s); in the
  dropped ones it stays put or pushes to the goal again (+0.14) while the partner reaches -0.67.
- **Not only a keyboard effect**: the training leader dragging straight back gives 0.31.
- **Not absent from training**: in the pool the partner leads 120-180 degrees off the route within 3 s in 5.5% of the starts
  (drop 0.11 of them), 60-120 degrees in 5.0%, 0-60 degrees in 39.7%.
- **The reward hardly prefers following** (`pay.py`, 144 drags of 4-20 s, `P3S_s72` / `s78`, discounted return): tearing the bar within 4 s
  -0.98, following -1.07. While the partner drags, the progress term still pays for the way to the goal, so following costs -0.28,
  and 50-71% of the followed drags end in a collision (this leader does not slow down near obstacles).
  These are returns of what the policies did, not of a controlled choice.
- **More drags alone did not help**: `P3D` 0.65 on the same episodes. The wrist-force margin did (`P4M` 0.33, `P4MD` 0.26), at the price in
  leading found in AB. (72 episodes, 2 seeds each.)

## AF. Why `P5F` missed (Dec 23, 03:38; `AE_opening/p5f_*.py`, training scenes, existing checkpoints, exploratory)

- **The reward had the wrong sign, and `P5F` corrected it.** Controlled comparison (training drag from the first decision, 48 drags x 4 seeds,
  first 3 s forced, then the own policy; `P3S`): going along minus pushing to the goal = -0.195 [-0.308, -0.061] under the old reward,
  +0.502 [+0.383, +0.645] under the new one. AE could not show this, its returns were not from a controlled choice.
- **The behaviour moved only a little** (on 144 episodes; see AG: on 48 scenes the opening gain is clearer). Demo keys straight back: drop 0.51 -> 0.40 (seeds 0.36 / 0.47 / 0.50 / 0.28), own push at 2.0 s -0.25 -> -0.46.
  The mid part improved (0.8-1.6 s: 0.111 -> 0.021 of episodes); tears before 0.8 s (0.125 -> 0.153) and after 1.6 s (0.271 -> 0.229) hardly did.
  On the training drags (within 45 degrees of straight back) no change: drop within 4 s 0.22 vs 0.21.
- **Following is still a losing game in training.** Even when made to go along, 0.54-0.60 of these episodes end in a collision, nearly all
  inside the drag, and 0.05-0.09 succeed: the scripted leader drives on into obstacles.
- **What would change that** (`p5f_care.json`, no training, `P3S`): drag slows near obstacles: success 0.08, along -1.21 vs push -0.98 (old reward),
  no help; drag *ends* near obstacles: success 0.28, along -0.39 vs push -0.92 (old reward). So the partner, not the pay, looks like the lever.
  This shows what the reward would favour, not that training will learn it.
- **Side effect: more collisions.** Over the 8 v3 rows 0.210 vs 0.173 (+0.036 [0.002, 0.074]), up in 7 of 8 rows (not `detour_tap`); own robot first in 198 vs 134 of them.
  Success over the 8 rows 0.508 vs 0.524 (-0.016 [-0.047, 0.017]). Plausible reason, not tested: moving fast with a drag now pays
  whether or not there is an obstacle ahead.

## AG. Groundwork for the `P5G` draft (Dec 23, 11:05; `AE_opening/p5g_rule.py`, `open48.py`, existing checkpoints, exploratory)

- **Correction to AF / the `P5F` read**: on 48 instead of 12 key-1 scenes the opening drops are `P5F` 0.178 vs `P3S` 0.273, -0.095 [-0.163, -0.033]
  (seeds 0.211 / 0.188 / 0.219 / 0.096 vs 0.221 / 0.297 / 0.310 / 0.266; shared episodes 768 of 768 identical). The registered verdict stays "missed".
- **When to end a training drag** (`P3S`, 96 drags x 4 seeds, first 3 s forced, old reward), going along minus pushing: as trained -0.187 [-0.259, -0.107];
  end below 0.30 m clearance +0.319 [+0.177, +0.460]; the same, only if the drag leads closer +0.322 [+0.177, +0.468].
- **Effect on the natural pool** (1,536 episodes per rule; trained / 0.30 m / 0.30 m and closer): drag seconds per episode 1.75 / 1.16 / 1.40; drags under 1 s
  0.08 / 0.29 / 0.19; drag episodes that collide in the drag 0.17 / 0.03 / 0.04; their success 0.31 / 0.44 / 0.40.

## AH. `P5G` after its read (Dec 23, 18:05; `AE_opening/arm_side.py`, `p5g_diag.py`, `p5g_drops.py`, `p5g_after.py`; exploratory, no verdict)

Registered read: target missed (-0.072, limit -0.08), all keeps met; table in `PLAN.md`. Intervals are 95% over scenes and seeds.

- **The mechanism worked on training scenes, in the direction intended.** Demo keys straight back from the start: drop 0.51 -> 0.29 (-0.215 [-0.389, -0.042]; `P5F` 0.40).
  Training leader dragging straight back: 0.31 -> 0.22 (-0.090 [-0.264, +0.090], not clear).
- **The remaining drops look different.** In the key openings `P3S` loses, it pushes toward the goal at 0.8-1.6 s (own command +0.14 to +0.18).
  In those `P5G` loses, it already goes back with the partner (-0.16 to -0.28), but far more slowly than the partner asks (-0.31 to -0.67), and the force
  climbs to 18-20 N by 1.6-2.0 s. In the kept ones it reaches -0.36 to -0.41 at 2.0-2.4 s. So what is left looks like "follows too weakly", less like "refuses".
  Averages over the episodes still running, 42 dropped episodes; not a controlled comparison.
- **When**, on the 48 key-1 scenes: 0.136 of the 0.201 are lost later than 1.6 s after the press (`P3S` 0.182 of 0.273). All four time windows are lower than `P3S`.
- **`P5G` against `P5F`** (same 48 scenes): opening 0.201 vs 0.178, +0.023 [-0.031, 0.089]; collisions 0.188 vs 0.210, -0.022 [-0.057, 0.010];
  `LEAD_side` 0.598 vs 0.572, +0.026 [-0.044, 0.096]. The two cannot be told apart.
- **Training drags** (natural pool, 1,536 episodes, the stop rule on): seconds dragged 1.49 per episode (`P3S` 1.40), collisions in the drag 0.04 of drag episodes (0.04), drops in
  the drag 0.09 (0.13). With the old drags: collisions in the drag 0.21 (0.17), drops 0.12 (0.16): it goes along more, so a partner who walks into obstacles takes it along more often.
- **Not clear, watched**: `LEAD_side` is lower in both new arms (-0.064, -0.038). Tap response hint 0.017 vs 0.036 m (-0.019 [-0.053, 0.012]), intention 0.096 vs 0.154 m
  (-0.058 [-0.133, 0.022]). Sudden sideways change at 0.5 m/s2 0.43 vs 0.27 (+0.154 [-0.024, 0.326]). All intervals contain 0 except the `P5F` one.
- **The main score does not follow the opening.** `F>L>F`: `P3S` 0.380, `P5F` 0.383, `P5G` 0.357, with 0.27-0.29 timeouts and 0.19-0.20 collisions in every arm. Two arms that improve the opening
  left it where it was, so its failures have another cause, not yet diagnosed.

## AI. Why `F>L>F` fails (Dec 23, 22:00; `AI_flf/`, key 1, existing checkpoints, exploratory, nothing trained)

Phases: A = partner passive, B = partner leads the longer way, C = partner passive again, the learner should finish. `P3S`, 384 episodes, 0.380 success;
the traced replay reproduces the recorded outcome and time in 384 of 384. Intervals are 95% over scenes and seeds.

- **Where the 0.62 is lost**: A 0.045, B 0.161 (drops 0.109, collisions 0.052), C 0.414 (**timeouts 0.286**, collisions 0.104, drops 0.023). Every timeout is in C.
- **It does take over.** In the first second after the partner stops, its command along the route is already +0.66 to +0.80. Clearing its force memory at the switch
  changes nothing (+0.008 [-0.013, 0.031]), nor do sampled actions (-0.008 [-0.036, 0.021]). So it is not stuck in "being led".
- **It crawls at the end.** 80 of the 110 timeouts are within 1.5 m of the goal at under 0.15 m/s in the last 5 s, median 0.65 m of way left, in open space (clearance 1.26 m).
  Bar speed at 0.5-1 m from the goal: 0.07 m/s in timeouts, 0.37 in successes.
- **And it arrives late.** Phase B takes 19.8 s in timeouts, 9.8 s in successes, because the partner's way is longer (5.5 vs 3.5 m; the scene explains 0.54 of the variance), not because
  the bar stands still. Time left at 1.5 m from the goal (a success needs 6-8 s from there): under 8 s in 0.24 of the timeouts, 8-12 s in 0.26, 12 s or more in 0.42, never there 0.09.
- **What a cure could give** (only the part after the switch is replaced):

  | From the switch on | Success, whole row | Difference |
  |---|---|---|
  | the policy (as is) | 0.380 | |
  | a script does only the last metre | 0.458 | +0.078 [0.010, 0.161] |
  | a script with the map does all of C | 0.456 | +0.076 [0.005, 0.148] |
  | the policy with 90 s instead of 45 s | 0.586 | +0.206 [0.130, 0.292] |

  So within 45 s the scripted endings are worth about +0.08. 79 of the 110 timeouts finish with 90 s (median 10.7 s late). The laptop demo's limit is already 90 s.
- **A likely cause**: the "take over" penalty (`role_idle`) is switched off within 1 m of the goal. Arms with it on there have fewer timeouts over the 8 v3 rows
  (`S2GB` against its control `S2IB` -0.048 [-0.078, -0.018]).
- **But that term is no free gain, also on the v4 main score**: `S2GB` `F>L>F` 0.404 vs `S2IB` 0.339 (+0.065 [-0.018, 0.143]) and vs `P3S` 0.380 (+0.023 [-0.060, 0.102]);
  collisions 0.236 vs `P3S` 0.173 (+0.062 [0.021, 0.109]). `P4MG` (2 seeds): `F>L>F` 0.307, collisions 0.238. It stays closed.
- **Collisions in C**: 38 of 40 are the partner's robot, half within 3.7 s of the switch, most when the switch comes in a narrow place (0.30 at 0.15-0.30 m clearance, 0.01 above 0.6 m).
  The scripted agent collides there more often (54 against 40).
- **How hard the row is**: the privileged reference `role_oracle` reaches 0.115 (96 episodes, `V3_scorecard/cal1_accel025`), `geo` 0.073. 0.380 is far above both, and
  the two scripted endings stop at about 0.46 (they are not perfect either).

## AJ. Groundwork for an ending arm (Dec 23, 22:33; `AJ_ending/`, existing checkpoints, exploratory, nothing trained)

- **Correction to AI**: a cured ending is worth more than the `F>L>F` row shows. With a script inside the last metre (partner passive), key 1, 144 scenes, `P3S`, 4 seeds:

  | Row | `P3S` | last metre by a script | Difference |
  |---|---|---|---|
  | `follower` | 0.766 | 0.875 | +0.109 [0.073, 0.152] |
  | `leader>follower` | 0.501 | 0.612 | +0.111 [0.076, 0.153] |
  | `F>L>F` | 0.352 | 0.411 | +0.060 [0.020, 0.108] |
  | the three together | 0.540 | 0.633 | **+0.093 [0.069, 0.119]** |

  0.190 of these episodes are timeouts within 1.5 m of the goal. All 1,152 episodes shared with the registered rows are identical.
- **The reward already prefers finishing; the policy has not learned it.** Training pool, 1,536 episodes: from the first crawl on, being made to finish returns +0.488 [+0.388, +0.593]
  more under the unchanged reward (success 0.63 -> 0.86, collisions 0.007 -> 0.018, drops 0.007 -> 0.059). A crawl happens in 0.18 of the training episodes; it starts at a median 0.36 m,
  just outside the 0.25 m success radius, nearly always with a passive or hesitant partner. Only 0.09 of the crawls are ended by the partner taking over, so it is not free-riding.
- **A likely reason**: a small push there is hardly paid at once. Going 0.12 m/s faster at 0.36 m earns 0.033 per s of progress; the idle term is off inside 1 m. The large rewards
  (hold 1, success 2) come only after crossing the radius and stopping. Not tested.
- **`S2GB`'s extra collisions are not at the goal.** Five v3 rows, 5,760 replays (all identical to the record): beyond 2 m from the goal 0.219 vs `S2IB` 0.181, within 2 m 0.018 vs 0.015.
  The ending term does nothing beyond 1 m, so they are either a spill-over in the shared network or chance (all collisions against `S2IB` +0.041 [-0.004, 0.093]).
  Its ending gain is only partial: training timeouts -0.064 [-0.085, -0.042], episodes with 5 s or more of crawl 0.111 -> 0.072.
- **Precision**: two different runs, 4 pairs, 144 scenes: half width about 0.024-0.038 on the three rows, 0.046-0.063 on `F>L>F` alone.

## AK. Why paying the last metre did so little (Dec 24, 01:35; `AJ_ending/p5h_diag.py`, `stuck_*.py`, key 1, exploratory, after the registered read)

`P3S`, `P5C`, `P5H`: 3,456 episodes each (`follower`, `leader>follower`, `F>L>F`, 144 scenes). Inputs near the goal recorded in 6,912 replays, all equal to the registered episodes.

- **The crawl is smaller but still there.** Timeouts 0.25-1.5 m from the goal: `P3S` 0.170, `P5C` 0.155, `P5H` 0.130 (against `P3S` -0.039 [-0.067, -0.013], against the control -0.025
  [-0.078, +0.027]). Collisions and drops did not rise. The two fine-tunes of one parent drift apart by up to 0.1 in this number, which is why the interval was wide.
- **It is not chance.** The three arms get stuck in the same scenes (correlation 0.63-0.69 over scenes); a quarter of the scenes holds 0.72 of the `P5H` cases.
- **It depends on where the goal lies from the bar.** Behind the learner it pulls the bar lengthwise and finishes; with the rest of the way to the side it hardly tries:

  | Goal direction (180 = straight behind the learner, 0 = toward the partner) | 0-45 | 45-90 | 90-135 | 135-180 |
  |---|---|---|---|---|
  | command toward the goal at 0.3-0.7 m, `P3S` (share of full speed) | 0.14 | 0.06 | 0.16 | **0.52** |
  | the same, `P5H` | 0.19 | 0.08 | 0.24 | **0.61** |
  | ends stuck, by direction when first within 1 m, `P3S` (stuck or successful episodes) | 0.57 | 0.70 | 0.66 | **0.15** |
  | the same, `P5H` | 0.57 | 0.59 | 0.52 | **0.11** |

  Most stuck episodes that began with the goal behind end with it to the side (0.71 `P3S`, 0.59 `P5H`): it slides past, closest at a median 0.3 m, and does not correct.
- **A sideways rest can be closed**: in the 394 `P3S` episodes stuck that way, a script acting inside the last metre succeeds in 0.59 and drops in 0.01.
- **Not the cause**: force and force memory set to zero (command toward the goal +0.10 -> +0.12); "already moving" (+0.13). Hiding the obstacles helps a little (+0.19).
- **A guess that the control ruled out**: the command of stuck episodes vanishes at a point a median 0.56 m off the goal, which looked like a wrong idea of where the goal is. Successful episodes'
  inputs show the same (0.81 m). So the policy never aims at the goal precisely; it gets there because the usual approach carries it in.
- **A possible reason, not tested**: the actor gets the goal from its own base, divided by 5, so 0.3 m is 0.06 in the input, and must itself subtract the bar's position. From its hidden layer the
  remaining way can be read to 0.18-0.21 m RMS (linear map, held-out scenes), from its inputs to 0.09-0.18 m; the success radius is 0.25 m. Only the critic ever got this vector directly (`--critic-goal`).
  The other possible reason is too little practice with sideways endings.

## AL. After the final read on key 4 (Dec 25, 04:50; `AL_key4/after.py`, exploratory, no verdict)

- **Key 4 repeats key 1.** Success over `follower` + `leader>follower` + `F>L>F`, 144 scenes: `P3S` 0.540 -> 0.543, `P5H` 0.586 -> 0.609, `S2IB` tie again. By task on key 4, `P5H` / `P3S`: T1 0.75 / 0.70, T4 0.61 / 0.53,
  T8 0.47 / 0.40. The gain is in timeouts (T8 0.178 vs 0.242), not in collisions or drops.
- **The 0.028 clean drops reported for `P3S` on Dec 22 were optimistic**: 16 scenes per task. With 48 it is 0.041 on key 1 and 0.037 on key 4.
- **Where clean drops come from**: two thirds in the two rows where a passive partner suddenly starts to lead (`F>L>F` 0.12, `follower>leader` 0.07); 0.90-0.95 of those within 3 s of the change, median 0.7 s.
- **Held-out styles** (16 scenes per task; `P5H` / `P3S` / `S2IB`; clean drops):

  | Style | Clean drops | References (`comply`, `key_oracle`) | Note |
  |---|---|---|---|
  | H1 late corrector | 0.060 / 0.055 / 0.026 | 0.000, 0.010 | success 0.534 / 0.466 / 0.500, `key_oracle` 0.427, `dodge` 0.552 |
  | H2 curve walker | 0.234 / 0.260 / 0.401 | 0.000, 0.062 | |
  | H3 turner (J / L keys only) | **0.393 / 0.297 / 0.435** | 0.000, 0.104 | seeds from 0.15 to 0.60 |

  So a player who keeps turning the bar, or walks curves, tears it in 0.23-0.39 of the episodes (`P5H`, `P3S`; up to 60 s long), and the references show that most of it is avoidable. H1 is handled about as well as by the
  references that see the keys. `P3S` is not shown better or worse than `S2IB` or `P5H` on any style (all intervals contain 0).
- **Single seeds differ much, also on key 1.** Key 1 | key 4:

  | | 3 rows | Clean drops | Opening, 135 / 180 | Reversal at 0.25 m/s² | H3 clean (key 4) |
  |---|---|---|---|---|---|
  | `P5H_s72` | 0.58 / 0.61 | 0.06 / 0.05 | 0.25 / 0.26 | 0.21 / 0.29 | 0.57 |
  | `P5H_s73` | 0.61 / 0.64 | 0.03 / 0.03 | 0.25 / 0.21 | 0.03 / 0.03 | 0.22 |
  | `P5H_s78` | 0.56 / 0.56 | 0.05 / 0.04 | 0.31 / 0.26 | 0.08 / 0.15 | 0.60 |
  | `P5H_s79` | 0.60 / 0.62 | 0.03 / 0.02 | 0.18 / 0.16 | 0.06 / 0.04 | 0.18 |
  | `P3S_s72` (today's demo) | 0.52 / 0.52 | 0.04 / 0.04 | 0.22 / 0.19 | 0.12 / 0.08 | 0.15 |

  The registered text keeps `s72` for the demo, but `P5H_s72` is the weakest `P5H` seed for drops. Key 1 alone already points to `s79` (fewest clean and opening drops) or `s73`. Which seed the demo uses is the
  user's choice and must be stated; claims stay with the mean of the four seeds.

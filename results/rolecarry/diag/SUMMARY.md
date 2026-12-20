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

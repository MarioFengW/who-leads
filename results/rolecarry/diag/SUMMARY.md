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

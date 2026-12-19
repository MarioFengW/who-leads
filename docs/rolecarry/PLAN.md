# rolecarry — overall plan

Owner: uuuu9923 (Ryan). Living document: change it when a decision changes. Day-to-day status is in
`PROGRESS.md`; hand-over notes for a new session are in `HANDOVER.md` (written on request).

## Question

Two TidyBots carry a 1.8 m bar and feel each other only through it (spec v3). **Who decides the
direction, and can one policy tell whether its partner is leading and complement it?** It should yield
to a persistent intent, take the lead when the partner is passive, and switch when the partner switches,
whatever seat it sits in.

This continues the 2D zsc-carry line (`legacy-2d/`) in the team's 3D world. The team's title is "who
leads".

## Framing decision (Dec 19)

**One axis — who decides (leader ↔ follower) — plus role switching.** This replaces the 2D four-quadrant
role map (authority × effort). Why:
- In 3D the effort axis is physically weak:
  - each 46 kg base drives itself, and the bar (1.92 kg) is held by stiff wrists, so both robots move at
    one velocity;
  - "who does the work" mostly collapses into "whose intent dominates", which is authority again;
  - in the port, assist and passive partners differ by one following-share parameter.
- The team's question and Mario's metrics (heading authority, yield latency) live on this axis.
- Fewer moving parts while the 3D physics itself is still being tamed.

**What is kept from the quadrants: leaders differ in how strongly they show their intent.**
- In 2D, a pool whose leaders always pushed at full strength (v6) taught "weak push = no authority".
  Held-out slow taps were then followed 0.05 of the time.
- Adding weak and tapping leaders (v7) fixed it: 0.84.
- A human with a keyboard taps, hesitates and reacts late, so the demo will meet weak leaders.

The 2D four-cell pool is still in the code (`--pool quad`) for a later comparison.

## Batch 1 (night of Dec 19)

Two arms × 3 seeds, everything else identical:

| Arm | `--pool` | Leaders in the training pool |
|---|---|---|
| **A** (main) | `axis` | half strong (intent 0.6–1, steady); half weak (steady 0.15–0.5, or full-speed taps on 15–50 % of 0.4–1.2 s) |
| **B** (control) | `binary` | always full strength, steady |

Both arms:
- followers 35 % (lazy followers, half take over after 5–25 s), hesitant 15 %;
- switching, changes of mind (PRE / MID / POST), yielding after 2–6 s blocked (never if a ≥ 0.8), drags;
- `--p-dead-end 0.15` (the open 2D v7b fix: 15 % of episodes end with a partner passive for good);
- role head on partner authority only (`--role-targets a`, aux 0.2);
- privileged critic, min-std 0.1, μ penalty 1.0;
- the reward and PPO settings of `RECIPE.md`;
- spec rules during training (collisions end the episode);
- scene banks T1 / T4 / T8 × 512, equal weights;
- seeds 1, 2, 3 (`B1_axis_s1`, `B1_binary_s1`, ...).

Steps: each run gets an equal share of meow2's free cores. Up to 100M decisions if the throughput allows
it before morning, at least 40M; checkpoints every 25 iterations. The numbers actually used are in
`PROGRESS.md`.

Compute:
- the simulation runs on CPU worker processes;
- a GPU is used only if the benchmark shows it saves ≥ 20 % wall time, and then all runs share one card;
- a cron watchdog (`scripts/rolecarry/watchdog.sh`) restarts dead runs from `latest.pt` and keeps the
  night's GPU use within the budget the user gave (16 GPU-h; the guard stops GPU use at 14 h).

### What batch 1 should answer

Evaluated on our validation scenes (key 1), validation tier, both seats.

| Question | Measure | Read |
|---|---|---|
| Does it learn the task at all in 3D? | spec self-play success; success with a lazy follower | first sanity check |
| Does it follow a strong leader? | `leader_strong` partner authority, resistance by lead time, paired follow (base) | A ≈ B expected |
| **Does it follow a weak or tapping leader?** | `leader_weak`, `leader_tap` authority; paired follow (weak, tap_slow) | **A > B is the 2D result; this is the batch's main comparison** |
| Does it lead a passive partner to the goal? | `follower` success; `leader>follower` success | must be high in both arms |
| Does it switch? | latency on `leader>follower`, `follower>leader`, `leader>mind` | |
| Seed spread | all of the above, per seed | 2D had one bad seed in three |

### Decision rules (written before looking)

1. **A beats B on weak/tap following** (≥ 0.15 absolute on paired follow weak/tap_slow, seed means, with
   no loss on passive success) → the strength-diversity result carries to 3D. Keep the axis framing;
   batch 2 goes to robustness and the demo.
2. **A ≈ B** → in 3D the strength of the intent matters less (the wrists may make intent obvious
   whatever the strength). That is a result too; keep the simpler pool and report it.
3. **Neither learns the task** (spec self-play success < 0.3 on T1) → fix learning first (curriculum,
   `--soft-contacts`, reward scale) before any role question.
4. **Leading a passive partner fails** (< 0.8) → raise `--p-dead-end` or tune the lazy follower; this
   was the 2D failure too.
5. The four-quadrant pool (`quad`) is tried when compute is free and the axis result is in, or if A
   shows a gap the effort axis could explain (it follows weak leaders but works against an assisting
   partner).

### What batch 1 actually was and what it showed (Dec 19)

- 2 arms × **2** seeds, not 3: the user's cgroup allows 16 CPUs. 15.6–17.0M decisions per run.
- Rules 3 and 4 fired: spec self-play success 0, passive-partner success 0. Axis vs binary is not
  readable. Details in `results/rolecarry/batch1/SUMMARY.md`.

## Diagnosis (Dec 19) and what it changes

Full tables: `results/rolecarry/diag/SUMMARY.md`. Two separate problems:

1. **The policy does not learn to lead**, although leading is feasible (geo 0.79 on the training
   passive pool) and correctly rewarded. This is exploration / optimisation: the std collapsed with
   entropy coefficient 0, and half of the episodes are near-unwinnable (point 2), which drowns the
   signal.
2. **The scripted leaders are bad leaders in 3D.** An ideal follower reaches only 0.08–0.34 with
   them, because the leader's own robot hits obstacles. Geo leads the same follower to 0.79. A
   follower cannot learn "yield to the leader" from episodes the leader loses anyway.

Proposed order (to agree with the user):
1. Training ablations `D_*` (running): passive pool ± entropy ± soft contacts, and axis + entropy.
   They show whether PPO can learn to lead at all, and with what.
2. **Fix the scripted leader** so that a lazy follower (`lazy0.9`) reaches ≥ 0.7 with a strong leader.
   This is a change to the partner pool, so it is a framing-level change: check it against the
   one-axis framing, and do not patch case by case. Candidate: drive the leader with the same
   controller as geo (field, alignment, no own following share), keeping intent strength and timing
   as the only role variables.
3. A curriculum: lead a passive partner first, then the full pool. Or warm-start from the `D_pass_*`
   winner.
4. Then rerun batch 1 (axis vs binary), and the quad arm only if compute is free.

## Timeline

| Date | Milestone |
|---|---|
| Dec 19 (night) | batch 1 trained and evaluated (CPU eval in the morning) |
| Dec 19 | batch 1 read: neither arm learned. Diagnosis (scripted leaders, exploration); `D_*` ablations |
| Dec 19–20 | fix the leader script + learning recipe; rerun batch 1; team cross-play with Lucas's agents (adapter) |
| Dec 21 | soft poster deadline: 2D story + first 3D numbers + figures (role results, resistance over lead time, replays) |
| Dec 22–27 | 3D demo app (MuJoCo first and third person, keyboard partner, role display), final checkpoints, sealed tests |
| Dec 28 | poster and demo |

## Later work (not batch 1)

- Sealed tests after a checkpoint is chosen: test tier, team test set (key 0), detour test (E6, to port).
- POST (change of mind after commit) as an evaluation set.
- Cross-play adapter for Lucas's SB3 agents.
- 3D demo; what the human robot does with no keys pressed (a lazy follower, like the passive partner).
- Throughput work if needed (the partner, Driver and features are pure Python, about 1.2 ms per decision).

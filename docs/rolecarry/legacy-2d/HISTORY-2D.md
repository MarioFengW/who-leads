# The 2D research line (zsc-carry, Dec 9–17, 2026)

This is a distilled English history of the private repo `uuuu9923/zsc-carry`. The original 21 working
documents are in Traditional Chinese (`docs/00`–`docs/21` there, last commit `13d73b6`). This page is the
part that the 3D port builds on; numbers are in `FINDINGS-2D.md`.

## Question

Two robots carry one rod around obstacles to a goal. They were trained separately, cannot talk, and feel
each other only through the rod. **Who decides, and how does a policy notice and switch roles mid-carry?**

The final goal is a demo: a person drives one end, the policy drives the other. The policy should yield
when the person has a persistent intent, and lead to the goal when the person is passive. Roles can change
during an episode.

## Environment

- VMAS (2D, batched on GPU).
- Two point agents (radius 0.033), each pushing its own end of a rigid rod of 0.5 units with a 2D force.
- 10 Hz decisions, 1200 steps (120 s).
- Arena x ±1.4, y ±2.4. Start: the rod horizontal at y = −2.05. Goal: rod centre within 0.1 of (0, 2.05).
- Layouts: discs of 3 sizes plus up to 2 bars. Every layout is solvable, with ≥ 2 *real decisions* (pass
  left or right, both sides about as long).
- Training bank: 2048 layouts (`layout_seed 0`). Held-out bank: 512 layouts (`layout_seed 1`).

## Phases

| Phase | Dates | What | Outcome |
|---|---|---|---|
| L0/L1, pillar | Dec 9–13 | one pillar; M0 self-play, leaders, followers, stubbornness α, information asymmetry (M5) | R1–R6 (FINDINGS-2D §1): conventions break with new partners; the hard part is the role split, not reading the partner |
| Phase 0/1 | Dec 13–14 | role map (authority × effort); switching roles mid-episode | the framework |
| G5 / G5b v1–v4 | Dec 14–15 | `DemoCarry` (multi-obstacle layouts with decisions), `HumanPlayer` (scripted keyboard players: lead / follow / hesitate / stall, patience, changes of mind, wrong keys, delay), evaluation tools | analysis of goal overshoot and following failures |
| v5 | Dec 15 | field v2 shaping, shaping clip 1.25, 10-step force history, CPU training, cron watchdog | follows well; does not finish alone (dead-weight partner 0.19–0.22) |
| v6 | Dec 15–16 | v5 + off-goal drags + dead-weight players + privileged critic v3 + rod direction; 300M steps on GPU | finishing fixed; **held-out following collapsed** (slow taps 0.05 / 0.01 at it750); **authority drifted up with training** |
| eval v2 | Dec 16 | quality metrics (tug, contacts, jerk), tap-period sweep | no memory cliff: the real cause was "small force = no authority" (the steer cell was never trained) |
| **v7** | Dec 16–17 | **role-map partner pool** + force traces + role head + role-complementary tug penalty + min-std 0.1 | drift fixed, steer read; some seeds do not lead a passive partner; POST not better |

## The Dec 16 turn (important for the 3D design)

Before v7, each new failure got a new kind of training player. A passive one was added for one problem, a
weak one for the next: whack-a-mole.

Seen on the role map, the held-out failure (slow taps) was the **steer** cell: high authority, low effort.
All training players pushed at full force, so the policy learned that a small force means no authority.
That confuses the two axes.

The fix was structural:
- the training partners **cover the whole role map** and **switch cells mid-episode**;
- the evaluation measures the policy's own role directly (effort share, authority, resistance over time,
  switch latency).

The target behaviour, set by the user on Dec 16, is **"resist a little to show your own intent → yield and
follow → lead again once the partner pauses or agrees"**.

## Rules kept for the 3D port

- **No cheating.** The policy never observes the partner's intent, role, route or any subgoal. The force
  traces are computed only from the force the agent itself feels. Partner labels go only to the critic,
  the role head's targets and the reward.
- **No over-fitting to the evaluation.** There are three tiers of partner *style* (training, validation,
  sealed test), held-out layouts, selection rules written before looking, and means over seeds.
  - The sealed test tier and the detour test (the partner leads to a waypoint the policy never sees) are
    run only after a checkpoint is chosen.
- **Anchor every change to the role framework.** No patch per failure case.
- **Reproducibility.** New options default to off, so old runs reproduce bit for bit (checked by
  re-running one iteration against `log.csv`).

## Why the line moved to 3D

On Dec 16–17 the team decided to merge four directions into one repo and one shared 3D world: MuJoCo, two
TidyBots, a 1.8 m bar, spec v3 (`docs/unified-env-spec.md`).
- VMAS cannot do 3D physics.
- A 3D render of VMAS states would show extruded shapes sliding, with no turning bases, no sagging bar and
  no arms.

So the 2D line is kept as history and recipe, and the agent is retrained in TidyCarry (`../README.md`).

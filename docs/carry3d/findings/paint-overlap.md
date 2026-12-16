# PAINT vs our direction (read Dec 17, 2026)

Paper: Cao, An, Li, Coros, Hutter (ETH Zurich), "PAINT: Partner-Agnostic Intent-Aware Cooperative Transport with
Legged Robots", arXiv 2604.12852 (v2 dated Sep 2026; venue not stated in the text). Project page paint-bot.github.io.
Read in full (HTML version) by a helper agent (same model family); the summary below is its report, not checked
line by line against the paper.

## What they do
- One legged robot with an arm (ANYmal in the cross-body tests) follows a **leader**: a human in the real world, a
  **scripted push** (planar force +-40 N, yaw torque +-10 N m, ramped) in simulation. No learned partners, no pool.
- Intent = the push the leader puts on the payload. Sensed from the robot's own arm-joint history (no force sensor);
  a learned estimator predicts the push and feeds the policy. Teacher (sees the true push) distilled into a student.
- Two-level control (frozen walking policy below). Trained single-robot; 2–4 robot teams reuse the weights zero-shot.
- Longer joint history helps (1 / 4 / 8 steps ablation; 8 best).
- No obstacles, no navigation goal, no private information, no disagreement, no symmetry, no held-out learned
  partners. The follower never leads ("passively follows the leader's motion").
- Their future work: obstacle awareness and a navigation objective, asymmetric loading in multi-robot teams.

## What it means for us
| Our idea | In PAINT? |
|---|---|
| Intent read through the object | **Yes (their core claim).** Cite it; it is background, not our contribution. |
| Two learned robots, nobody assigned leader | No |
| Private waypoint: whoever knows more leads | No |
| Disagreement between partners | No |
| Test with never-met learned partners | No |
| Mirror symmetry | No |
| Practice partners of varied firmness | No (fixed-size scripted push) |
| Obstacles / route planning | No, but **named as their next step**: move fast here |

Our claim: **who leads when nobody is assigned — whoever knows more, worked out silently through the object.**
Borrowable: their history ablation supports our memory comparison; their push estimator resembles our optional
"guess the partner's intent" head.

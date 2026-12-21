# rolecarry — role-map agents on TidyCarry (uuuu9923)

**Question.** When two robots carry a bar and can feel each other only through it, who decides? Can one
policy notice a partner's role (authority × effort) and complement it: yield to a persistent intent, take
over when the partner is passive, and switch when the partner switches?

This is the 3D continuation of the zsc-carry research line (VMAS 2D, Dec 9–17). It runs on the team's
shared TidyCarry env under the unified spec v3: two TidyBots, a 1.8 m bar, velocity actions at 25 Hz,
the spec's observation rules and evaluation rules.

**Status (Dec 21, 13:31; the `follower>leader` row turned out to test a dead stop, see PLAN 13:31):** stage 1 (lead a passive partner, `--pool passive`) is closed with
the 640-env `B640x4` recipe: 0.848 lead-passive success on fresh scenes (key 2) vs the base's
0.728 (SUMMARY P, T). Stage 2 (partners that lead, switch, quit) is measured with a calibrated
role scorecard, `A` = min(lead side, follow side) (SUMMARY Q; `EVAL.md`): a privileged scripted
switcher reaches 0.56. The stage-2 pilot learned to follow and stopped leading (`A` 0.06, SUMMARY
R); in wave 1 a role-idle reward (the mirror of the role tug: lead when the partner does not)
raised `A` to 0.26 with both guardrails passing, while a warm start from the stage-1 leader
reached 0.38 but drops the bar with leaders (SUMMARY U). In wave 2 (SUMMARY V)
the scripted leader's final stretch added to that term raised `A` to 0.38 (guardrails pass; the stage-2 best);
the warm start with a fresh std reached 0.52 but fails the resistance guardrail, which turned
out to be measured mostly at the goal. Every arm drops the bar in 0.28-0.52 of takeovers within
1 s (a report-only measure, PLAN 06:50). Scaling to 640 envs / 120M (x4) is the biggest lever:
the role-idle term at x4 (`S2IB`) reaches `A` 0.64 and with the final stretch (`S2GB`) 0.65, both above
the privileged switcher and with the clearest role modulation, but both fail the registered resistance
guardrail, which at that level mostly measures station keeping at the goal (PLAN 11:53). Both are being
replicated to 4 seeds; whether the guardrail should count en route only is the user's decision.
See `HANDOVER.md` (state for a new session; rewritten Dec 21, 14:00), `OPERATIONS.md` (how to run
things), `PLAN.md` (decisions) and `PROGRESS.md` (log).

## Reading order

| Page | What |
|---|---|
| `HANDOVER.md` | start here in a new session: state, rules, open decisions |
| `OPERATIONS.md` | machines and their limits, ssh, cron, queues, evaluation, diagnosis, trouble |
| `PLAN.md` / `PROGRESS.md` | the plan and its decision rules / the day-by-day log |
| `MIGRATION.md` | where this branch comes from, what moved from zsc-carry and how, what did not |
| `legacy-2d/HISTORY-2D.md` | the 2D research path and the rules kept from it |
| `legacy-2d/FINDINGS-2D.md` | the 2D numbers behind the recipe (v7 batch, ablations) |
| `RECIPE.md` | what the trainer trains by default, every value |
| `PORTING.md` | every 2D → 3D translation, and what the 3D physics demands from a driver |
| `EVAL.md` | evaluation sets, tiers, metrics, selection rules, baseline numbers |

## Code

| Path | What |
|---|---|
| `src/who_leads/rolecarry/routes.py` | route fields per scene: shortest route, routes forced past each obstacle cluster on a side (field v2), decisions, clearance; `DecisionTracker` |
| `src/who_leads/rolecarry/bank.py` | precomputed scene banks (memory-mapped) for training; `RouteCache` for evaluation scenes |
| `src/who_leads/rolecarry/driver.py` | how a script commands the robot without tearing the bar (smoothing, feed-forward following, rigid-bar limit, arm unwinding) |
| `src/who_leads/rolecarry/partners.py` | `RolePartner` (training pool on the role map), `EvalRolePartner` (fixed scenarios, tiers train / val / val2 / test); `leader_ctl` v7 or geo |
| `src/who_leads/rolecarry/features.py` | the policy's observation: reference observation + own-force history + force traces |
| `src/who_leads/rolecarry/runner.py` | `CarryEpisode` (learner + partner + reward), `RewardConfig` |
| `src/who_leads/rolecarry/vec.py` | worker processes for PPO |
| `src/who_leads/rolecarry/policy.py` | Actor (with role head), Critic, checkpoints, `RoleCarryAgent` (the exchange format) |
| `src/who_leads/rolecarry/agents.py` | baselines: `RouteAgent` (geo), `ComplianceAgent` (comply), `AssistAgent` (assist; measuring stick only, failed its check, SUMMARY M) |
| `src/who_leads/rolecarry/evaluation.py` | evaluation episodes and metrics |
| `scripts/rolecarry/build_banks.py` | build training banks |
| `scripts/rolecarry/train.py` | PPO trainer |
| `scripts/rolecarry/evaluate.py` | evaluation CLI |
| `scripts/rolecarry/diagnose.py`, `trace.py` | outcomes on the training distribution by partner family; per-step traces and replays |
| `scripts/rolecarry/keeper.sh`, `watchdog.sh`, `status.sh` | cron job keeper: training and evaluation queues in `runs/rolecarry/` |
| `scripts/rolecarry/scorecard.sh` | stage-2 role scorecard of finished runs, on their own host |
| `scripts/rolecarry/ws_sync.sh`, `ws_dispatch.sh`, `ws_bench.sh` | CPU workstations: copy the environment, dispatch `NAME\|wsN\|args` runs and pull results back, measure throughput |
| `results/rolecarry/diag/H/` | Dec 20 diagnosis scripts: who hit, approach, obstacle probe, hidden-layer readout, block summaries (`agg.py`) |
| `tests/test_rolecarry.py` | tests of the package, including a trainer smoke test that also covers `--init` widening, rays and the proximity cost |

## Commands

Running, evaluating and diagnosing: `OPERATIONS.md`. A fresh checkout elsewhere needs once:

```bash
uv sync --extra rolecarry --extra plot
uv run --extra rolecarry python scripts/rolecarry/build_banks.py --tasks T1 T4 T8 --n 512 --workers 16
```

Use the agent in someone else's code (cross-play). It needs only the robot's own view:

```python
from who_leads.rolecarry.policy import RoleCarryAgent
from who_leads.envs.tidycarry.obs import robot_view
agent = RoleCarryAgent.load("runs/rolecarry/R1_s1/final.pt")
agent.reset(env.scene)
action = agent.act(robot_view(env.raw_state(), seat))
```

## Fairness (spec v3 section 4)

- The policy observes only `robot_view(raw, own seat)`: own base, own sensed wrist wrench, bar, goal,
  obstacles within 4 m. Nothing about the partner, its intent, role or route, and no subgoal. The
  rays (`--feat-rays`) are computed from the 8 obstacle slots of that view only.
- Route information is training-side only: start curriculum, reward (progress, proximity cost),
  privileged critic. The user ruled that an actor seeing the route direction or a subgoal is
  cheating (Dec 20).
  `test_features_hold_no_partner_information` checks it.
- Partner labels (role, plan, privileged state) are used only by the critic, the role head's training
  target and the reward. At deployment the actor alone acts.
- The scripted partners and the `geo` baseline read the route map. They are partners and references, not
  candidates.

## Next steps

See `HANDOVER.md`, section 8.

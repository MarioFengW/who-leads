# rolecarry — role-map agents on TidyCarry (uuuu9923)

**Question.** When two robots carry a bar and can feel each other only through it, who decides? Can one
policy notice a partner's role (authority × effort) and complement it: yield to a persistent intent, take
over when the partner is passive, and switch when the partner switches?

This is the 3D continuation of the zsc-carry research line (VMAS 2D, Dec 9–17). It runs on the team's
shared TidyCarry env under the unified spec v3: two TidyBots, a 1.8 m bar, velocity actions at 25 Hz,
the spec's observation rules and evaluation rules.

**Status (Dec 20, 19:20):** batch 1 (axis vs binary pool, Dec 18-19) did not learn. Since then the
line trains a narrower first task: lead a passive partner to the goal (`--pool passive`, val row
`follower` = lead-passive success). The from-scratch base recipe (`RECIPE.md` "Working recipe")
reproduces over 3 new seeds at 0.75 / 0.75 / 0.76 lead-passive success on key 1, collision 0.09
(`results/rolecarry/diag/SUMMARY.md` section O). One-variable sweeps (length, batch, proximity
cost) run on the CPU workstations ws1-ws10. Partners that lead (yield / follow, role switches)
are not trained yet; stage 2 is prepared: a scripted leader with geo's controller
(`--leader-ctl geo`), leader rows read on tier train next to the `comply` ceiling, and an oracle
check that every leading row can be won (SUMMARY sections L-N). See `HANDOVER.md` (state for a new
session; last rewritten Dec 20 15:00), `PLAN.md` (decisions; the user's restated goal) and
`PROGRESS.md` (log).

## Reading order

| Page | What |
|---|---|
| `HANDOVER.md` | start here in a new session: state, rules, open decisions |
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
| `scripts/rolecarry/ws_sync.sh`, `ws_dispatch.sh`, `ws_bench.sh` | CPU workstations: copy the environment, dispatch `NAME\|wsN\|args` runs and pull results back, measure throughput |
| `results/rolecarry/diag/H/` | Dec 20 diagnosis scripts: who hit, approach, obstacle probe, hidden-layer readout, block summaries (`agg.py`) |
| `tests/test_rolecarry.py` | 26 tests, including a trainer smoke test that also covers `--init` widening, rays and the proximity cost |

## Commands

```bash
uv sync --extra rolecarry --extra plot
uv run --extra rolecarry pytest tests/test_rolecarry.py          # about 1 min

# once: training scene banks, CPU (512 scenes per task, a few minutes on 16 cores)
uv run --extra rolecarry python scripts/rolecarry/build_banks.py --tasks T1 T4 T8 --n 512 --workers 16

# train (not run yet)
uv run --extra rolecarry python scripts/rolecarry/train.py --name R1_s1 --seed 1 --workers 16 \
    --envs-per-worker 16 --seg 128 --total-steps 100e6 --device cuda

# evaluate on our validation scenes (key 1), both seats
uv run --extra rolecarry python scripts/rolecarry/evaluate.py --subject R1=runs/rolecarry/R1_s1/final.pt \
    --set spec fixed switch follow --tasks T1 T4 T8 --n 64 --tier val --out results/rolecarry/R1_val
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

## Next steps (to discuss)

1. **Build the banks and benchmark throughput.** 16 workers on meow2, CPU only. Check the 3 h estimate for
   100M decisions.
2. **First batch.** Proposed arms:
   - v7 recipe × 3 seeds;
   - v7 + `--p-dead-end 0.15` (the open 2D v7b fix);
   - `--soft-contacts` (collisions recorded during training) to see whether learning starts faster.

   GPU only for the update step; needs approval.
3. **Scripted partners.**
   - Scripted leaders with a purely following partner still hit posts; T8 is hard for scripts. Tune them
     (or let the trained policy show that it can help) before reading role metrics on T8.
4. **To port later.**
   - the detour test (E6, sealed);
   - the 2D quality metric POST (a change of mind after commit, by geometric phase). Its triggers already
     exist in the partner; the evaluation set does not.
5. **Cross-play.** Lucas's SB3 policies need an adapter (`model.zip` + VecNormalize). His agents see the
   reference observation, so the adapter only replays his frame stacking.
6. **3D demo.** MuJoCo rendering, first and third person, from the replay JSON. The open decision is what
   the human's robot does with no keys pressed; the passive partner here suggests a lazy follower.

# rolecarry — role-map agents on TidyCarry (uuuu9923)

**Question.** When two robots carry a bar and can feel each other only through it, who decides? Can one
policy notice a partner's role (authority × effort) and complement it: yield to a persistent intent, take
over when the partner is passive, and switch when the partner switches?

This is the 3D continuation of the zsc-carry research line (VMAS 2D, Dec 9–17). It runs on the team's
shared TidyCarry env under the unified spec v3: two TidyBots, a 1.8 m bar, velocity actions at 25 Hz,
the spec's observation rules and evaluation rules.

**Status (Dec 22, 18:30):** stage 1 (lead a passive partner, `--pool passive`) is closed with the
640-env `B640x4` recipe: 0.848 lead-passive success on fresh scenes (key 2) vs the base's 0.728
(SUMMARY P, T2). Stage 2 (partners that lead, switch, quit) was evaluated on the calibrated
Scorecard v3 (`V3_scorecard/v3.py`, 6 locked guardrails including `F>L>F` and `L>F>L` multi-switch,
SUMMARY X) on fresh scenes (key 3, SUMMARY Y): **`S2IB`** (`x4 W1-idle`, 4 seeds) won (`A_v3` 0.605,
all 6 guardrails passing; `S2GB` failed `f2l_drp1s` 0.143 > 0.12). In Phase 2 (SUMMARY Z) we built
the 7-row Demo-Player Stress Test Suite (`Z_demo_suite/suite.py`) and the 3D interactive keyboard
demo prototype (`demo3d.py` / `demo3d_app.py`, D5 physics, 3.23 ms/step CPU). In Phases 3–4
(SUMMARY AA, AB), fixing two legacy `RolePartner` training bugs (`--smooth-switch`, arm **`P3S`**,
4 seeds) produced a uniform win over `S2IB` on key 1 (`A_v3` 0.635 vs 0.598, all 4 seeds pass all 6
guardrails with `f2l_drp1s` 0.070, held-out `val_fol` 0.753 vs 0.659 `+0.094 > 2 SE`, collisions
halved to 0.047, `spec` 0.740, `val_hesit` 0.271, zero-delay laptop-physics `post_reverse` `drp1`
0.044 / `succ` 0.477). Quadratic wrist-force safety margin at 14.3 N (`P4M`/`P4MD`) achieved record
bar-keeping (`kept_d` 0.964, zero-delay `post_reverse drp1` 0.017) but clipped 14% of normal cruising
and lowered `A_v3` (0.57); `role_idle_final = 1.0` (`S2GB`/`P4MG`) is conclusively closed. Key 4 is
untouched and reserved for final validation. See `HANDOVER.md` (rewritten Dec 22, 18:30),
`OPERATIONS.md`, `PLAN.md`, and `PROGRESS.md`.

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
| `src/who_leads/rolecarry/demo3d.py`, `scripts/rolecarry/demo3d_app.py` | 3D interactive keyboard demo prototype (D5 physics, MuJoCo camera + 2D minimap, obstacle editor, role-head & wrench HUD) |
| `scripts/rolecarry/demo3d_app_v2.py`, `src/who_leads/rolecarry/demo3d_v2.py`, `tidybot_view.py`, `assets/tidybot/` | demo app **v2**: the same game drawn with TidyBots (picture only, physics untouched), real-time pace, fixed key handling; v1 above is kept unchanged. `make_tidybot_assets.py` made the assets from MuJoCo Menagerie (licences beside them) |
| `scripts/rolecarry/build_banks.py` | build training banks |
| `scripts/rolecarry/train.py` | PPO trainer |
| `scripts/rolecarry/evaluate.py` | evaluation CLI |
| `scripts/rolecarry/diagnose.py`, `trace.py` | outcomes on the training distribution by partner family; per-step traces and replays |
| `scripts/rolecarry/keeper.sh`, `watchdog.sh`, `status.sh` | cron job keeper: training and evaluation queues in `runs/rolecarry/` |
| `scripts/rolecarry/scorecard.sh` | stage-2 role scorecard of finished runs, on their own host |
| `scripts/rolecarry/ws_sync.sh`, `ws_dispatch.sh`, `ws_bench.sh` | CPU workstations: copy the environment, dispatch `NAME\|wsN\|args` runs and pull results back, measure throughput |
| `results/rolecarry/diag/H/` | Dec 20 diagnosis scripts: who hit, approach, obstacle probe, hidden-layer readout, block summaries (`agg.py`) |
| `results/rolecarry/diag/V3_scorecard/` | Scorecard v3 (`v3.py`, calibrations 1–2, fresh key-3 selection) |
| `results/rolecarry/diag/Z_demo_suite/`, `P4_screen/` | Phase-2 7-row demo-player stress suite (`suite.py`), zero-delay `post_reverse` (`nodelay_rev.py`), Phase-4 screening & replay diagnostics |
| `results/rolecarry/checkpoints/` | backed-up milestone checkpoints (`B640x4`, `S2G`, 4-seed `S2IB`, 4-seed `S2GB`, 4-seed `P3S`, `P5F`, `P5G`, `P5C`, and the final policy `P5H`; the demo uses `P5H_s79`) |
| `tests/test_rolecarry.py` | 35 unit & smoke tests of the package (including `--init` widening, rays, proximity, Phase-3 partner flags, and quadratic strain margin) |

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

See `HANDOVER.md`, section 7.

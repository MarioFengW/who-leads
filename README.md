# who-leads

Coordination with an unseen partner fails when it is unclear who leads. NTU Robot
Perception and Learning (Fall 2026), team final project.

**Final poster (Dec 28, 2026):** [`poster/share/EV_group8.pdf`](poster/share/EV_group8.pdf). Its data and how it is built: [`poster/share/README.md`](poster/share/README.md).

## The question

Two agents carry a shared object in 3D without messages. With a partner they never
trained with, coordination breaks in two ways:

1. **Nobody yields (rigid authority).** A policy trained against fixed partners
   learns not to give way when the partner takes the lead.
   Fix to test: varied partners that sometimes lead and sometimes do not.
2. **Both yield or both pick differently (symmetric convention).** The two sides are
   interchangeable, so nothing breaks the tie (for example, which side of a post).
   Fix to test: break the symmetry, by mirroring or by assigned roles (leader/follower).

Both are the same question: who decides.

## Layout

| Path | What | Status | Owner |
|---|---|---|---|
| `src/who_leads/envs/base.py` | Contract the 3D env must meet (`ProbeableCarryEnv`) | ready | Mario |
| `src/who_leads/envs/` (3D env) | The research environment | **slot, empty** | Ryan (TBD) |
| `src/who_leads/envs/tidycarry/` | Shared 3D carry env (MuJoCo): two TidyBot-sized robots and a bar, tasks T1/T4/T8/Maze, replays, probe adapter. See [`docs/unified-env/IMPLEMENTATION.md`](docs/unified-env/IMPLEMENTATION.md) | draft | Lucas |
| `src/who_leads/rolecarry/` | Role-map agents on TidyCarry (port of zsc-carry v7): scripted role-map partner pool, route fields, own-force observation with a role head, PPO trainer, role evaluation. See [`docs/rolecarry/README.md`](docs/rolecarry/README.md) | training (first stage: lead a passive partner) | uuuu9923 |
| `src/who_leads/envs/toy.py` | Point-mass reference env, used by tests only | ready | Mario |
| `src/who_leads/probes/` | Probe partners that take the lead at an onset or never do; trial runner | ready | Mario |
| `src/who_leads/metrics/` | Heading authority, authority span, yield latency and rate, effort share, conflict, bootstrap CIs | ready | Mario |
| `src/who_leads/partners/` | Training partners: fixed, varied initiative, perturbed (state-coverage control) | empty | TBD |
| `experiments/rigidity/` | Form 1 | plan only | TBD |
| `experiments/symmetry/` | Form 2 | plan only | TBD |

Definitions: [`docs/metrics.md`](docs/metrics.md). What an environment must provide:
[`docs/env-contract.md`](docs/env-contract.md).

## Source repositories

Each member's earlier work, where the evidence for the two forms comes from. When
code is reused here, copy it from the commit listed (or a newer one, and update this
table).

| Member | Testbed | Repository | Branch | Commit (date) | Feeds |
|---|---|---|---|---|---|
| Ryan | VMAS 2D rod carry, PPO, leader/follower roles and stubbornness alpha | [uuuu9923/zsc-carry](https://github.com/uuuu9923/zsc-carry) (private) | `g5b-v5` | `13d73b6` (2026-12-17, G5b v7 + baselines and ablations) | Form 1 (authority drift); role design for the 3D env; ported to `src/who_leads/rolecarry/` ([`docs/rolecarry/MIGRATION.md`](docs/rolecarry/MIGRATION.md)) |
| Lucas | MuJoCo 3D bar carry past a post, IPPO | [MarioFengW/rpl-bimanual-chunk-commitment](https://github.com/MarioFengW/rpl-bimanual-chunk-commitment) (private), package `playbook_zsc` | `crasni/zsc-role-playbook` | `8528499` (2026-12-14) | Form 2 (symmetric convention); candidate 3D env base |
| Lucas | same, trainer fix | same repository | `crasni/zsc-trainer-fix` | `575af36` (2026-12-14) | |
| Mario | gym-aloha handover, imitation (StateACT), partner variety | [MarioFengW/rpl-bimanual-chunk-commitment](https://github.com/MarioFengW/rpl-bimanual-chunk-commitment) (private) | `main` | `1751b60` (2026-12-13) | Form 1 (forced pulls, adaptive receiver) |
| Mario | in-air insertion probe | same repository | `feat/insertion-probe` | `dbcfe31` (2026-12-16) | Second task; findings in `docs/insertion_findings.md` |
| Mario | sensing ablation | same repository | `feat/sensing-ablation` | `fcc2a6f` (2026-12-16) | Partner observation matters (-19.6 points when blinded) |
| Mario | team figures and numbers | same repository | `feat/team-synthesis` | `123b3a7` (2026-12-14) | Cross-testbed figures |
| Sean | robosuite pot carry, BC + residual RL | S3an0211/coop-lift (private, not visible to this repo's owner) | to confirm | to confirm | Form 1 (83% to 73% with the other learned arm) |

## Setup

```bash
uv sync
uv run pytest --cov=src          # 93 tests
uv run python scripts/probe_demo.py
```

The role-map agents (`src/who_leads/rolecarry/`) need torch and scipy: `uv sync --extra rolecarry`
(see [`docs/rolecarry/README.md`](docs/rolecarry/README.md)).

`probe_demo.py` runs the probes on the toy env with a rigid and a compliant focal
agent and prints their authority and yield numbers, then the env-contract check on the
TidyCarry env (rigid and bar-following baselines, scored in the floor plane).

## Rules for the repo

- Each env, partner set or experiment pins the upstream commit it came from in its README.
- Paired trials: same seed and start for the passive and assertive probe.
- Report paired 95% bootstrap intervals over training seeds, not single runs.

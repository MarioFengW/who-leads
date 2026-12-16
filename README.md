# who-leads

Coordination with an unseen partner fails when it is unclear who leads. NTU Robot
Perception and Learning (Fall 2026), team final project.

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
| `src/who_leads/envs/toy.py` | Point-mass reference env, used by tests only | ready | Mario |
| `src/who_leads/probes/` | Probe partners that take the lead at an onset or never do; trial runner | ready | Mario |
| `src/who_leads/metrics/` | Heading authority, authority span, yield latency and rate, effort share, conflict, bootstrap CIs | ready | Mario |
| `src/who_leads/partners/` | Training partners: fixed, varied initiative, perturbed (state-coverage control) | empty | TBD |
| `experiments/rigidity/` | Form 1 | plan only | TBD |
| `experiments/symmetry/` | Form 2 | plan only | TBD |

Definitions: [`docs/metrics.md`](docs/metrics.md). What an environment must provide:
[`docs/env-contract.md`](docs/env-contract.md).

## Setup

```bash
uv sync
uv run pytest --cov=src          # 32 tests
uv run python scripts/probe_demo.py
```

`probe_demo.py` runs the probes on the toy env with a rigid and a compliant focal
agent and prints their authority and yield numbers.

## Rules for the repo

- Each env, partner set or experiment pins the upstream commit it came from in its README.
- Paired trials: same seed and start for the passive and assertive probe.
- Report paired 95% bootstrap intervals over training seeds, not single runs.

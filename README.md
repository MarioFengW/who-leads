# Who Leads? Zero-shot coordination in two-robot carrying

**How should a robot be trained so that it can work with a partner it has never met?**

Group 8: Lucas, Mario, Ryan, Sean. Final project of Robot Perception and Learning 2026, National Taiwan University.

[Poster (PDF)](poster/share/EV_group8.pdf) · [Live demo](#live-demo-take-the-other-end) · [Results](#the-arena-every-robot-meets-every-partner) · [Run it yourself](#run-it-yourself)

![Two TidyBot-sized robots carry a bar past an obstacle to a goal](poster/assets/hero.jpg)

## Summary

- **What we did.** Two of us each built a training method, apart from the other. **A** learns both roles: to lead
  and to follow. **B** practises with many different partners. Then every robot met every partner.
- **What happened.** Both beat training with one kind of partner: **+36 points (A)** and **+13 points (B)** with
  never-met partners. A and B, meeting for the first time, succeed in **83%** of trips with 1 obstacle, 66% with 4 and
  **44%** with 8.
- **What we learned.** A learned to give way. B learned to finish with a stranger. Still missing: steering. In front,
  B's robot hits obstacles with or without its training, and that limits the pair.

Everything here is simulation. There are no tests with people yet.

## The problem

At work a robot cannot rehearse with every partner first, but in training its partner is usually its own copy. With
1 obstacle, a robot trained that way succeeds in **89%** of trips with its own copy and in **21%** with robots it never met.

Our task: two robots each hold one end of a 1.8 m bar and carry it to a goal, past 1, 4 or 8 obstacles.

| | |
|---|---|
| **Senses** | its own motion and wrist force, the bar, the goal, obstacles within 4 m |
| **Never sees** | the partner, its plan or its role; there are no messages |
| **Success** | the bar rests at the goal within 45 s |
| **Failure** | a grip lets go (above 22 N), a collision, or time runs out |

A robot feels its partner only through the bar, and nobody is told who leads. If both lead, the bar is torn loose. If
both wait, nothing moves. One has to lead and the other has to follow.

## Two training methods

Both learn with PPO in the same MuJoCo simulation, with a network of 2 layers × 256 units. They were made apart from each other.

### A (Ryan): feel who leads, take the other role

A trains from scratch with scripted partners whose role can change mid-carry: 25% lead firmly, 25% lead gently or in
taps, 35% are passive and may take over, 15% hesitate between sides. The reward charges for fighting a leader and for
idling when nobody leads. A also learns to read out "is my partner leading?"; that estimate steers nothing.

The control **C** has the same learning but one passive partner. It learned only to lead.

| Success in unseen rooms | A | C |
|---|---:|---:|
| Leads (partner stays passive, or leads and then quits) | **70%** | 47% |
| Follows the partner's way | **75%** | 3% |
| The lead changes twice | **43%** | 9% |

Code: [`src/who_leads/rolecarry/`](src/who_leads/rolecarry/), [`scripts/rolecarry/`](scripts/rolecarry/).
Details: [`docs/poster_context/rolecarry/CONTEXT.md`](docs/poster_context/rolecarry/CONTEXT.md).

### B (Lucas): practise with many partners

Of B's 16 practice rooms, 10 hold its own copy, 4 hold earlier robots and 2 hold a script. B also learns to guess what
its partner does next, and has a 5 s memory. The control **D** practises with its own copy only.

| Success with never-met partners (%) | 1 obstacle | 4 obstacles | 8 obstacles |
|---|---:|---:|---:|
| D: itself only | 21.2 ± 2.4 | 3.9 ± 2.3 | 5.6 ± 0.8 |
| + varied partners | 47.4 ± 3.0 | 27.9 ± 4.1 | 14.7 ± 2.1 |
| + partner guess | 50.6 ± 1.9 | 31.1 ± 2.9 | 17.0 ± 1.7 |
| + 5 s memory = **B** | **50.8 ± 2.5** | **37.1 ± 2.4** | **18.2 ± 1.0** |

Code: [`scripts/tidycarry/`](scripts/tidycarry/).
Details: [`docs/unified-env/v3/FINDINGS.md`](docs/unified-env/v3/FINDINGS.md).

## The arena: every robot meets every partner

Success (%), mean ± s.d. over the row robot's training runs, both ends of the bar, 64 fresh scenes per task.

**1 obstacle**

| | A | B | C | D |
|---|---:|---:|---:|---:|
| **A** Ryan's robot | *85 ± 5* | **83 ± 4** | 63 ± 3 | 83 ± 3 |
| **B** Lucas's robot | **83 ± 1** | *86 ± 2* † | 58 ± 6 | 61 ± 21 † |
| **C** Ryan's control | 63 ± 3 | 58 ± 8 | *0 ± 0* | 60 ± 4 |
| **D** Lucas's control | 83 ± 5 | 61 ± 6 † | 60 ± 6 | *81 ± 4* † |

**4 obstacles**

| | A | B | C | D |
|---|---:|---:|---:|---:|
| **A** Ryan's robot | *75 ± 3* | **66 ± 6** | 55 ± 2 | 66 ± 3 |
| **B** Lucas's robot | **66 ± 2** | *62 ± 1* † | 50 ± 6 | 43 ± 10 † |
| **C** Ryan's control | 55 ± 3 | 50 ± 7 | *0 ± 0* | 50 ± 1 |
| **D** Lucas's control | 66 ± 3 | 43 ± 2 † | 50 ± 4 | *54 ± 3* † |

**8 obstacles**

| | A | B | C | D |
|---|---:|---:|---:|---:|
| **A** Ryan's robot | *61 ± 3* | **44 ± 2** | 41 ± 4 | 41 ± 4 |
| **B** Lucas's robot | **44 ± 3** | *27 ± 1* † | 35 ± 4 | 18 ± 5 † |
| **C** Ryan's control | 41 ± 1 | 35 ± 2 | *0 ± 0* | 38 ± 1 |
| **D** Lucas's control | 41 ± 4 | 18 ± 1 † | 38 ± 6 | *24 ± 2* † |

**Bold**: the two designs meet. *Italic*: other runs of the same design, a reference. † B and D grew from the same
robot, so these pairs are not zero-shot.

1. **Each method beats its control** with the same never-met partners: A 49% against C 12% and 14% (its two runs);
   B 41% against D 28%.
2. **A meets B: 83 / 66 / 44%** with 1 / 4 / 8 obstacles. Two runs of A together reach 85 / 75 / 61, two of B 86 / 62 / 27.
3. **A does as well with D as with B: 83 / 66 / 41%.** Neither of us predicted it.

The arena is an extra comparison, outside Lucas's registered plan. How its results are read was fixed before the run
([`poster/ARENA_METRICS.md`](poster/ARENA_METRICS.md)). The results with ten more partners are on the poster, and the
data of all 107,520 trips are in [`poster/data/arena/`](poster/data/arena/).

### Looking inside the arena

We looked at these after the results, so they are exploratory.

- **Who leads?** Where A and B prefer different sides of an obstacle, the pair goes B's side in 80% of trips: A gives
  way. With B's control D it is the same (81%).
- **On the way.** The front seat matters. With 8 obstacles, A with B succeeds in 66% of trips with A in front and 29% with B in front.
- **At the goal.** 94% of all time-outs end within 1 m of the goal. With held-out robots and 4 obstacles, 82% of B's
  arrivals come to rest, against 14% of D's.
- **An eager helper.** With a script that follows every move, the bar keeps turning at the goal and A succeeds in 7% of
  trips. When the same script stops the turning, 49% succeed (Ryan's test, other rooms).

More: [`docs/arena_deep/FINDINGS.md`](docs/arena_deep/FINDINGS.md).

## Conclusion

**Understand the task itself, not just the partner.**

1. Like RL reward design, good training captures the core of the task.
2. RL's out-of-distribution (OOD) problem is still there with a new partner.
3. Partner variety helps, but the key is capturing the task's basic behaviour.

## Same question, other tasks

**A handover (Mario).** Imitation learning, 900 trials per number.

| Success | Trained with one kind of giver | Trained with varied givers |
|---|---:|---:|
| Giver stays and waits | 7% | **95%** |
| Giver comes closer | 31% | **91%** |

**Do two arms gain by sharing? (Sean)** Diffusion Policy on RoboFactory, 50 matched scenes, 1 training run.
Sharing past commands gave no consistent gain.

| Success | Independent | Share commands | One policy for both arms |
|---|---:|---:|---:|
| Stack two cubes | 12% | 6% | **58%** |
| Place food in a pot | 28% | **32%** | 18% |

Sean's code and results are on the branch
[`S3an0211/coop-lift-robofactory`](https://github.com/MarioFengW/who-leads/tree/S3an0211/coop-lift-robofactory).
The handover code is in a separate private repository (see [Where the work came from](#where-the-work-came-from)); its
analysis is in [`experiments/rigidity/`](experiments/rigidity/).

## Run it yourself

You need [uv](https://docs.astral.sh/uv/) and Python 3.10 or newer. Trained models of A, B, C and D are in the repository.

### Live demo: take the other end

You drive one robot with the keyboard and A drives the other. Linux or WSL2, with `python3-tk`:

```bash
uv sync --extra rolecarry
uv run --extra rolecarry python scripts/rolecarry/demo3d_app_v2.py
```

| Key | Does | Key | Does |
|---|---|---|---|
| WASD or arrows | move | N | next map |
| J / L | turn | P | next partner |
| Space | brake | M | place obstacles |
| Tab | take the other end | C / V | camera / robot look |
| K | save a replay | R | restart |

Things to try: let go of the keys and A leads; hold a key to go the other way round an obstacle and A comes along; let
go again and A takes the lead back.

### Tests

```bash
uv run --extra rolecarry --with stable_baselines3 pytest
```

`stable_baselines3` is needed only by the tests of Lucas's trainer and evaluation.

### Arena, training and poster

| To do this | Read this |
|---|---|
| Play the arena, or a small test of it | [`experiments/arena/README.md`](experiments/arena/README.md) |
| Use A in your own code | [`docs/poster_context/rolecarry/ARENA.md`](docs/poster_context/rolecarry/ARENA.md) |
| Train or evaluate A | [`docs/rolecarry/README.md`](docs/rolecarry/README.md), [`docs/rolecarry/RECIPE.md`](docs/rolecarry/RECIPE.md) |
| Train or evaluate B | [`scripts/tidycarry/train_ppo.py`](scripts/tidycarry/train_ppo.py); each model's exact command is its `cmd.txt` in [`results/tidycarry/checkpoints/`](results/tidycarry/checkpoints/) |
| Rebuild the poster | [`poster/share/README.md`](poster/share/README.md), [`poster/build.py`](poster/build.py) |

## Repository layout

| Path | What |
|---|---|
| [`src/who_leads/envs/tidycarry/`](src/who_leads/envs/tidycarry/) | The shared 3D carrying world (MuJoCo): [spec](docs/unified-env-spec.md), [implementation](docs/unified-env/IMPLEMENTATION.md) |
| [`src/who_leads/rolecarry/`](src/who_leads/rolecarry/) | A and C: scripted partners, observation, policy, evaluation, demo |
| [`scripts/tidycarry/`](scripts/tidycarry/) | B and D: trainer, partner practice, evaluation |
| [`src/who_leads/probes/`](src/who_leads/probes/), [`src/who_leads/metrics/`](src/who_leads/metrics/) | Probe partners and measures of who leads and who yields ([definitions](docs/metrics.md)) |
| [`experiments/arena/`](experiments/arena/) | The arena runner |
| [`experiments/rigidity/`](experiments/rigidity/), [`experiments/tidycarry_il/`](experiments/tidycarry_il/) | Mario's handover analysis; imitation learning in the shared world |
| [`docs/arena_deep/`](docs/arena_deep/) | The close reading of the arena trips |
| [`poster/`](poster/) | The poster, its data and its build script |
| [`results/`](results/) | Trained models and evaluation results |

The model files use the training names: A is `P5H_s72/73/78/79`, B is `V3_MB_keep_s1` to `s4`, C is `B640x4_s26/27` and
D is `V3_MA_PL_B_s1` to `s4`. In file names, `T1`, `T4` and `T8` are the tasks with 1, 4 and 8 obstacles.

## Where the work came from

Each member's earlier work, with the commit it was taken from. These repositories are private.

| Member | Work | Repository | Commit |
|---|---|---|---|
| Ryan | 2D carrying with leader and follower roles, moved here as `rolecarry` ([how](docs/rolecarry/MIGRATION.md)) | `uuuu9923/zsc-carry`, `g5b-v5` | `13d73b6` |
| Lucas | First 3D bar carrying past a post | `MarioFengW/rpl-bimanual-chunk-commitment`, `crasni/zsc-role-playbook` | `8528499` |
| Mario | Handover by imitation, varied givers | `MarioFengW/rpl-bimanual-chunk-commitment`, `main` | `1751b60` |
| Sean | Pot carrying and RoboFactory | `S3an0211/coop-lift` | `915e604`, `f2b115c` |

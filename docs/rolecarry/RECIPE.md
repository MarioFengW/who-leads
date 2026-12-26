# The rolecarry recipe (v7, ported to 3D)

This is what `scripts/rolecarry/train.py` trains by default. Every value has a CLI flag. How each value
was translated from 2D: `PORTING.md`. The 2D evidence behind each ingredient:
`legacy-2d/FINDINGS-2D.md`.

## Working recipe (Dec 20): the base of stages R / L / B / P

The v7 defaults below did not learn in 3D (batch 1, Dec 19). The line now trains a narrower task
first, then returns to the role pool. Stage 1: lead a passive partner from its own start to the
goal (val row `follower`). The current base is `K_ray_prox02`'s recipe, which differs from the
defaults like this:

| Flag | Value | Why (where) |
|---|---|---|
| `--pool passive` | the partner is always passive (a lazy follower); no role switches, no role head target | learning first (PLAN, Dec 19 14:10) |
| `--action-repeat 3` | each action is held 0.12 s (the env still runs at 25 Hz) | exploration at the 2D time scale (PLAN, Dec 19 14:10) |
| `--start-curriculum '{"skip0":0.8,"p_normal":0.25,"step":0.1,"up":0.3,"window":20}'` | reverse start curriculum, per worker | success signal on long routes (SUMMARY E, G) |
| `--critic-goal` | the critic also sees bar-centre-to-goal and time in the goal | the critic must see what the success rule sees (SUMMARY G) |
| `--r-hold-potential 1` | potential-based shaping of the 2 s hold at the goal | finish learnable (SUMMARY G) |
| `--ent-coef 0.005` + `--std-anneal 0.6,0.15` | entropy keeps the std at a cap that falls log-linearly over the run | the deterministic action must work without the noise (SUMMARY H) |
| evaluation action | the expected executed action E[clip(a)] (default; `--raw-mean` for the old clip(mu)) | clip(mu) over-pulls (SUMMARY H) |
| `--feat-rays 16` | 16 free-space distances from the own base's edge, recoded from the 8 obstacle slots (actor obs 160 -> 176) | near-field avoidance (SUMMARY J) |
| `--r-proximity-per-s 0.2 --r-proximity-margin 0.2` | up to 0.2 per s while a base or the bar is within 0.2 m of a wall or obstacle (training side) | a footprint signal before the touch; 1 per s is too strong (SUMMARY K) |
| `--workers 8 --envs-per-worker 20` | 160 envs, seg 128 | keep 20 envs per worker: the curriculum is per worker (SUMMARY K4) |
| `--total-steps 30e6`, `--threads 4` | | |

Each stage of PLAN's decision of Dec 20, 14:30 changes one of these values.

Base reproduced over 3 new seeds (stage R, `R_s19/20/21`): lead-passive success 0.76 / 0.75 / 0.75,
collision 0.07 / 0.07 / 0.14 on key 1 (SUMMARY O). For stage 2 (leading partners), the partner
pool will add `--leader-ctl geo` (PLAN Dec 20, 16:35); it does not change `--pool passive`.

Since then (SUMMARY P, R, T): **the stage-1 recipe is `B640x4`**: the table above with
`--workers 32 --envs-per-worker 20 --total-steps 120e6` (640 envs, the same number of updates as
the base, std cap 0.6 -> 0.15 over the 120M). Key 1: 0.86 vs 0.75; key 2 (fresh scenes, the
gate): 0.848 vs 0.728, collision 0.065. Proximity 0.1 / 0.4 at this setting did not differ. The stage-2 pilot (`--pool axis --p-dead-end 0.15 --leader-ctl geo` on this
base) learned to follow and stopped leading; stage 2 now tests incentive changes against it
(PLAN Dec 21 00:20): `--r-role-idle-per-s`, `--p-takeover`, `--init` from a stage-1 leader.
Wave 1 (SUMMARY U): `--r-role-idle-per-s 0.2` is the current stage-2 best (`A` 0.26 vs the
pilot's 0.06, guardrails pass); wave 2 (PLAN Dec 21 04:40) adds `--r-role-idle-final 1` (the
idle term follows the scripted leader into the goal) and `--init-std` (a warm start with a fresh
run's exploration). Not a recipe yet: stage 2 has no final read.
Since then (SUMMARY V, W, X, Y, AA, AB):
- **Stage-2 key-3 winner (`S2IB`, 4 seeds)**: `B640x4` + `--pool axis --p-dead-end 0.15 --leader-ctl geo --r-role-idle-per-s 0.2`. Won Scorecard v3 on fresh key 3 (`A_v3` 0.605, all 6 guardrails passing; `S2GB` with `--r-role-idle-final 1.0` failed `f2l_drp1s` 0.143 > 0.12).
- **Phase-3/4 leading arm (`P3S`, 4 seeds)**: `S2IB` + **`--smooth-switch`** (fixes `RolePartner`'s dead-stop takeover via D5 bumpless `vinit + delayc` + 10% Space-bar brake, and sets post-drag `self.silent` compliance to lazy-passive `0.90`). Uniformly improves `A_v3` (0.635), held-out `val_fol` (0.753, `+0.094 > 2 SE`), collisions (0.047), `spec` (0.740), `val_hesit` (0.271), and zero-delay `post_reverse` (`drp1` 0.044, `succ` 0.477) on key 1. Full flags are in `HANDOVER.md`, section 4.
- **Additional optional CLI flags added in Phases 3–4** (all off/0 by default unless enabled):
  - `--smooth-switch` (partner realism fix; used by `P3S`)
  - `--p-orient` (open-space orienting leaders; tested in `P3O`, not kept)
  - `--p-drag-takeover` (mid-episode continuous off-forward drag takeover; tested in `P3D`/`P4MD`)
  - `--r-role-idle-final` (continuous scale on `d_goal < 1 m` branch of `role_idle`; `1.0` closed by `S2GB`/`P4MG`, `0.35` too weak in `P3F`)
  - `--r-strain-margin-per-s` (default 0.0) & `--r-strain-margin-start` (default 0.65 of 22 N 3D peak wrist force): quadratic safety-margin penalty above threshold. `1.0 @ 0.65 (14.3 N)` improved bar-keeping (`kept_d` 0.964, zero-delay `drp1` 0.017) at the cost of cruising speed (`P4M`/`P4MD`); a lighter `0.4 @ 0.75 (16.5 N)` polish (`P5M`) is an open option in `HANDOVER.md`, section 7.

## Goal behaviour

Complement the partner on the role map (authority × effort):

| Partner | The policy should |
|---|---|
| leads with a persistent intent | yield and follow its side, after at most a short sign of its own intent |
| steers (persistent direction, little effort) | follow the direction and do the work |
| assists (follows) | lead to the goal |
| is passive | lead to the goal alone |
| switches roles | switch too |

Target pattern: **resist a little → yield and follow → lead again when the partner pauses**.

## Partner pool (`partners.py`, `RolePartner`)

Five families, drawn per segment, with continuous authority a and effort e:

| Family | Share | a | e |
|---|---|---|---|
| leader | 0.30 | 0.6–1 | 0.6–1 |
| steer | 0.20 | 0.6–1 | 0.15–0.5 (half steady, half full-speed taps) |
| assist | 0.15 | 0–0.3 | 0.6–1 |
| passive | 0.20 | 0 | 0 |
| hesitant | 0.15 | 0.3–0.6 | 0.3–1 |

Leaders:
- A leader with a ≥ 0.8 never yields. Other leaders yield after 2–6 s blocked; hesitant partners after
  0.5–2 s.
- Half of the passive segments take over as leaders after 5–25 s.
- Routes:

  | Route | Share | What it does |
  |---|---|---|
  | efficient | 40 % | the shorter side |
  | testing | 40 % | a random side at each decision |
  | off-goal drag | 20 % | 4–20 s; then half carry on, half go silent |

- Changes of mind: 25 % of leading decisions flip the side at PRE / MID / POST.

Switches:
- At each new decision, 50 % redraw the role.
- Each segment lasts 3–60 s, log-uniform. When it ends, 70 % redraw the family; 30 % keep it and change
  their mind.
- 20 % of episodes keep one role throughout.

New in 3D: compliance c per family (`PORTING.md`).

Held out from training (validation / test tiers only):
- slow taps (period ≥ 1.5 s);
- delay 0.7–0.9 s;
- continuous direction;
- a ±35° direction offset;
- fast switch-backs;
- bursts;
- fading force;
- detours to a waypoint;
- humans.

Open, from 2D (v7b): "passive to the very end" episodes. The 2D diagnosis was that too few partners stay
passive, so some seeds never learned to lead.
- Implemented as `--p-dead-end` (share of episodes) and `RolePartner(dead_end_after=(0, 20) s)`: the
  partner turns passive for good.
- Off by default, so the baseline recipe stays as in 2D. Suggested: 0.1–0.15 in the first 3D batch, as
  its own arm.

## Observation (`features.py`, 160 numbers)

- The spec's reference observation (93).
- Own-wrench history: 10 samples, 3 decisions apart (60).
- Force traces with τ 1 s and 3 s, plus vertical-torque traces (7).

Only the own robot's view (`robot_view`); nothing about the partner. `tests/test_rolecarry_features.py`
checks this.

## Networks and losses (`policy.py`, `train.py`)

- **Actor**: MLP 256-256, tanh. Gaussian with a state-independent log-std, clamped at ≥ 0.1 (`--min-std`).
- **μ penalty**: `relu(|μ| − 1)²` with weight 1.0 (`--mu-penalty`). Actions are clipped to [−1, 1]; the
  penalty keeps the mean inside.
- **Role head**: a linear layer on the actor's torso → (a, e). BCE on the partner's true role
  (`--role-aux-coef 0.2`). Labels are training-only.
- **Critic**: MLP 256-256 on the learner obs + the partner's privileged state (18: mode, intent, side,
  patience, progress, decision obstacle, never-take, impatience, drifting, role, leading, compliance)
  + the partner's last command (3). `--no-priv` turns the privileged part off.

## Reward (`runner.py`, per decision)

| Term | Value |
|---|---|
| progress on the partner's intent field | 1 per 3.6 m, clipped to ±(1.25 × bar step + 3 mm), baseline reset when the field changes |
| success | +2 |
| detach / drop / collision | −1 |
| time | −0.01 / s |
| any contact | −0.1 / s |
| strain | −0.05 / s × own horizontal wrist force / 22 N |
| partner forced to yield | −1 each |
| a decision passed against the side the partner led | −1 each |
| role tug while the partner leads | −0.2 / s × ramp × relu(−a · plan), ramp 0 → 1 over 1–3 s of leading |

## PPO

- Rollouts: 16 workers × 16 envs, segment 128 decisions (32,768 samples per iteration).
- γ 0.998, λ 0.98; clip 0.2; 5 epochs × 8 minibatches; lr 3e-4; grad norm 1.0; entropy 0.
- Time-outs are bootstrapped.
- 100M decisions per run (2D v7: 100M steps).
- Rules during training:
  - the spec's evaluation rules, collisions included;
  - `--soft-contacts` records collisions instead.
- Scenes:
  - banks of 512 scenes per task for T1 / T4 / T8, equal weights;
  - spec "eval" layout with training seeds starting at 0. The spec's test seeds start at 10⁹.

Throughput, measured on meow2:
- one process runs about 550 decisions/s with the partner, features and reward in Python (the bare env
  runs about 1,500/s, Lucas's measurement);
- 16 workers should give about 9k decisions/s, i.e. 100M decisions in about 3 h. This is not measured
  yet;
- the Python overhead (partner, Driver, features, about 1.2 ms per decision) is the place to optimise if
  needed.

## The 2D recipe flags, for reference

```text
G5B7_s1 --seed 7001 --total-steps 100e6 --n-envs 8192 --seg 32 --force-hist 10 --rod-dir --field-v 2
  --shaping-clip 1.25 --mu-penalty 1.0 --wall-penalty 0.01 --yield-penalty 1 --against-penalty 1
  --obs-intent --player-pool role --priv-v 4 --role-aux-coef 0.2 --role-tug-coef 0.02 --min-std 0.1
```

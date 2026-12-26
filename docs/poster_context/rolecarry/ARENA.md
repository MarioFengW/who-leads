# rolecarry in the shared arena

For whoever builds the cross-play arena. Everything here runs from a fresh clone of `uuuu9923/zsc-carry`, or of a merge of it with
`origin/main`. Checked on Dec 26, 2026 (Linux, Python 3.10+). Windows: not tested.

## 1. Read this first: what the arena can and cannot show

- **Do not rank policies by one average success rate.** It hides what this project is about. Our policy that *only ever led* succeeds in 87% of
  carries with a passive partner, more than our final policy (82%), and in 57% with a tapping one, but in 0% with a partner who insists. Report each
  policy **per kind of partner, and its worst case**.
- Put *takes the partner's way* next to *success*: a policy can arrive without ever having followed.
- Keep the outcomes apart: torn bar (nobody yields), timeout (nobody leads), collision (often the partner's own robot).
- Say what each policy was trained on. Ours saw 1, 4 and 8 obstacles; a drop at 4 or 8 for a policy trained with one is task range, not strangeness.

## 2. Models (`models/`, all seeds, 0.45 MB each)

| File | What | Training seeds |
|---|---|---|
| `P5H_s72.pt`, `P5H_s73.pt`, `P5H_s78.pt`, `P5H_s79.pt` | **the final policy** | 72, 73, 78, 79 |
| `B640x4_s26.pt`, `B640x4_s27.pt` | **baseline: only ever led** (trained only with a passive partner) | 26, 27 |

These are the actors only (112,135 numbers each), without optimiser, critic or paths; their actions are identical to those of the full
training checkpoints in `results/rolecarry/checkpoints/`. Use all four seeds and report the spread; one seed is not the policy.
Earlier versions are there too (`P3S_*`, `S2IB_*`: the ones in Mario's cross-play test).

## 3. Load a model and step it as either end

```bash
uv sync --extra rolecarry
uv run --extra rolecarry python docs/poster_context/rolecarry/smoke_test.py
```

`smoke_test.py` is also the shortest example (`play()`, 12 lines). The interface:

```python
from who_leads.envs.tidycarry.obs import robot_view
from who_leads.rolecarry.policy import RoleCarryAgent

agent = RoleCarryAgent.load("docs/poster_context/rolecarry/models/P5H_s79.pt")
agent.reset(env.scene)  # at the start of every carry
action = agent.act(
    robot_view(env.raw_state(), end)
)  # end 0 or 1; (vx, vy, turn), own bar frame, in [-1, 1]
```

One agent object per end; it keeps its own memory of the wrist force. Call `act` at **every** environment decision (25 Hz): it holds each action for three
decisions by itself. It needs nothing else, and `robot_view` contains nothing about the partner.

Expected output (about 30 s on one CPU core; times may differ slightly between machines):

```text
P5H_s72     action -0.487, -0.746, +1.000  ok
P5H_s73     action -1.000, +0.179, +0.871  ok
P5H_s78     action -0.541, -0.762, +1.000  ok
P5H_s79     action -0.715, -0.407, +1.000  ok
B640x4_s26  action -0.708, -0.425, +1.000  ok
B640x4_s27  action -0.996, -0.791, +1.000  ok
ours + ours                      success    33.1 s  ok
ours + always leads              success    26.9 s  ok
always leads + ours              success    42.2 s  ok
ours + always follows            success    29.5 s  ok
always follows + ours            timeout    45.0 s  ok
only-led + always leads          detach      1.5 s  ok
always follows + always follows  timeout    45.0 s  ok
smoke test: OK
```

The output is the same on this branch and merged with `origin/main` (`c83e739`). **Commit needed:** any commit of this branch that contains this file. `origin/main` alone has no
`rolecarry` package, but its adapter `src/who_leads/probes/rolecarry_adapter.py` (`RoleCarryFocalPolicy`) also loads these files; over one
carry per model its actions were identical to ours. It takes the views of the end it plays through `act_view(view)`.

## 4. Differences between our environment and `origin/main`

Our simulator is `origin/main` as of commit `330f60a`; we never changed it. `main` moved on afterwards:

| | Ours (training, all results) | `origin/main` (`c83e739`) |
|---|---|---|
| Speed that decides touch or collision | after the contact was solved, either direction | before it, approaching only: **stricter** |
| Break that still counts as one contact | 0.10 s | 0.03 s |
| Speed check when a contact resumes | no | yes |
| Scenes | – | exact route check: for the same key, 0 or 1 of 48 scenes per task differ (tasks T1, T4, T8; keys 1 and 42) |
| Robots, bar, wrist limits, actions, observations, noise, success rule, time limit | same | same |
| `pyproject.toml` | extra `rolecarry` (torch, scipy) | not there: **keep ours when merging** |

What it does to our policies (development rooms, the same games in both; `assets/main_env_check.csv`):

| | Leads | Follows | Leader changes twice | Collisions, mean of the four partner scripts |
|---|--:|--:|--:|--:|
| Final policy, 4 seeds: ours → `main` | 70 → 70% | 67 → 67% | 42 → 38% | 16 → 22% |
| Only ever led, seed 27 | 49 → 49% | 0 → 0% | 6 → 6% | 4 → 6% |
| Only follows (script) | 0 → 0% | 67 → 66% | 0 → 0% | 18 → 22% |

So the roles survive, but **collisions are counted more often on `main`**. Never put an arena number next to a number from `CONTEXT.md`.
Unmerged work on other branches was not compared.

## 5. Scripted partners we suggest

| Partner | In one line | Code |
|---|---|---|
| always leads (`geo`) | drives the shortest way, never yields | `who_leads.rolecarry.agents.RouteAgent()` |
| always follows (`comply`) | goes with the bar, has no wish | `who_leads.rolecarry.agents.ComplianceAgent()` |
| leads, gives way a little (`stubborn`) | 80% speed, small following share | `RouteAgent(speed=0.8, follow=0.35)` |
| passive | wants to stand still, lets itself be pulled | row `follower` of the exam |
| insists on the longer way | leads, passes every obstacle on the longer side | row `detour_strong` |
| changes role | passive → insists → passive, and the reverse | rows `F>L>F`, `L>F>L` |

The first three have the same `reset(scene)` / `act(view)` interface as our policy. The others are `EvalRolePartner`
(`src/who_leads/rolecarry/partners.py`) and need the route map, so use them through the exam. All scripts may read the map; no policy may.
In the code, row names describe **the partner**: row `follower` tests whether the *policy* leads.

## 6. Scenes we have used

| Set | Used for |
|---|---|
| key 0 | **sealed, the team's official test. We never ran it; please do not either without a team decision** |
| key 1 | development |
| keys 2, 3, 4 | one read each, spent (4 = our final test) |
| keys 7, 42 | used by the cross-play test with our models (not by us; we only compared the scenes of 42) |
| scene seeds 0-511, tasks T1, T4, T8, layout `eval` | training |
| scene seeds 1001, 1002, 1003 | demo maps, smoke test |

Any other key is unused by this line, for example 11. Check the other lines' lists too. The Maze task: never used by us.

## 7. Our exam for any policy

```bash
uv run --extra rolecarry python docs/poster_context/rolecarry/exam.py \
    --agent ours=docs/poster_context/rolecarry/models/P5H_s79.pt \
    --agent theirs=my_package.my_module:make_agent \
    --key 1 --workers 8 --out exam_out
```

`make_agent()` returns an object with `reset(scene)` and `act(view) -> (vx, vy, turn)`. Policies that use the environment's reference observation
can build it from the view with `who_leads.envs.tidycarry.obs.observe`. Six partner scripts, 16 scenes per task, both ends: 576 carries per agent, about
2.3 CPU seconds each, plus a few minutes to pick the scenes. `--n 2 --rows follower detour_strong` gives a quick try. It writes `episodes.jsonl` and `scores.json`:
*leads*, *follows*, the weaker of the two, *leader changes twice*, success per partner script, torn bars without contact, collisions, timeouts.

Checked: 48 of 48 carries of `P5H_s79` give the outcome and time of our own record, also when a script is loaded through the `module:factory` way it runs as built in.
Not checked: a teammate's policy. The final numbers of `CONTEXT.md` use 48 scenes per task (`--n 48`) and four seeds.

## 8. The cross-play harness

It is Mario's (`experiments/cross_team/` and `experiments/tidycarry_il/eval_lucas_ryan.py` on `feat/cross-team-ablations`), so item 22 is for him. For our part: its table
`RYAN_MODELS` maps a name to a file; point it at `docs/poster_context/rolecarry/models/<name>.pt`. It still lists earlier versions of ours, **not `P5H`**.
Only the loader was checked with these files, not a full run of the harness.

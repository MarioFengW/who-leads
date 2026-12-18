# Start here

One page that says where everything is. If you are lost, read only this.

## The goal, in one sentence

Two robots carry a bar without talking; **the one who knows where to go should lead, and the other
should feel it through the bar and follow**, even with a partner it never met.

## The ladder (every idea has one place on it; we climb one rung at a time)

| Rung | Question | Ideas used here | Status (Dec 18, 12:15) |
|---|---|---|---|
| 0 | Can the robot body carry at all? | plain brain, copy of itself | done: open floor 55-64/64; T1 42-50/64 with warm start + "stack" recipe ([`night1/FINDINGS.md`](night1/FINDINGS.md)) |
| 1 | Can strangers carry together? | practise with many partners, symmetry, goal-line view | first answer: strangers 0-2/64; pool practice ~3x with never-met partners (38% vs 13%); on T1 strangers fail when side habits differ |
| 2 | **Adaptive**: lead or follow by feel (your intent model) | memory (Reader), partner personalities, guess head (optional) | not started |
| 3 | Knowledge decides who leads | secret spot (waypoint) | not started |
| 4 | Works with a human | keyboard partner | demo |

## Your intent model, in five lines

1. **Adaptive, not fixed roles.** One brain that leads when it knows and follows when it does not.
   Nobody is told "you lead". Who leads is measured from behaviour.
2. **Memory (the Reader)** so it can feel "my partner has pulled left for a second" vs a bump.
3. **Secret knowledge (the waypoint)**: sometimes one robot privately knows a spot to pass through.
4. **Firmness lives only in practice partners** (easy-going, firm, firm-but-wrong, mind-changer).
   The robot is never told its own or its partner's firmness.
5. **Test**: a robot that knows + a stranger that does not: does the bar go through the spot?

## Decisions so far (newest first)

| Date | Decision |
|---|---|
| Dec 18 | **Spec v3** agreed with Ryan and implemented (`docs/unified-env-spec.md`, commit `b4841c2`): 65 N servo cap, soft yaw wrist 0.5 N·m/rad with a 120° arm limit, collision = contact at >= 0.15 m/s or > 1 s (touches recorded), wrist-force noise 0.5 N, obstacle list within 4 m, eval start/goal zones (>= 6 m) with a route check. All robots before v3 must be retrained (they collapse under noise and R); `--rules train --scenes historical` reruns them on the old robot and the old test scenes. |
| Dec 18 | Night 1 (autonomous, ~80 runs, ideas with Codex): warm start from the open-floor robot + long training solves T1 (42-50/64); best recipe "stack" = entropy 0.003 + in-the-way ramp + punishment ramp + bump 0.05. Strangers fail on side habits; pool practice helps. |
| Dec 18 | Batch 1 launched 03:45 (12 runs, ~1 h): 6 baseline seeds `TC_self_s1-s6` (T1 70% + short 30%, all fixes) + one-change variants: no post, gradual difficulty, bump 0.5, strain on, slow-turn wrist, longer lookahead. Up to 3-4 runs per host under the 32-core cap; no 5-minute launch spacing. |
| Dec 18 | Fixes for every run: goal bonus only when stopped (+0.05/step; paying it while moving taught circling); always mix in short trips; keep the best checkpoint, not the last. Research choices are tested one change at a time, then removed one at a time. |
| Dec 18 | Bump cost raised to 0.2 per step (about -5 per second of touching). |
| Dec 18 | Pull-strain cost exists but is **off**: a firm pull is how a robot tells its partner where to go. If used, it starts at 80% of the grip limit. |
| Dec 18 | Wrist: swivel (option c) is the default. Bumps are counted, not trip-ending. Maze set aside. |
| Dec 17 | Intent model = Read-and-Insist, no leading dial; partner known only through the bar; firmness only in practice partners; private waypoint instead of roles; no hand-wired "slow lead, fast yield". |

## Parked ideas (not now, do not forget)

- **Small cost for standing still** away from the goal (proposal: -0.01 per step when the bar moves
  slower than 0.05 m/s outside the goal circle). Parked by you on Dec 18.
- Pull-strain cost (see above), if robots keep losing their grip.
- Maze; T4 / T8 after T1 works.
- A "guess where my partner wants to go" head, only if memory alone does not hold it.
- Keyboard human partner for the Dec 28 demo.

## Where things are

| You want | Look at |
|---|---|
| **Orchestrator state: what runs where, how to launch, traps** | [`HANDOFF.md`](HANDOFF.md) |
| Latest results (Night 1) | [`night1/FINDINGS.md`](night1/FINDINGS.md) |
| All your ideas (alive, parked, dead) and the partner personalities | [`IDEAS.md`](IDEAS.md) |
| What is running now, and what is planned | Dashboard: http://127.0.0.1:4181/ |
| The plan of runs (stages 0-2) | [`RUN-PLAN.md`](RUN-PLAN.md) |
| Everything we learned from earlier runs, with links to every run | [`RESEARCH-HANDOFF.md`](RESEARCH-HANDOFF.md) |
| The shared simulator: rules and numbers | [`../unified-env-spec.md`](../unified-env-spec.md), [`IMPLEMENTATION.md`](IMPLEMENTATION.md), [`EVIDENCE.md`](EVIDENCE.md) |
| Your original direction and intent-model notes (Dec 17) | branch `crasni/carry3d-postfloor`: `docs/carry3d/DIRECTION.md`, `docs/carry3d/findings/read-and-insist-brain.md`, `docs/carry3d/findings/IDEAS.md` |
| Every run ever launched (one line each) | branch `crasni/carry3d-postfloor`: `docs/carry3d/runs/ledger.jsonl` (the dashboard reads it) |
| Traps we fell into before | branch `crasni/carry3d-postfloor`: `docs/carry3d/LESSONS.md` |

Keep this page short: when a decision or idea comes up, add one row above.

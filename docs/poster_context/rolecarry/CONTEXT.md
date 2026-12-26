# rolecarry: a robot that works out who is leading

Owner: Ryan (`uuuu9923`). Branch `uuuu9923/zsc-carry`. State: Dec 26, 2026, final policy chosen.
Numbers and sources: `numbers.json`. Full record: `docs/rolecarry/` and `results/rolecarry/diag/SUMMARY.md`.

Two kinds of numbers appear here. **Final** ones come from the single test on unseen rooms (75,040 games, run once,
pass rules written before). **Development** ones come from the rooms we worked with; use them for the story, never as the
final result.

## 1. One sentence

> Two robots carry one bar and cannot talk. Our policy feels through the bar whether its partner is leading, takes the
> other role, and changes again when the partner does.

## 2. Problem

- If both insist, the bar is torn out of a hand. If both wait, nothing moves.
- Nobody is told who leads, and a person changes their mind on the way.
- A robot that always leads drops the bar as soon as the partner wants something else. One that always follows never arrives
  when the partner stops. Each looks fine with the right partner.

**Setting.** MuJoCo, a 14 x 10 m room, two mobile robots, a 1.8 m bar, 1, 4 or 8 obstacles, 45 s. A wrist lets go above
22 N. The policy gets its own pose, its own wrist force, the bar, the goal and nearby obstacles. It never gets the
partner's role, commands or intent, nor a planned route.

## 3. The story: how we got there

This is the part to show. Six turning points; 1, 3 and 4 carry the most if space is short.

**1. One partner type per failure did not work.** (2D prototype, Dec 12-17)
Robots trained together succeeded 100% with each other and 40% with strangers. We then added a new kind of training partner
for every failure, and the next failure appeared elsewhere: the policy had learned "a small force means no authority",
because every training partner pushed hard. *Change:* describe partners on a map (who decides the way, who does the work),
train on the whole map and switch roles during a carry.

**2. In 3D it learned nothing.** (Dec 19)
The first 3D training succeeded 0% of the time, although a script managed 75%. We looked at replays, not only at curves:
it drove at the goal, into obstacles, or stopped just short. The critic could not see that standing still at the goal pays off.
*Changes, one by one:* start near the goal and work backwards; let the critic see the goal; reward holding still; shrink the
noise; distance rays and a cost for near misses; four times as many rooms per update. Leading a passive partner:
**0 → 9 → 32 → 57 → 75 → 86%** in two days (development). Figure: `fig_stage1_ladder`.

**3. The best leader was useless as a partner, and success rate hid it.** (Dec 20)
That 86% policy lost the bar in 96% of the carries in which the partner insisted on another way. Success with one partner type
says nothing about adapting. *Change:* score both jobs, *leads* and *follows*, and count the weaker one. We first checked the
score on scripts whose behaviour we knew. It took three versions until it passed every check.

**4. With varied partners it flipped: now it only followed.** (Dec 20-21)
Leading fell to 1%. Its internal estimate showed that it *could tell* who was leading; it did not act on it, we think because waiting was
cheap. *Change:* a small penalty for not leading while nobody leads, and four times the data. Either alone gave little, both
together gave a policy that does both (development, *leads / follows*): neither 1 / 68%, penalty 24 / 53%, data 8 / 74%,
**both 60 / 71%**. Figure: `fig_stage2_path`.

**5. Some failures were ours, not the policy's.** (Dec 21-22)
The bar often broke within a second of a role change. Replays showed that our scripted partner stopped dead in one step,
which no person does. We made its role changes smooth, in training and in the test. We also tested whether the policy really
uses what it feels: while the partner pushed, we fed it the force and motion of a passive partner, and it mostly stopped
yielding (section 5).

**6. Three bets, written down first, all missed.** (Dec 22-24)
For the last weaknesses we registered one change and one target each before training. All three missed, one by 0.008. We did not
move the targets. In the final test on unseen rooms (Dec 25) the last version did beat its predecessor under the rules
registered for that test, so it became the final policy.

**The effort in numbers:** 103 training runs in 3D, 6.3 billion decisions (about 24 years of simulated carrying), Dec 19-26,
on shared university machines, after a week in 2D.

## 4. Method, ready to draw

```text
own pose, wrist force (now + 10 past values), bar, goal, 16 distance rays
        -> policy network (2 layers of 256) -> own velocity (forward, sideways, turn), every 0.12 s
                         \-> read-out "is my partner leading?" (display and training signal; steers nothing)

training only: partner scripts, critic that sees partner and route, reward
```

- PPO, 640 rooms in parallel, 120 million decisions, then 40 million more with the last-metre reward.
- Training partners: 50% lead (firm, gentle or tapping), 35% passive (half of them take over later), 15% hesitate; most
  change role during a carry.
- Reward in words: get closer to the goal; hold still there; do not tear the bar, hit things or skim past them; **do not push
  against a partner who leads (free for the first second); do not idle when nobody leads.** The last two are the idea.

**Ablation** (development rooms, 96 games per seed and column; higher is better in all three)

| Varied partners | Penalty for idling | 4x rooms and steps | Smooth role changes | Last-metre pay | Leads ↑ | Follows ↑ | Leader changes twice ↑ | Seeds |
|:-:|:-:|:-:|:-:|:-:|--:|--:|--:|--:|
| – | – | ✓ | – | – | 49% | 0% | 6% | 1 |
| ✓ | – | – | – | – | 1% | 68% | 2% | 2 |
| ✓ | ✓ | – | – | – | 24% | 53% | 12% | 4 |
| ✓ | – | ✓ | – | – | 8% | **74%** | 3% | 2 |
| ✓ | ✓ | ✓ | – | – | 60% | 71% | 34% | 4 |
| ✓ | ✓ | ✓ | ✓ | – | 64% | 70% | 38% | 4 |
| ✓ | ✓ | ✓ | ✓ | ✓ (and 40M more steps) | **70%** | 67% | **42%** | 4 |

40M more steps *without* the last-metre pay gives 63 / 67 / 42%, so the last row must not be read as the effect of that pay. The
smooth-role-change row is not clearly better than the one above it either. The large, clear steps are the first five rows.

## 5. Results (final test, unseen rooms)

| | Leads ↑ | Follows ↑ | Leader changes twice ↑ |
|---|--:|--:|--:|
| **Our policy** (4 seeds) | **70%** | **75%** | **43%** [37, 50] |
| Only ever led (2 seeds) | 47% | 3% | 9% |
| Only follows (script) | 0% | 71% | 0% |

- *Leads* = reaches the goal, mean of two cases: the partner is passive throughout; the partner leads and then quits. *Follows* =
  takes the longer way the partner insists on. *Leader changes twice* = partner waits, insists on the longer way, waits again.
- **Be fair to the specialist:** with a partner who is passive throughout, the policy that only ever led is better (87% against
  our 82%). Its 47% comes from collapsing to 7% when the partner leads first.
- **It feels the change:** it yields 1.3 s after a push and leads again 1.8 s after a release.
- **It grades its answer:** in 4 s the bar moves the partner's way by 2 cm for one tap, 13 cm for repeated taps, 75 cm for a held key.
- **It reacts to what it feels:** it yields in 94% of pushes. In those same games, fed the force and motion of a passive partner, it
  still yields in 14%. That is no more than the 21% measured with a passive partner, where nobody pushes.
- By room: 75% with 1 obstacle, 61% with 4, 47% with 8 (success over the three rows in which it has to finish).

## 6. What still fails

- Our aim was to lose the bar without any contact in at most 3% of ordinary games. It is 3.5%: **missed**.
- A partner who only turns the bar tears it loose in 39% of games, one who walks in curves in 23%. Neither was in training.
- Pressed straight away from the goal in the first second, it loses the bar in about a third of games.
- It creeps in the last metre when the goal lies to its side: many failures are timeouts close to the goal.
- With a teammate's policy it had not met: 92 / 45 / 6% with 1 / 4 / 8 obstacles. Earlier versions of ours, and the teammate's
  was trained with one obstacle only.
- Simulation only. The physics is a moving base with a springy wrist; **the arms are drawn, not simulated**. No study with people yet.

## 7. May say / may not say

| May say | May not say |
|---|---|
| One policy both leads and follows, in rooms it has never seen | It is better than a specialist at every job |
| It adapts through what it feels in the bar: force *and* motion | It adapts through wrist force alone (tested, not supported) |
| The final version finishes more often than the one before (61% against 54%, with no more collisions or lost bars) | ... *because of* the last-metre pay (it missed that test) |
| 43% when the leader changes twice, against 9% and 0% | Solved, robust, human-level |
| Tested with scripted partners and with a teammate's policy | People prefer it; it works with people; it works on real robots |
| The demo uses the training run that dropped least (seed 79); the numbers are means of four | The numbers describe the demo policy |

## 8. Demo: "Take the other end"

The visitor drives the blue robot with the keyboard, our policy drives the orange one. The screen shows the 3D room, a map, the
policy's estimate of who is leading, and the wrist force.

**A 90-second script**
1. *"Don't touch anything."* The policy leads. The estimate stays low.
2. *"Now go the other way round that block, and keep the key down."* It resists briefly, then comes along; the estimate jumps.
3. *"Let go."* About two seconds later it leads again.
4. *"Tap once. Now hold."* A hint moves it little, a command a lot.
5. For comparison press `P` until **`comply (always follows)`** and let go: nothing happens. Then **`geo (always leads)`** and insist:
   the bar tears. This is the whole poster in 20 seconds.

**Start** (laptop, from the repo root; Linux or WSL2, needs `python3-tk`)

```bash
uv sync --extra rolecarry
uv run --extra rolecarry python scripts/rolecarry/demo3d_app_v2.py
```

Keys: WASD or arrows move, J / L turn, Space brake, Tab other end, N next map, P next partner, M place obstacles, C camera, V robot
look, K save replay, R restart.

**Safe settings.** Map `T4 1001` (one clear left / right choice; the one-game figure uses it). Checked there on Dec 26 with scripted
keys (nothing, or up / down from 5 to 11 s; both ends): our policy finished 6 of 6 in 24-37 s, `comply` 0 of 6, and `geo` lost the bar in
4 of 4 pushes. With scripted players the demo policy
finished 29 of 36 tries on the nine built-in maps; its failures were all on `T4 1002`, `T8 1002` and `T8 1003`, so skip those.
Avoid holding J / L for long and pressing straight backwards at the start (section 6). If a visitor finds these, say so: it is an
honest limit and a good conversation.

**Before the session:** v2 has only been tested on the server, **not yet on the laptop**. Try it there. Fallback: v1,
`scripts/rolecarry/demo3d_app.py`, which has run on the laptop. Record a screen video in case both fail.

## 9. Assets (`assets/`)

| File | Shows | Use |
|---|---|---|
| `hero.jpg` (3200 x 2110) | the two robots and the bar; blue = partner, orange = our policy | title picture |
| `one_game_trace.csv`, `one_game_scene.json` | one real game of the demo policy on `T4 1001`: a scripted partner pushes from 5 to 11 s, then lets go; success at 33 s | centre figure: path on the map coloured by who leads, and the policy's estimate below it |
| `fig_stage2_path` (png, svg) | from one role to both | main figure of the process panel |
| `fig_stage1_ladder` (png, svg) | from 0 to 86% at leading | process panel, small |
| `replays/1_...`, `2_...` | early failures: bar torn after 2 s; driving into an obstacle | "what went wrong" pictures |
| `replays/3a_...`, `3b_...` | same room, two versions: one yields too late and loses the bar, one yields in time (and then runs out of time 0.9 m from the goal) | the cost of half a second |
| `replays/4_...` | the leader changes twice, success | project page |

**The replays use the opposite colours** (blue = our policy, orange = partner) and an older version of the policy. Redraw them or
recolour them before printing. The figures are evidence plots; redraw them for A0. `make_assets.py` draws them from `numbers.json`.

## 10. Links to the other lines

- **Cross-play** (Mario's test, with Lucas's policies): two adaptive policies from different people, never trained together, finish 92% of
  carries with one obstacle. With our policy that only ever led in place of the adaptive one: 15 to 68%. Adapting is what makes strangers
  compatible. Numbers and limits: `numbers.json`, `cross_play`.
- **The shared question** in the repo's README, *nobody yields / both yield*, is our turning points 3 and 4: the policy that never
  yields and the one that always waits.
- Each line has its own success rule; do not compare rates across lines.

## 11. Questions to expect

- *Why not simply always follow the person?* Then nothing happens when they stop: 0% in our test.
- *How does it know?* It keeps about a second of its own wrist force and compares motion with its own command; it was trained with partners in every role.
- *Is it cheating with the partner's intent?* No. Partner labels are used in training only (critic, reward, read-out target).
- *Why only 43%?* The time limit is 45 s and the partner's detour uses much of it. A privileged script that is told the partner's role
  reaches 11% on this row in the development rooms (it is a simple script, not an upper bound).
- *Would it work on a real robot?* Not tested. Sensor noise is simulated; the arms are not.

## 12. Still open

Full names, student IDs, group number, the page behind the QR code, and results of the blind test with people (planned, no player so far).

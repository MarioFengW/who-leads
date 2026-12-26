# rolecarry: a robot that works out who is leading

Owner: Ryan (`uuuu9923`). Branch `uuuu9923/zsc-carry`. State: Dec 26, 2026, final policy chosen, no more training planned.
Every number is in `numbers.json` with its source and conditions. Models, exam and arena: `ARENA.md`.
All numbers come from the shared TidyCarry world, except those marked **2D** (an earlier prototype, another task).

Two kinds of numbers. **Final**: the single test on unseen rooms (75,040 games, run once, pass rules written before).
**Development**: the rooms we worked with; for the story and the ablation only, never as the final result.

**If space is short, keep these five.** They are what this line adds, and they are easy to lose or to misread:

1. Success rate hid the real problem; we scored *leads* and *follows* apart and counted the weaker one (sections 7, 12.3).
2. Varied partners alone did **not** fix it: the policy flipped from only leading to only following (sections 6, 8, 12.4).
3. It could tell who was leading long before it acted on it. The cure was a reason to act, plus more data (12.4).
4. It really reacts to what it feels: feed it a passive partner's force and motion and it stops yielding (section 5).
5. One policy changes role twice in a carry: 43%, against 9% and 0% for one-role agents (section 5).

## 1. One sentence, and the problem

> Two robots carry one bar and cannot talk. Our policy feels through the bar whether its partner is leading, takes the
> other role, and changes again when the partner does.

If both insist, the bar is torn out of a hand. If both wait, nothing moves. Nobody is told who leads, and a person changes
their mind on the way. A robot that always leads loses the bar as soon as the partner wants something else; one that always
follows never arrives when the partner stops. Each looks fine with the right partner.

## 2. Setup

| | |
|---|---|
| World | TidyCarry (the team's shared MuJoCo world), room 14 x 10 m, 1, 4 or 8 obstacles (tasks T1, T4, T8) |
| Robots, object | two mobile robots, one 1.8 m bar; a wrist lets go above 22 N or 3.8 N·m held for 20 ms |
| The policy observes | its own pose and speed, its own wrist force and torque (with noise) and about 1 s of their history, the bar's pose and motion, the goal, obstacles within 4 m |
| Hidden from it | the partner's position, force, commands, role and plan; any route or subgoal. No messages, no role is assigned |
| Actions | its own velocity: forward, sideways, turn; a new one every 0.12 s; at most 0.5 m/s |
| Success | bar centre within 0.25 m of the goal and slower than 0.05 m/s for 2 s, within 45 s |
| Failure | bar torn loose or dropped; collision (contact at 0.15 m/s or more, or longer than 1 s); timeout |

The arms are drawn, not simulated: physically each robot is a moving base with a springy wrist.

## 3. Method, ready to draw

```text
own pose, wrist force (now and the last second), bar, goal, 16 distance rays
        -> policy network (2 layers of 256) -> own velocity, every 0.12 s
                         \-> read-out "is my partner leading?" (display and training signal; steers nothing)

training only: scripted partners, a critic that sees partner and route, the reward
```

- PPO, trained from scratch, no demonstrations. 640 rooms in parallel, 120 million decisions, then 40 million more with extra pay
  for the last metre. 4 training seeds.
- **Partners:** 50% lead (firm, gentle or tapping), 35% passive (half of them take over later), 15% hesitate; most change
  role during a carry, smoothly.
- **Reward in words:** get closer to the goal; hold still there; do not tear the bar, hit things or skim past them; **do not push
  against a partner who leads (free for the first second); do not idle when nobody leads.** The last two are the idea.
- **No cheating:** partner role and route are used by the critic, the reward and the read-out's target, never by the policy.

## 4. Final policy

**`P5H`**, training seeds 72, 73, 78, 79, checkpoint `final.pt` (the end of the run; no choice among checkpoints). **Demo: seed 79**, chosen
because it loses the bar least; results are always the mean of the four seeds. Baseline **`B640x4`** (seeds 26, 27): trained only
with a passive partner, so it *only ever led*. Copies of all six in `models/` (0.45 MB each).

## 5. Results (final, unseen rooms)

| | Leads ↑ | Follows ↑ | Leader changes twice ↑ |
|---|--:|--:|--:|
| **Our policy** (4 seeds) | **70%** (64-72) | **75%** (71-77) | **43%** (40-50), 95% interval [37, 50] |
| Only ever led (2 seeds) | 47% | 3% | 9% |
| Only follows (script) | 0% | 71% | 0% |

In brackets: lowest and highest seed. 288 games per seed and partner script (48 rooms for each number of obstacles, both ends of the bar).

- *Leads* = reaches the goal, mean of two cases: the partner is passive throughout; the partner leads and then quits. *Follows* =
  passes every obstacle on the longer side the partner insists on. *Leader changes twice* = the partner waits, insists on the
  longer way, waits again, and the pair must still arrive in time.
- In the same room it both leads and follows in 62% of the pairs of games.

**Supporting evidence. These are not headline numbers, but do not drop them: they show *why* it works.**

- **It reacts to what it feels.** It yields in 94% of pushes. In those same games, fed the force and motion of a passive partner, it
  still yields in 14%, no more than the 21% measured when nobody pushes. (14% is a share of the games in which it normally yields.)
- **It grades its answer.** In 4 s the bar moves the partner's way by 2 cm for one tap, 13 cm for repeated taps, 75 cm for a held key.
- **It feels the change.** It yields 1.3 s after a push and leads again 1.8 s after a release.
- **Be fair to the specialist:** with a partner who is passive throughout, the policy that only ever led is better (87% against our 82%).
  Its 47% comes from collapsing to 7% when the partner leads first.
- By room: 75% with 1 obstacle, 61% with 4, 47% with 8 (over the three partner scripts in which the policy has to finish).

## 6. Ablation (development rooms, 96 games per seed and column)

| Varied partners | Penalty for idling | 4x rooms and steps | Smooth role changes | Last-metre pay | Leads ↑ | Follows ↑ | Leader changes twice ↑ | Seeds |
|:-:|:-:|:-:|:-:|:-:|--:|--:|--:|--:|
| – | – | ✓ | – | – | 49% | 0% | 6% | 1 |
| ✓ | – | – | – | – | 1% | 68% | 2% | 2 |
| ✓ | ✓ | – | – | – | 24% | 53% | 12% | 4 |
| ✓ | – | ✓ | – | – | 8% | **74%** | 3% | 2 |
| ✓ | ✓ | ✓ | – | – | 60% | 71% | 34% | 4 |
| ✓ | ✓ | ✓ | ✓ | – | 64% | 70% | 38% | 4 |
| ✓ | ✓ | ✓ | ✓ | ✓ (and 40M more steps) | **70%** | 67% | **42%** | 4 |

40M more steps *without* the last-metre pay give 63 / 67 / 42%, so the last row is not the effect of that pay. The
smooth-role-change row is not clearly better than the one above it. The large, clear steps are the first five rows.

**Tried and dropped** (development rooms; details in `numbers.json`): 640 rooms without more steps (leads 27% against 75%); a strong price for
coming near obstacles (it stops instead: 46% timeouts against 12%); starting from the best leader (keeps the bar with an insisting partner in 66%
against 91%); partners that never rescue a waiting policy (no effect); a price for wrist force above 14 N (keeps the bar better, 96% against 90%, but
the weaker of leads and follows falls from 64% to 57%); partners that turn the bar (no cure).

## 7. How we evaluated

- **We measured the measuring stick first.** Before scoring any policy we ran the score on scripts whose behaviour we knew: always leads
  44 / 2%, always follows 0 / 67%, a script *told* the partner's role 61 / 69% (*leads / follows*, development). The score took three
  versions until it passed every such check.
- **Partners:** scripts that lead, stay passive, insist, tap or change role. In the headline table they are the *same families* as in training, in
  rooms the policy has never seen. **Never met in training:** key-press players (sensing test, taps), three held-out styles (late corrector, curve
  walker, turner), and a teammate's policies.
- **Fixed before the runs:** partners, rooms, scores, pass limits and the rule for choosing the final policy. Rooms were numbered in sets; a set was used once
  and then retired. The final set was read once.
- **Unit behind the spread:** 95% intervals resample rooms and training seeds together (4,000 draws). Games in one room are not independent.

## 8. The shared claim: "one fixed kind of partner fails; varied partners fix much of it"

| | Trained with one kind (always passive) | Trained with varied partners |
|---|--:|--:|
| Leads / follows / leader changes twice (final) | 47 / 3 / 9% | 70 / 75 / 43% |
| With a teammate's adaptive policy, 1 obstacle, two such policies | 15%, 68% | 91-94% |

**Against it, and this must be on the poster in some form: variety alone was not enough.** With varied partners and nothing else the policy
flipped from only leading to only following: 1 / 68% (*leads / follows*), and 8 / 74% with four times the data. It took a penalty for idling
while nobody leads *and* the data. Also: in 2D, partners that varied in everything but always pushed hard left the policy deaf to a gentle one
(it followed 5% and 1% of slow taps); the specialist stays better with its own partner (87 against 82%); new styles still tear the bar loose (section 10).

**Wording the data supports:** *"Varied partners teach it to notice who leads. It also needs a reason to act on it."*
The two policies of the table differ in more than partners (penalties, smooth changes, 40M more steps); the clean steps are in section 6.

## 9. What we can say about "who leads"

- **Unequal information is the setting.** Each robot knows its own intention and not the other's; the partner's side of an obstacle is never told.
- **The role is read from force and motion together.** Motion counts at least as much as force.
- **Reading is not the hard part, acting is** (12.4). Two that never yield: 0 of 16 in 2D. Two that only follow: nobody starts (timeout).
- **Taking the lead** works after a partner quits (58%); **giving it** after a partner takes over (76% still arrive).
- **2D, unequal information as a cure:** a follower that is *not told the goal*, trained on its own, succeeds with new leaders in 94-99%; trained
  together with its leader, in 31%: they had grown a private habit.
- **Not supported:** that hidden information *causes* the roles in 3D (never varied there); that the policy signals on purpose or negotiates; that wrist force
  alone is enough; that its choice of when to yield is what people want.

## 10. What still fails

- Our aim was to lose the bar without any contact in at most 3% of ordinary games. It is 3.5%: **missed**. Collisions: 16.5%.
- A partner who only turns the bar tears it loose in 39% of games, one who walks in curves in 23%. Neither was in training.
- Pressed straight away from the goal in the first second, it loses the bar in about a third of games (25-32%).
- **It creeps in the last metre when the goal lies to its side:** it ends stuck in 52-59% of those approaches, 11% when the goal lies behind it.
- A slow, insisting leader: 14% arrive in time (the time limit is short for this).
- With a teammate's policy: 92 / 45 / 6% with 1 / 4 / 8 obstacles. These are earlier versions of ours, and the teammate's was trained with one
  obstacle only. Two of our own seeds reach 93 / 74-75 / 41-45% in the same rooms.
- Simulation only. No study with people yet.

## 11. May say / may not say

| May say | May not say |
|---|---|
| One policy both leads and follows, in rooms it has never seen | It is better than a specialist at every job |
| Tested with scripts, with three new scripted styles, and with a teammate's policies | The headline table shows new *kinds* of partner (new rooms, same families) |
| It adapts through what it feels in the bar: force *and* motion | It adapts through wrist force alone (tested, not supported) |
| Varied partners were necessary | Varied partners were sufficient |
| The final version finishes more often than the one before (61% against 54%, with no more collisions or lost bars) | ... *because of* the last-metre pay (it missed that test) |
| 43% when the leader changes twice, against 9% and 0% | Solved, robust, human-level |
| The demo uses the training run that dropped least (seed 79); the numbers are means of four | The numbers describe the demo policy; people prefer it; it works on real robots |

## 12. The story: how we got there

Six turning points as *saw / thought / changed / result*; 1, 3 and 4 carry the most if space is short.

**1. One partner type per failure did not work.** (2D, Dec 12-17) *Saw:* robots trained together succeeded 100% with each other and 40% with strangers.
We added a new kind of training partner for every failure, and the next failure appeared elsewhere. *Thought:* the policy had learned "a small
force means no authority", because every training partner pushed hard. *Changed:* describe partners on a map (who decides the way, who does the work), train on
the whole map and switch roles during a carry. *Result:* the plan for 3D.

**2. In 3D it learned nothing.** (Dec 19) *Saw:* 0% success, although a script managed 75%. Replays showed it driving at the goal, into obstacles, or stopping
just short. *Thought:* it never met the end of the task, and the critic could not see that standing still at the goal pays off. *Changed, one by one:* start near the
goal and work backwards; let the critic see the goal; reward holding still; shrink the noise; distance rays and a cost for near misses; four times as many rooms per
update. *Result,* leading a passive partner: **0 → 9 → 32 → 57 → 75 → 86%** in two days (development). Figure: `fig_stage1_ladder`.

**3. The best leader was useless as a partner, and success rate hid it.** (Dec 20) *Saw:* that 86% policy lost the bar in 96% of the carries in which the partner
insisted on another way. *Thought:* success with one partner type says nothing about adapting. *Changed:* score *leads* and *follows* apart, count the weaker one, and
check the score on scripts first (section 7). *Result:* a score on which that policy gets 0.

**4. With varied partners it flipped: now it only followed.** (Dec 20-21) *Saw:* leading fell to 1%. *Thought:* we looked inside. Its read-out told leaders from others
(AUC 0.80; 0.5 is chance), so it *knew*, but with a passive partner it pushed at 27% of full speed where the leader policy used 63%. We think waiting was simply cheap.
*Changed:* a small penalty for not leading while nobody leads, and four times the data. *Result:* either alone gave little, both together did both jobs
(*leads / follows*): neither 1 / 68%, penalty 24 / 53%, data 8 / 74%, **both 60 / 71%**. Figure: `fig_stage2_path`.

**5. Some failures were ours, not the policy's.** (Dec 21-22) *Saw:* the bar often broke within a second of a role change. *Thought:* replays showed that our scripted
partner stopped dead in one step, which no person does. *Changed:* smooth role changes, in training and in the test, and a test of whether the policy uses what it
feels (section 5). *Result:* those breaks became rare, and we knew that it adapts by feeling.

**6. Three bets, written down first, all missed.** (Dec 22-24) *Saw:* it lost the bar when pushed away at the start, and crept near the goal. *Thought:* following such a
partner was a losing game in training (54-60% ended in a collision even when it did the right thing). *Changed:* one change and one target per bet, registered before
training. *Result:* all three missed, one by 0.008. We did not move the targets. In the final test (Dec 25) the last version did beat its predecessor under the
rules registered for that test, so it became the final policy.

**What we know about the rest:** when the leader changes twice, most failures are late arrivals: with 90 s instead of 45 s an earlier version went from 38% to 59%.

**The effort in numbers:** 103 training runs in 3D, 6.3 billion decisions (about 24 years of simulated carrying), Dec 19-26, on shared university machines, after a
week in 2D; 75,040 games in the final test and about 310,000 stored development records.

## 13. Assets (`assets/`)

| File | Shows | Data behind it | Use |
|---|---|---|---|
| `hero.jpg` (3200 x 2110) | the two robots and the bar; blue = partner, orange = our policy | – (rendered) | title picture |
| (to draw) one game | path on the map coloured by who leads, the policy's estimate below it; a scripted partner pushes from 5 to 11 s, then lets go; success at 33 s | `one_game_trace.csv`, `one_game_scene.json` | **centre figure** |
| `fig_stage2_path` (png, svg) | from one role to both | `numbers.json`, `journey_stage2` | main figure of the process panel |
| `fig_stage1_ladder` (png, svg) | from 0 to 86% at leading | `numbers.json`, `journey_stage1` | process panel, small |
| (to draw) results | the table of section 5, every seed and partner script | `final_by_seed.csv` | results panel |
| `replays/1_...`, `2_...` | early failures: bar torn after 2 s; driving into an obstacle | – | "what went wrong" pictures |
| `replays/3a_...`, `3b_...` | same room, two versions: one yields too late and loses the bar, one yields in time (and then runs out of time 0.9 m from the goal) | – | the cost of half a second |
| `replays/4_...` | the leader changes twice, success | – | project page |

**The replays use the opposite colours** (blue = our policy, orange = partner) and an older version of the policy. Redraw or recolour them before
printing. The two figures are evidence plots; redraw them for A0. `make_assets.py` draws them from `numbers.json`.

## 14. Demo: "Take the other end"

The visitor drives the blue robot with the keyboard, our policy drives the orange one. The screen shows the 3D room, a map, the
policy's estimate of who is leading, and the wrist force. **A 90-second script:**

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

Keys: WASD or arrows move, J / L turn, Space brake, Tab other end, N next map, P next partner, M place obstacles, C camera, V robot look, K save replay, R restart.

**Safe settings.** Map `T4 1001` (one clear left / right choice; the one-game figure uses it). With scripted keys (nothing, or up / down from 5 to 11 s; both
ends) our policy finished 6 of 6 there in 24-37 s, `comply` 0 of 6, and `geo` lost the bar in 4 of 4 pushes. On the nine built-in maps it finished 29 of 36
tries; the failures were all on `T4 1002`, `T8 1002` and `T8 1003`, so skip those. Avoid holding J / L for long and pressing straight
backwards at the start (section 10). If a visitor finds these, say so: it is an honest limit and a good conversation.

**If it breaks:** R restarts. Fallback: v1, `scripts/rolecarry/demo3d_app.py`, which has run on the laptop. v2 has only been tested on the server, **not yet on
the laptop**: try it there, and record a screen video in case both fail.

**Questions to expect.** *Why not always follow the person?* Then nothing happens when they stop: 0% in our test. *Is it cheating with the partner's intent?* No, labels
are used in training only. *Why only 43%?* The limit is 45 s and the partner's detour uses much of it; a simple script that is told the partner's role reaches
11% on this case (development; not an upper bound). *On a real robot?* Not tested; sensor noise is simulated, the arms are not.

## 15. Still open

- Name as printed: **not known here** (Ryan must give the full name and student ID). Also open for the team: group number, the page behind the QR code.
- Demo v2 on the laptop, and a backup video.
- Blind test with people: planned, no player so far. Nothing on the poster may depend on it.
- **Links to the other lines.** Mario's cross-play test is the evidence of section 8, row 2. The repo README's question, *nobody yields / both yield*, is our turning points 3 and
  4. Each line has its own success rule: never put rates of two lines on one axis.

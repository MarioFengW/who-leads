# Run plan on the shared simulator (proposal, Dec 18, revised)

## The goal

Two robots carry a bar without talking. **Can two robots that never practised together carry it past
obstacles by reading each other's intent through the bar, with whoever knows more taking the lead?**
(`docs/carry3d/DIRECTION.md` on `crasni/carry3d-postfloor`, agreed Dec 17.)

The team's two failure forms, and our answer to each:

1. **Nobody gives way** (both insist) -> practise with partners of varied **firmness**, so the robot
   learns when to insist and when to yield.
2. **A tie nothing breaks** (left or right of a post) -> **mirror symmetry as a fact** plus
   **private knowledge instead of assigned roles**: whoever knows where to go leads, worked out
   silently through the bar. (Assigned leader/follower roles are not in our plan: they do not work
   with strangers or humans. Ryan's VMAS work covers roles.)

## The intent model (Read-and-Insist brain, Option A)

Decisions from Dec 17 that every run below follows:

- **No roles, no "leading level" output.** One brain learns to lead when it knows and follow when it
  does not. Leading is measured from behaviour (heading authority, yield latency), never set.
- **The partner is known only through the bar.** No partner position, speed or state in the input.
- **Firmness exists only in practice partners.** It is never an input to the learner and never
  assigned at test. A practice partner's firmness = how much it cares about its own private target
  (the size of its private bonus) or how hard and long it pushes (scripted partners). The learner's
  own insistence must come from what it knows versus what it feels.
- **No hand-wired "slow to lead, fast to yield".** It is measured (time to take the lead vs time to
  give way against the pushing hand).
- **The Reader**: a memory (one small recurrent layer) over the touch channel: own wrist force and
  torque, own last action, bar motion. Needed because a snapshot cannot tell a 1 s push from a bump.
  *Deviation (Dec 18, first Reader runs V3_RD_*):* `--reader 5` is **not** a recurrent layer. It is
  a fixed memory: the means of the same 18 touch numbers over the last five 0.2 s windows (1 s),
  appended to a plain feed-forward policy. It tests "does 1 s of touch history help", not a learned
  recurrent memory; a recurrent Reader is still open if the window version shows no gain.
- **Knowledge = a private waypoint**: a point one robot privately wants the bar to pass through,
  given as 2 numbers in its goal-line frame plus a yes/no. Per trip, randomly: I have one, my partner
  has one, both (a real disagreement), or nobody.
- **Guess head** (optional, last): where the partner wants the bar to go next, trained in practice
  only; added only if a test shows the Reader does not hold the partner's intent.
- **Symmetric brain + goal-line obstacle view**: approved; needs an exact mirror test.

What the earlier runs say we must respect:
- Strangers often could not carry at all (One-Post: 49% own partner, 17% strangers; 84-89% of
  stranger trips never reached the post). So the base must carry with strangers first.
- Practising with a pool of other robots roughly doubled stranger success (40-49% vs 20-25%), but
  missed 50%.
- Robots from the same random start share habits; strangers must come from starting numbers the
  learner never met.
- The private waypoint failed because its bonus came 300-400 decisions after the side choice
  (credit never reached it), and immediate payment did not fix it either. So before pairing it with
  a partner, a cheap test must show the waypoint changes the holder's own action.

## Stage 0: can the robot body learn the carry? (running)

| Run | What |
|---|---|
| `TC_c_short_s0` | swivel wrist, empty floor, 1-3 m |
| `TC_b_short_s0` | slow-turn wrist, same (control) |
| `TC_c_long_s0` | swivel wrist, empty floor, 3-7 m |
| `TC_c_T1_s0` | swivel wrist, T1 |

These use a plain brain (no memory, both seats one network, self-play). They answer only "can this
body carry". Next: replays of failed long trips, then fix the recipe (for example a short-to-long
trip ramp).

## Stage 1: a base that carries with strangers (Principle 1)

**Status Dec 19** (details: `v3/FINDINGS.md`): T1 self-play is solved (56-64/64). The first
stranger test: self 87%, different families 5.5%, fresh robot with others 0%. Built: exact mirror,
scripted partners, held-out stranger rule (`strangers.json`: test roots s2, s6, s14, s15, s21,
s22). Next: mirror test and scripted-partner test of the current robots, then pool + scripted
training judged only against test roots.

- `TC_self_s1..s6`: plain self-play base, 6 starting numbers (the stranger pool and the baseline).
- `TC_poolbase_s11/s12`: practise with frozen robots from s1-s3 (mirrored), judged only against
  s4-s6 (never met).
- Add the symmetric brain and the goal-line obstacle view once the exact mirror test passes.
- **Test** `EV_tc_strangers`: every pair, both seat orders, 128 fixed T1 scenes; own vs stranger,
  blocked vs clear, where trips fail.
- **Guess**: pool base clearly above plain with never-met strangers. If strangers fail even clear
  trips, basic carrying is the problem and stays the focus.

## Stage 2: the intent model (Principles 2 and the two forms)

Prerequisite `EV_probecal`: recalibrate the pushing hand for the swivel wrist (the bar now pivots
at the wrist, so even a stubborn robot keeps only about half its direction under a 1 N push).

Built one change at a time on the Stage 1 base:

1. `TC_reader`: add the Reader (memory); practice partners = the pool plus scripted pushers of
   varied strength and duration (passive, firm, firm-but-wrong, mind-changer). Compared with
   `TC_noreader` (same partners, no memory). **Test**: does following grow with push length? Does
   it transfer to never-met robots? (Form 1: does varied firmness keep the robot flexible, versus
   the plain base?)
2. `EV_tc_waypoint_cheap`: does a private waypoint change the holder's own action within a few
   seconds (short trips, a passive partner)? Only if yes:
3. `TC_reader_wp`: private waypoints in practice (me / partner / both / nobody), firmness = the
   size of the partner's bonus. **Test** "knowledge decides who leads": informed + uninformed
   stranger pairs: does the bar go through the informed robot's point? Both informed with different
   points: who wins, how long, how often do they crash? (Form 2: does private knowledge break the
   tie without roles?)
4. Guess head only if a probe shows the Reader's memory does not hold the partner's direction.

*Dec 19 decisions (user):* robots trained to read their partner are called **adaptive**; every
earlier robot is **normal**. The guess head is built now rather than after a probe (`--guess-coef`,
`guess.py`; its r2 is logged every update, which doubles as the probe), along with a long Reader
(`--reader-long`, 1 s windows) and mirrored self-play (`--self-mirror`: one seat plays through the
mirror, so the robot meets its own habits flipped). Every adaptive run gets the mirror, the pool
(`--pool-mirror`) and the scripted partners; test-root robots are never in training. At most 2
seeds per arm at a time.

Measures throughout: heading authority and span, yield latency, time to take vs time to give way,
stranger success, clean success, detach, bumps.

## Order and time

| When | What |
|---|---|
| Dec 18 | Stage 0 results, replays; recipe; `EV_probecal` |
| Dec 18-19 | Stage 1 (6 + 2 runs) and the stranger matrix |
| Dec 19-21 | Stage 2 steps 1-2 (Reader; waypoint cheap test) |
| Dec 21 | poster (soft): stranger gap, pool base, first Reader result |
| Dec 22-27 | Stage 2 step 3 with 2+ seeds; demo (replays, 3D view, keyboard partner) |
| Dec 28 | demo |

About 10 cores per run, at most 2 new runs per host, 6 hosts; a 10M run takes about 1 hour.

# Read-and-Insist brain — proposed intent model (Dec 17, 2026; proposal, nothing built)

> Copied from co-carry-lab `docs/findings/read-and-insist-brain.md` @ c68431a (branch dev/doorway-learnability). Mentions of `RESULTS.md`, `IDEAS.md`, `../reviews/`, `sb3_*.py` or run ids refer to co-carry-lab; for results use `../RESULTS.md` here, for run ids `../GLOSSARY.md`.

## Decided by the user, Dec 17 ~00:45 (these override the proposal below wherever they differ)

Trigger: the cross-seed follow test (`../runs/cross-follow/PREREG.md`, ledger `EVcrossfollow`) found that two seeds
of the side-told + symmetric recipe cannot carry the bar together at all (84–89% of trips never pass the post),
so the base must first carry with strangers.

1. **Partner body input stays all zeros**, as now. The partner is known only through the bar.
2. **Guess head = "where my partner wants the bar to go in the next ~1 s"**: a direction (2 numbers, in my
   goal-line frame) plus a sureness in [0, 1]. Works for any number of obstacles. It replaces the
   left / right / undecided head and the partner-firmness head below.
3. **Told side generalises to a "private waypoint"**: a point the robot privately wants the bar to pass through
   (2 numbers + a yes/no flag). Side-told is the one-post special case. The goal-line view generalises to all
   obstacle slots (not only the post).
4. **Firmness is NOT an input to the learning robot and is never assigned at test time.** It exists only inside
   practice partners (a firmness setting drives their reward and behaviour). The learner's own insistence must
   come from what it knows versus what it reads. This removes the "My firmness k" input row and the `k * side_bonus`
   reward for the learner below.
5. **No hand-wired "slow lead, fast yield".** Measure it first (unchanged from below, now a firm rule).
6. **New step 1 of the ladder: the base must carry with strangers.** Train it with a partner pool (frozen other
   seeds, mirrored) and judge it by its pass rate with *other seeds*, not with itself. Self-play scores no longer
   count as evidence that the base works.

**Later decisions (Dec 17 ~02:00) are in `../DIRECTION.md` (Option A, private waypoint definition, sym + goal-line view approved, scene mix, seed-family rule); they override this file too.**

Step 0 of the ladder below is done: the cross-seed follow test ended "too few passes" (see `../RESULTS.md` §5).

**Crux (one sentence):** a robot can tell, from bar forces over the last 1–2 s, *which side* its partner wants and
*how firmly*, and uses that to insist when it knows more and give way when it knows less — with partners it never met.

Sources: `intent-model-structure.md` (belief filter + best response; pools beat partner models; asymmetry
hand-coded in every human-tested system, emergence open), `roles-and-partner-modeling.md`,
`role-arbitration-phri.md`, `human-co-carry.md`, our run ledger.

## Structure: one robot = one brain with three parts (+ one training-only part)

Decision rate 25 Hz (one decision = 2 physics steps = 0.04 s). Today's brain: one MLP 256x256 over the last 4
frames (0.16 s) of 120 numbers + time left; output a twist (vx, vy, turn), 3 numbers.
**0.16 s cannot tell a 1 s push from a bump**, so a persistent-push reading needs memory.

| Part | Built as | Sees | Outputs | Trained by |
|---|---|---|---|---|
| **Reader** (memory) | 1 GRU layer, 64 units, step 0.04 s | Touch channel each step (table below) | Belief: 16 numbers | Task reward + Guess loss |
| **Guess heads** | Two linear layers on the belief | Belief | Partner side: 3 probabilities (left / right / undecided). Partner firmness: 1 number in [0, 1] | Supervised on training-only true labels |
| **Driver** | MLP 256x256 (today's, proven) | Today's 4 frames + facts + belief + guesses + own firmness | Twist (vx, vy, turn), 3 numbers | PPO |
| **Coach** (critic, training only) | MLP 256x256 | Driver's inputs + privileged: both robots' told sides and firmness, partner type | Value | PPO; never used at test |

Mirror symmetry (left = right is a fact) is enforced on the whole brain the way `sb3_symmetric.py` does
(average the brain on o and on mirror(o); the Reader keeps a second memory for the mirrored stream).

## Inputs and their types

| Input | Type / range | New? | Why |
|---|---|---|---|
| Own body, partner body, Bar state | floats (7 + 7 + 9) | existing | basic driving |
| **Force and torque at my grip** | 6 floats | existing; now also fed to the Reader | the touch channel: the partner's intent arrives here |
| **My own last action** | 3 floats | new to the Reader (own info) | so the Reader can subtract its own push from what it feels |
| Goal position + goal-known | 2 floats + yes/no | existing | |
| Walls, 8 obstacle slots | floats | existing | |
| **Post in my goal-line view** (along, lateral (+ = left), radius) | 3 floats | existing (`--post-goal-frame`) | a fact, not an answer; removes the front/back failure |
| **Told side z** | one of {-1, 0, +1} | existing (`--side-told`) | my private knowledge; at the demo the human is the told one |
| **My firmness k** | float in [0, 1], drawn per trip in training; fixed at test (e.g. 0.5; low = "human is boss" mode) | new | how much *I* care about my told side; gives a population of firm/soft partners from one brain, and a demo dial |
| Time left | float in [0, 1] | existing | |

Firmness enters the reward: a robot with told side z and firmness k gets `k * side_bonus` if the pair passes
on side z, on top of the shared team reward (hidden-utility partners, HSP-style). A firm robot pushes for its side;
a soft one mainly wants the team to succeed.

## Training partners (the strongest lever in the literature)

Self-play of the brain with random (told?, z, k) per robot, plus scripted/frozen partners mixed in:
passive (goes along), firm-correct, **firm-but-wrong** (so "always yield" is not the learned rule), soft,
mind-changer (switches side mid-trip), and frozen earlier robots. Held-out partner types for testing.

## Designed vs learned

- **Designed (facts / what to estimate):** symmetry, goal-line view, the Reader's inputs, *what* the Guess heads
  estimate (side, firmness), the partner mix, the private firmness setting.
- **Learned:** how to read forces, when to insist, when to give way, when to take initiative.
- **Not designed:** no role states, no switching thresholds, no "slow take / fast yield" rate limits, no role
  label shared at test time. "Slow to take, fast to yield" is a *measurement*: time-to-yield vs time-to-take
  against scripted pushers. Hypothesis (from the uncertainty view): it emerges if long pushes come more often from
  informed partners, wrong sides are costly, and own confidence varies.
- **Read out, not wired in:** a probe on the belief for "am I leading?" for explanation on the poster.

## Build ladder (one change per step, each with its own check-in and keep/kill bar)

0. *Eval only, now:* cross-seed follow test (`docs/runs-dec17/cross-follow/PREREG.md`); push-duration test
   (scripted push 0 / 0.3 / 1 / 2 s on the untold seat; kill "reads pushes" if following rises < 15 points 0 -> 2 s).
1. *Base:* a driver that passes BLOCKED on >= 2 seeds (symmetric + goal-line view; needs the sign-flip code).
2. *Reader + push-duration partners:* does following grow with push length, and transfer to a stranger seed?
3. *Firmness k + firm-but-wrong partners:* yields to firm-correct, resists firm-wrong when told.
4. *Guess heads + Coach labels:* only if a probe shows the Reader does not hold the partner's side.

## Known risks

- Our memory brains learned slower (53% vs 98% of trips at 5M, open floor). Mitigation: small Reader on the
  touch channel only; Driver warm-started from the base.
- Partner models mostly help on *seen* partners (small gains on unseen); the pool matters more.
- No published work trains on firmness-varied partners; the asymmetry's emergence is untested anywhere.
- Two followers stall: needs passive partners and near-tie trips where someone must commit.
- Our MAPPO-style run (OFm_mappo) failed; the Coach is a critic-input change only, still a risk.

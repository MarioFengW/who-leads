# Your ideas and the partner personalities

Source: `docs/carry3d/findings/IDEAS.md`, `DIRECTION.md` and `read-and-insist-brain.md` on
`crasni/carry3d-postfloor` (Dec 17), plus decisions since. Plain words; one line per item.

## Part 1: the ideas

### Alive (still part of the plan)

| # | Idea | What it means | Status |
|---|---|---|---|
| 1 | **Read-and-Insist brain** (your intent model) | One brain: memory that feels the partner through the bar, insists when it knows, follows when it doesn't | the main goal; not built in the shared simulator yet |
| 2 | **Practise with a pool of partners** | Train against frozen copies of other robots instead of only itself | best earlier result (stranger success about doubled); planned Stage 1 |
| 3 | **Symmetry built in** | The brain treats left and right as the same, so it can't form a private "always left" habit | approved; needs an exact mirror test |
| 4 | **Goal-line view of obstacles** | Describe obstacles as "how far ahead, how far to the side of my path" | approved with 3; helped one of two earlier runs |
| 5 | **Memory decides at a tie** | Memory matters most where a side must be picked before touching | part of 1 |
| 6 | **Measure, don't wire, "slow to lead, quick to give way"** | Never program it; check whether it appears by itself | a measurement in every test |
| 7 | **Front/back mirror** | Another symmetry: carrying forward or backward is the same task | idea only |
| 8 | **Private waypoint** | One robot secretly knows a spot to pass through; knowledge decides who leads | failed before (reward came too late); needs a cheap check first |
| 9 | **Guess head** | Brain also predicts "where my partner wants to go next second" | only if memory alone isn't enough |
| 10 | **Human partner** | You steer one end with a keyboard | demo Dec 28 |
| 11 | **Corridor stranger pair** | A ready-made pair with opposite habits (one keeps left, one keeps right) | old simulator only |

### Parked (not now, not forgotten)

- Small cost for standing still away from the goal.
- Pull-strain cost (exists, switched off: a firm pull is how robots guide).
- Maze; T4 / T8 after T1 works.

### Dead (tried, did not work; one line why)

| Idea | Why dropped |
|---|---|
| Firmness as an input / a dial at test | it becomes a role label (your decision, Dec 17) |
| Assigned leader / follower roles | fail with strangers and humans (8% with learned strangers) |
| Predicting the partner only as a side exercise | no gain, twice |
| Plain "told side" training | the untold robot didn't follow |
| Touch as a language without special training | robots ignored pushes (3-8% followed) |
| Mirror copy as partner at exact ties | unwinnable: the copy always pushes the other way |
| Left-right mirror trick alone | stayed one-sided |
| Hand-made side rules at test | worked, but only for that one task (you rejected them) |
| About 25 learner-setting tweaks | none beat the plain recipe |
| Practising only blocked trips | robots forgot clear trips |

## Part 2: the personalities

**Our robot has no personality setting.** It is never told how firm to be. Its behaviour must come
from what it knows and what it feels. Personalities belong only to the partners.

### Practice partners (only during training)

| Personality | What it does, exactly | Why it's there |
|---|---|---|
| **Copy of itself** | the same brain in the other seat | learns basic carrying |
| **Easy-going** | goes wherever the bar is pushed; never starts anything | teaches our robot to lead when nobody else does |
| **Firm and right** | knows the true spot and pushes toward it, steadily, for as long as it takes | teaches "give way to someone who knows" |
| **Firm but wrong** | pushes just as hard toward a wrong spot | so "always give way" doesn't win; teaches "insist when *you* know" |
| **Mild** | has a preference but gives up quickly when resisted | the in-between case |
| **Mind-changer** | pushes one way, then switches mid-trip | teaches to keep reading, not decide once |
| **Frozen strangers** | saved robots from other training runs (half mirrored) | real habits we didn't design |

**Firmness** = for a scripted partner, how hard and how long it pushes; for a learned partner, how big
its private reward for its own spot is. Drawn fresh every trip.

### Test partners (only for measuring)

| Personality | What it does | What we learn |
|---|---|---|
| **Quiet hand** | follows whatever the robot does | does our robot lead when free to? |
| **Pushy hand** | at a set moment pushes sideways, gently (1 N) | does it give way, and how fast? |
| **Never-met robots** | robots from training runs our robot never practised with | does it work with strangers? |
| **Human with keyboard** | you, steering one end | the demo |

### What exists today in the shared simulator

- Exists: copy of itself, quiet hand, pushy hand, frozen strangers (`--pool`, optionally
  mirrored with `--pool-mirror`), and since Dec 19 scripted easy-going, firm, firm-but-wrong
  ("wrong"), mild and mind-changer ("changer") partners (`partners.py`, `--scripted`).
- Not yet: human. Exact left-right mirror test: passed Dec 19 (`tests/test_tidycarry_mirror.py`).

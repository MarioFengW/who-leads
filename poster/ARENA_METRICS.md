# How the arena is read: measures fixed before the results were opened

Written on Dec 27, 2026, between 15:30 and 15:40, before the one run on key 2026 was started (runner
at `crasni/arena` 31ec1c7; 861 cells, 107,520 trips): no trip of that key existed yet. The counting rules for Ryan's insisting partners are in the runner's README
("Rules fixed before key 2026 is played"); this file adds what the poster reports and how its spread
is computed. Sections 1 to 3 are fixed. Section 4 lists looks we plan and will label as descriptive.
Anything else found later is exploratory and is labelled so.

## 0. Words

- **Design** = a row group: A (Ryan final, 4 runs), B (Lucas final, 4), C (Ryan only-led, 2),
  D (Lucas self-play, 4). **Run** = one training run of a design.
- **Cell** = one run with one partner on one task: 64 scenes, both ends, 128 trips (own copy: 64).
- **Never met** for a design = a partner that is not in its `met_in_training` line, not of the same
  root (`same_root`), and not a run of the same design. Only never-met cells count as zero-shot.
- **Partner family** = a column group of the config: the other designs' robots (each design its own
  family), Ryan's scripts, Lucas's scripts, Lucas's practice robots, Lucas's held-out robots. A family
  keeps only its never-met members (for B, "Lucas's scripts" is `L_firm` alone).
- Success of a family = the mean over its members of the cell success rates; of a design = the mean
  over its runs. `R_insists` enters with success on scenes with a choice (the README's rule 5).
- Everything is reported per task (1, 4, 8 obstacles). A mean over the three tasks is shown only
  where the poster says so.

## 1. Main measures

1. **The two designs meet.** Success of A with B (the 16 pairs of runs, both ends), next to A with A
   and B with B (other runs of the same design; B with B is same root and is shown as a reference,
   not as zero-shot).
2. **Stranger score** of each design: the mean over its never-met partner families of the family
   success. Families weigh the same, however many members they have.
3. **Common panel.** The same score on the partners that no design met and that share a root with
   none: `L_firm` and Lucas's held-out robots. It is the only score on identical partners for all
   four designs, so it is the one used to compare A, B, C and D with each other.
4. **Worst family**: the lowest family success among a design's never-met families, with its name.

## 2. Does it only fit some partners?

- **Across families:** next to each stranger score, the range (best family minus worst family).
- **Across pairs of runs:** for A with B, the lowest, the highest and the standard deviation of the
  16 run pairs, and the same for every pair of designs in the 4 x 4 table. A mean is called "the
  designs work together" only if the lowest pair is not far below it; otherwise the poster says
  "some pairs".
- **Against the partner's own level:** success with a learned partner divided by that partner's
  success with its own copy on the same scenes. It separates "cannot work with it" from "this
  partner is weak on this task". Shown as a second number, never instead of the success rate. The
  arena plays own copies only of the 14 robots under test, so this number exists for partners of
  designs A to D; the practice and held-out robots play only the tasks they passed with their own
  copy before (the config's `tasks`), and get no such number.

## 3. Spread and comparisons

- **In tables:** mean ± standard deviation over the design's training runs (the TA's rule: a number
  with its spread).
- **Intervals:** 95% percentile bootstrap, 4000 draws. Each draw resamples together (a) the runs of
  the row design, (b) the members of each learned partner family, (c) the 64 scenes of the task, one
  draw of scenes shared by every cell so that pairs stay paired. Scripts are fixed partners and are
  not resampled. This is the method of Ryan's own exam (scenes and training runs together).
- **Design against design** (B against D, A against C, with the same partners): the interval of the
  difference from the same draws, not two separate intervals.
- **C has two runs:** both values are shown; no interval is given for C alone.
- No test of significance is reported and the word is not used.

## 4. Planned descriptive looks (labelled as such on the poster)

- **How a failed carry ended**, per pairing: bar torn loose (both insist), time out (nobody takes the
  lead or they circle), collision. This ties the arena to the three cases of the motivation picture.
- **Skill or teamwork:** on the scenes where both robots succeed with their own copy, how often the
  mixed pair still fails. Those failures are counted as teamwork failures; the rest may be skill.
- **Whose way is taken:** with `R_insists` on scenes with a choice, the share of trips in which the
  pair went the partner's way, and the success there (`arena_sides.csv`).
- **Time:** the time to the goal of the successful carries, strangers against own copies.
- **Per-partner profile:** success of each design with each single partner, sorted, so that a
  design that fits only a few partners is visible.

## 5. What this file does not change

The runner, its config and the counting rules are those of 31ec1c7. All measures above are computed
from the files that run writes (`arena.csv`, `arena_sides.csv`, the trip files); nothing is replayed.
The arena remains an extra comparison outside Lucas's registered plan; its 8-obstacle cells are not
that plan's test.

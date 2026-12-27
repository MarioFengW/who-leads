# Poster agent handoff (written Dec 27, 2026, about 03:10; updated 04:10)

You take over as **the poster agent** for the NTU RPL2026 final project "who-leads" (team: Lucas = the user, Mario,
Ryan, Sean). The poster session is **Dec 28**. Your worktree is this one: `~/agent-workbench/worktrees/who-leads/final`,
branch `crasni/final-final` (local only, not pushed). Reply to the user in Traditional Chinese (白話), short, with
context first; he is overloaded and asked for less detail and only the important points.

## 1. Where things stand

| Thing | State |
|---|---|
| Poster | **Draft v0.5 (Dec 27, about 17:15): the real arena is in, see section 10.** One A0 page, text ends at 1176 of 1189 mm. Still marked DRAFT: the user and Ryan have not read the conclusions yet. Copy of the PDF: `~/agent-workbench/scratch/who-leads/poster/arena-real-1227/EV_group8_DRAFT_v0.5.pdf`. |
| Arena program | Branch `crasni/arena` (pushed at ee24cc6), worktree `~/agent-workbench/worktrees/who-leads/arena`, code in `experiments/arena/`. An independent review **failed** 9b022cb with four findings (section 4). They are fixed in ee24cc6 (checks a to h pass on the laptop, `~/agent-workbench/scratch/who-leads/poster/arena-dev/checks-final3.log`). **Review round 2: PASS** (refs/review/arena-r2 = ee24cc6, orchestrator's mail msg_d8d122f19037, Dec 27 about 04:25). |
| Arena run | **Key 2026 was played once on Dec 27 (15:32 to 16:39) at commit 31ec1c7 of `crasni/arena` (pushed): 861 cells, 107,520 trips, no error line.** Changes since ee24cc6, asked by Ryan: the column `R_passive`, the `same_root` label (keep and PL_B both continue root s30), the side rules fixed before the run (`sides.py`, check i, README). Reviews: refs/review/arena-r3 = 4cd9025 and arena-r4 = 31ec1c7, both PASS (independent monitor and a review agent); checks a to i PASS. Played on two lab machines with one manifest; 137 cells were played on both and are byte-identical; every cell with an insisting or switching script was played on the first machine, where `aggregate.py` and `sides.py` also ran. The results (`arena.csv`, `arena_meta.json`, `arena_sides.csv`, `manifest.json`, `SHA256SUMS.txt`, `trips/` with 861 files) are on the laptop in `~/agent-workbench/scratch/who-leads/orch/arena_out_2026/`, hashes checked. **Opened on Dec 27 at 16:48 on the user's order** (Ryan's prediction file had not arrived; both hashes were exchanged before the run, ours 0bcbb0de..., his d5313c02..., so the files can still be compared). Filled in as section 9 says, with `RUN` = that folder's `trips/` for the stats and the folder itself for the three files. Log: `orch/notes.log`. |
| Ryan | Was sent the protocol reply and asked to review `crasni/arena` and confirm three points (section 3). He continues in the morning. |
| Numbers of Lucas's line | In `poster/data/pairs.csv` (built by `poster/data/build_dataset.py` from the scratch results). Round 6 Parts 1 and 2 are in (Part 2, the second starting robot, is one sentence in the ablation caption; commit 35cf32c). Part 4 (trained from the floor, own pairs only) is not used. Part 3 and the **freeze on Dec 27 12:00** are still to come: rebuild and recount then. |
| Print | The user phones a print shop during Dec 27 (Sunday). File name asked by the TA: `EV_group8.pdf` (the team is group 8). |

## 2. People and agents

- **Work orchestrator** (runs training and scoring on lab hosts, owns the results report): Orca session
  `orca_session_id:0053ec3b-2fa8-45c9-a990-ec8f2bc5a7db`. Mail it with the Orca CLI
  (`orca orchestration send --to <id> --from <your session id> --type question|handoff|status --subject ... --body-file ...`).
  Tell it your session id first, so its mail reaches you instead of the old session
  (`orca_session_id:f8e8735d-a29b-44dc-9b37-908b56d45d82`). Mail rules: no thanks or acknowledgements; answer only what is asked;
  pass on a user decision as a handoff with his words quoted.
- Its results report: `~/agent-workbench/scratch/who-leads/runs-manager/n1224-score/REPORT.md`. Its arena facts:
  `~/agent-workbench/scratch/who-leads/orch/arena_info/ARENA_INFO.md`; staged file hashes: `.../orch/arena_stage/models_sha256.txt`.
- **Ryan** (`uuuu9923`): branch `origin/uuuu9923/zsc-carry` (merged into this branch at 81f76c0); his material is in
  `docs/poster_context/rolecarry/` (CONTEXT.md, numbers.json, ARENA.md). His protocol draft:
  `~/agent-workbench/scratch/who-leads/poster/arena-spec/arena_protocol_v0.3.pdf`.
- Sean and Mario: the user said to leave them aside for now; one line each is on the poster.

## 3. The arena, as agreed so far (user and previous agent; Ryan's confirmation pending)

- One large arena replaces the separate "common evaluation". Rows = learned policies: A Ryan final (P5H, 4 runs), B Lucas final
  (`V3_MB_keep_s1..4`), C Ryan only-led (B640x4, 2 runs), D Lucas self-play (`V3_MA_PL_B_s1..4`). Columns = the same 14 plus Ryan's five
  scripts, Lucas's scripts easy and firm, the two robots keep trained with (g31, all_s65) and four held-out validation robots.
  Every cell is labelled "met in training" or "never met"; zero-shot claims use only never-met cells.
- Simulator: Lucas's (ddcbba1) with Ryan's branch merged. Measured: identical scenes and motion, only the collision judge is stricter
  (`~/agent-workbench/scratch/who-leads/poster/sim-compare/REPORT.md`). Pins: python 3.12, mujoco 4.1.0, torch 2.11.0, sb3 2.9.2, numpy 2.5.5, scipy 1.18.1.
- Key 2026, 64 scenes per task, T1/T4/T8, both ends, 102,144 trips, about 1 to 2 hours with 28 workers. Final 50M model of every run, no picking.
  Arena numbers are new numbers, not repeats of the poster's late-3 numbers.
- Ryan must confirm: (a) the choice of his five scripts in `config.toml`; (b) his two `met_in_training` lines; (c) whether his "insists"
  script should be counted only on scenes where it has a choice (many T8 scenes have none; the data allows it without a rerun).
- **Before the user launches** (he launches it himself; the command is in the orchestrator's staging mail and in the chat history):
  the fixed runner has passed the independent review, the lab copy is refreshed and smoke-tested, Ryan has agreed, and both have written
  their predictions. Do not launch it yourself.

## 4. The four review findings on the arena runner (to verify as fixed)

1. `scenes_per_task` must be an integer in [1, 100000] (else a key can run into the next key's seeds).
2. Model provenance: full sha256 for all four files of each of Lucas's runs and for Ryan's `.pt` files; no short or missing hash list may pass.
3. A run manifest; resume and aggregate refuse cells from another commit, config or environment; a partial aggregate never writes `arena.csv`.
4. Parity: stacked actions as float32 like `cross_eval.play`; Ryan's `L>F>L` row set up exactly as his exam does.

State at ee24cc6: 1 to 3 fixed. 4a was deliberately not applied: with the cast, 24 of 140 trips differ from Ryan's own `smoke_test` and
`exam.py` (his scripts act in float64; Lucas's agents already return float32), so without it every reference of both sides matches;
the reviewer was asked to judge this (`arena-dev/checks-f32.log`). 4b was no defect: Ryan's `v3.py` passes forced sides for `L>F>L` and
the arena does the same (new check g, 108 of 108). If round 2 finds something, fix it in the arena worktree, rerun `check.py`, push and resend.
The manifest binds results to one commit and config: never edit or commit in the lab copy between runs into one output folder.
After the arena has run and the code is settled, merge `crasni/arena` into `crasni/final-final` and delete the arena branch and worktree.

## 5. The poster

- Source `poster/poster.src.html` with `{{tokens}}` filled by `poster/build.py`; figures by `poster/figs/*.py` (run with
  `~/agent-workbench/worktrees/who-leads/unified-env/.venv/bin/python`); the build fails unless the PDF is exactly one A0 page.
  **No number is typed by hand**: Lucas's come from `data/pairs.csv`, Ryan's from `data/rolecarry/numbers.json` (a copy, checked
  against his text at build time), the few others from `NUMBERS_FIXED` with sources.
- `poster/figs/fig_arena.py` draws the arena figures from `arena.csv` and `arena_meta.json` (put them in `poster/data/arena/`). It was
  tried on a tiny laptop test only. When real data arrives: draw, replace the HTML placeholder, rewrite the takeaway band and
  "What we learned" from the results, and re-fit the page.
- Layout feedback from the user: do not force equal-length columns; size sections by content. The arena is the centre.
- Colours in this draft: blue = Lucas's policy, orange = Ryan's (matches the hero image). Ryan's README says orange = our policy,
  blue = partner; to be agreed with him.
- Still open on the poster: group number, full names, QR target, logo (postponed), final print checks (A4 proof, fonts outlined,
  number-by-number source check), output name `EV_groupX.pdf`.
- TA rules: A0 portrait; title 72 pt, section titles 48-60 pt, body 34-40 pt; tables without full borders, arrows for direction, bold best,
  underlined second, with spread.

## 6. Rules that must hold

- The **test set stays closed**: never key 7, never test roots (s2 s6 s14 s15 s21 s22 s51 s52 s56 s58 s59 s60). Ryan's sealed key is 0. The arena key is 2026
  and is played once, by the user's launch only. Keys 11 and 12 were used for tests.
- Push only with the user's word (given so far for `crasni/arena` only; the orchestrator pushed `crasni/t148-next` and `crasni/v3a17` on his word).
  `crasni/final-final` is not pushed. No account ids or lab paths in the repo. No AI attribution in commits. Commit only the paths you changed.
- Nothing on lab hosts from you; laptop work is single-process. Never `uv sync` in a worktree.
- Wording not allowed on the poster: "leads / knows when to lead" and "gives way / yields" for Lucas's policy, "significant", "memory has no effect",
  "the guess head matters", "the recipe transfers to another parent", "held" without key 9, "never opened" for the test set (its scene layouts
  were used before; the fine print says so), "strangers" when only one root is meant. The ablations show that most of B's gain comes from
  the training partners, not from memory or the guess head.
- The arena is an extra comparison outside Lucas's frozen plan and must be labelled so; g31, all_s65 and easy were met by keep in training;
  the held-out group are validation robots; arena T8 cells are not the frozen plan's T8 gate.

## 7. Scratch material (previous agent's folder: `~/agent-workbench/scratch/who-leads/poster/`)

`sim-compare/` (simulator comparison), `arena-dev/` (runner checks and logs), `arena-venv/` (the pinned environment on this laptop),
`arena-spec/` (Ryan's protocol), `render3d/` and `topdown/` (hero stills, clips, top-down figures and their scripts), `inventory-*/`, `research-*/`,
`ta-template/`. Chat previews were written to the old chat's scratch folder; yours is `$ORCA_CHAT_SCRATCH_DIR`.

## 8. Arena section rehearsal (Dec 27, about 04:50)

The arena section was rehearsed with **simulated** numbers of the real config's shape (never committed; folder
`~/agent-workbench/scratch/who-leads/poster/arena-dev/rehearsal/`: `make_fake.py`, the figures, `poster.src.rehearsal.html` and
`arena-section.patch`, which replaces the placeholder grids with `arena4.svg` at 470 mm and `arena_strip_T1.svg` at 760 mm). With it the
poster is one page (section 324 mm, body 1183 of 1189 mm). When the real `arena.csv` arrives: apply the patch, write the real caption,
change the colour key (an italic number, not a grey cell, marks "another training run of the same robot"), choose which task the strip
shows, and check Ryan's `met_in_training` lines before hatching.

## 9. Draft v0.4 (Dec 27, afternoon): v0.3 with Ryan's content merged in

This section replaces section 8 and the arena parts of section 5: the old patch and the hand-made placeholder are gone.

**What changed.** New: the three-case picture, the set-up strip (scenes, senses / never sees / success / failure), the boxes A and B with who each
robot practised with and its own test, the arena in the agreed shape (4 x 4 per task, then ten more partners), bars for Mario and Sean, the live
demo box (in the header). Removed: the scatter `roles.svg`, the per-partner rows `partners2.svg` (the scripts stay in `figs/`), the third "still open" item.

**Dropping in the real arena.** Only after both written predictions are exchanged (until then nobody opens the run's output folder).
`RUN` = the finished output folder (trip files `T*__X__Y.jsonl`, `arena.csv`, `arena_meta.json`, `arena_sides.csv`); it stays outside `poster/`.
The stats need scipy, which the poster's environment does not have, so they run in the arena's environment. From the repo root:

```bash
mkdir -p poster/data/arena
cp RUN/arena.csv RUN/arena_meta.json RUN/arena_sides.csv poster/data/arena/
~/agent-workbench/scratch/who-leads/poster/arena-venv/bin/python poster/figs/arena_stats.py --trips RUN \
    --meta poster/data/arena/arena_meta.json --sides poster/data/arena/arena_sides.csv --out poster/data/arena/arena_stats.json
~/agent-workbench/worktrees/who-leads/unified-env/.venv/bin/python poster/build.py
```

1. The stats take seconds. Read what they print: the never-met families of each design, the common panel, and whether the scenes with a choice were
   recovered (`arena_sides.csv` has counts only; the script solves for the scenes; if several sets fit, `R_insists` is not resampled over scenes).
2. The build needs all four files or none. It stops on simulated files, on stats of another arena, and if `arena.csv` and the stats disagree in any 4 x 4 cell.
3. Commit the four files (`git add` them by name), not the trip files. Never put simulated files there.
4. By hand: the slot in "What we learned", the takeaway band if the result asks for it, and "DRAFT v0.4". Every number there needs a token. The page ends
   at 1176 of 1189 mm: about 10 mm are free.

**What the arena section shows and where it comes from.** `arena_stats.json` (measures of `ARENA_METRICS.md`, by `figs/arena_stats.py`) feeds the three
question panels (`figs/fig_questions.py`), the score columns right of the ten partners, and the differences in the caption. `arena.csv` and
`arena_sides.csv` feed the tables (`figs/fig_arena.py`): a cell is the mean over the row's training runs, +- their s.d.; `R_insists` counts only on scenes with
a choice. The lower table and the scores are the mean of the three tasks (`arena_strip_all`; `arena_strip_T1/T4/T8` are drawn too). Bold and underline stand
only in the common panel, the one score on the same partners for all four. In `arena_stats.json` but not on the poster: success against the partner's own
level, time to goal, per-partner profile, how trips with scripts ended, the two switching scripts. The marks of the empty figure are in `PLANNED`.

**Checks of the stats** (simulated trips with planted effects, and the tiny real-format test): `verify.py`, `verify.log` in
`~/agent-workbench/scratch/who-leads/poster/arena-stats-1227/`.

**Rehearsal.** `python poster/build.py --arena DIR --out DIR2` builds from another folder. Files with `"SIMULATED": true` are refused unless `--out` is
outside `poster/`, and the sheet is watermarked. Maker of the simulated files and the result: `~/agent-workbench/scratch/who-leads/poster/arena-stats-1227/`
(`make_fake.py`, `fake/`, `build/`; the older set in `merge-1227/` has no trip files and no longer builds).

**New sources.** B's 10 / 4 / 2 of 16 rooms: the training command, read in `orch/arena_info/ARENA_INFO.md` section 1. A's split of "leads" into 25% firm and 25%
gentle or tapping: `src/who_leads/rolecarry/partners.py` (pool "axis"), not in `numbers.json`. Trial counts of Mario and Sean: see `NUMBERS_FIXED`.

## 10. Draft v0.5 (Dec 27, about 17:15): the real arena

**Files.** `poster/data/arena/` holds the run's `arena.csv`, `arena_meta.json`, `arena_sides.csv` and the computed `arena_stats.json`
(107,520 trips, 861 cells, 4000 draws). The trip files are in `poster/data/arena/trips/` since section 11.

**Results** (success %, 1 / 4 / 8 obstacles; all on the poster through tokens).
- A with B (never met): 83 / 66 / 44. A with A: 85 / 75 / 61. B with B (same root): 86 / 62 / 27. Lowest of the 16 run pairs of A with B: 72 / 52 / 33.
- Stranger score (mean of three tasks): A 51, B 44, C 31 / 34, D 30. Common panel (`L_firm` + held-out robots): A 49, B 41, C 12 / 14, D 28.
  Differences on the panel: A - B +8 [4, 12], A - C +36 [31, 41], B - D +13 [7, 18].
- Teamwork (scenes each robot does with its own copy): A with B still fails 14 / 20 / 24.
- With `R_insists` on scenes with a choice, share of trips that went its way: A 82 / 78 / 65 (A practised with it), B 53 / 50 / 30, D 58 / 54 / 35, C about 0.
- Worst family: A Lucas's scripts 29 (the pure follower `easy`: 5), B Ryan's scripts 25, C Ryan's scripts 7 / 6, D held-out robots 13.
- C with C is 0 (bar torn loose in all 128 trips); B with D depends strongly on the keep run (run pairs 27 to 88 at 1 obstacle).

**Checked.** B with `easy` (met in training) is only 20 / 11 / 5. The arena session read keep's own training logs: 17.0 / 9.6 / 3.3 with `easy` in the last 10M steps
(4 seeds, exam-like layouts), same script code. So the level is real: "met in training" is true, "can do" is not. B with the held-out robots (52 / 38 / 17) agrees with
B's own validation test (51 / 37 / 18).

**Changed after opening.** (1) `COMPARE` in `figs/arena_stats.py` got the pair A against B, so the caption also gives A - B on the common panel; `ARENA_METRICS.md`
fixed the panel as the comparison of A to D before the run, the interval is that file's method. A - B on "the families both have" is in the json but must not be used:
the family "Lucas's scripts" has different members for A and B. (2) `figs/fig_questions.py: learned()` makes the tokens `ln_*` for the takeaway band and "What we learned".
(3) Band and "What we learned" rewritten from the results; Ryan's two bullets ("Varied partners do the most", "For A they are not enough") gave way for space: ask him.
(4) Caption shortened so it stays two lines.

**Open.** Ryan's prediction file (compare both files with the results, off the poster). The user's and Ryan's reading of the five conclusions. Whether the poster should
say in words that A scores above B on the common panel (now only as numbers). Small type in the arena section. QR target. Remove "DRAFT" and name the file `EV_group8.pdf`.

## 11. Draft v0.6 (Dec 27, evening): box B redrawn; trip files in the repo; replay and deep analysis under way

**Box B** (`figs/fig_bcard.py`, commits 2e474f3 then c1c492a). `design()` draws `b_design.svg`: the 16 practice rooms as a strip as wide as their
share (10 / 4 / 2, tokens `b_lanes*`), one colour per kind of partner (own copy light blue, mirror image dark blue, the two earlier robots aqua
and violet, the follower script a grey outline), each room a top-down scene with the ways round one obstacle; the memory as a time line
(-5 s to now, the guess of the next 1 s as a dashed box, tokens `b_memory_s`, `b_guess_s`); the own test as bars, B filled and D outline,
from the tokens `ours_*` / `ctl_*`. `parts()` draws `b_parts.svg`, the ablation with one dot per run. Illustrations, not measurements: the
two arrows in the room of the two earlier robots, and the time line is not to scale. The first version (three steps in one blue) was
rejected by Lucas as too much text and too uniform.

**Trip files.** The 861 trip files and `manifest.json` are now in `poster/data/arena/trips/` (commit c3c494e; `SHA256SUMS.txt` beside them),
so `figs/arena_stats.py --trips poster/data/arena/trips` runs from the repo alone.

**Replay for recording.** Lucas approved one deterministic replay of key 2026 that also records poses, forces, actions and A's role
estimate at every decision (`experiments/arena/role_trace.py` on `crasni/arena`, commit 1565f20, passed by the independent monitor for this
use). It makes no new outcomes: `--verify` compares every replayed trip line with the arena's and nothing is used if one differs. Ryan is to
be told. Traces are not in the repo (about 2 GB).

**Deep analysis.** A separate worker reads the trip files (paths, speeds, endings, who hits); findings are checked by a second
computation before anything reaches the poster.

**Advisers.** Two independent agents (GPT and Gemini) read the draft for unsupported claims and blind spots; their notes and what was
done with each point are in the orchestrator's log.

## 12. Draft v0.7 (Dec 27, evening): two independent readings applied

A GPT and a Gemini agent read draft v0.6 on their own (notes in the scratch folder `poster/review-1227/`). Applied, each checked against the files first:

- **Band**: the two sentences are two experiments (D on Lucas's validation test; A with B in the arena) and now stand on two labelled lines; "cure" is gone.
- **A with B against A with D.** A with B's control D scores 83 / 66 / 41, the same as A with B (83 / 66 / 44). The bullet "First meeting" now shows both
  (token `ln_ad`). So the arena does not show that B's recipe helps when the partner is A; what shows that each design helps is the common panel.
- **Whose way** (was "Who leads?"): the panel and the bullet say that A trained with the insisting script, and the bullet gives D (35 to 58%) beside B (30 to 53%):
  B does not go the script's way more often than its control.
- **Teamwork**: the wording no longer calls a failure "teamwork" by definition; A with A (12 / 15 / 16%, token `ln_team_AA`) is given as the reference.
- **Key of the square tables**: the diagonal (other runs of the same design) is named as a reference; before, A with A and C with C looked like zero-shot cells.
- **Caption**: the differences come in the order A - C, B - D, then A - B marked "added after the results"; the panel's make-up (firm leader and held-out robots,
  half each) is said; "scores of C: both runs". Stranger score is headed "own never-met families".
- **Bullet 5**: "at 29% or below" was false before rounding (A's worst family is 29.2); now "under 30%" (token `ln_worst_under`, the next multiple of 5).
- **Still open**: the 19 set-ups are Lucas's (A with A reaches 61% at 8 obstacles). Second starting robot: both run counts.
- **Box B**: "10x / 4x / 2x" before the partner names, "(two)" after the earlier robots, "guess" in the line under the time line; the chart below it carries
  box B's signs where the first version's step numbers were. Two-digit spreads in the tables no longer touch the cell edge.
- **Team PDF** (`share/`): `R_switch_B` was described the wrong way round (it insists, turns passive, insists again); corrected and regenerated.

Not applied, with the reason: dropping the stranger score column (it is a measure fixed before the run); a longer band with the common panel in it
(does not fit in two lines; Lucas to decide); marks on the room pictures of box B (waiting for Lucas's reaction to the redraw); QR and names (Lucas's decisions).

## 13. Draft v0.8 (Dec 27, evening): who starts in front

A look made after the results were opened, so exploratory and marked with a dagger on the poster. `figs/arena_front.py` rebuilds the run's
scenes with the runner's own function (nothing is played), takes the scenes where the bar starts along the way to the goal (53 / 49 / 48 of 64)
and counts success by which design starts at the end nearer the goal; every scene is played in both seat orders, so the two cases are the same
scenes and robots. It writes `data/arena/arena_front.json` (needs the arena code: `--runner <crasni/arena>/experiments/arena`); `build.py:
front_tokens()` makes the tokens `fr_*`.

- A with B: 92 / 80 / 66 with A in front, 74 / 52 / 29 with B in front. A with D: 93 / 82 / 61 and 76 / 53 / 26. On these scenes A with other
  runs of A gets 87 / 79 / 65 (another set of pairs, so no claim of "as good as").
- Within A with B: the front robot is the one named at the collision in 14 / 33 / 55% of the trips with B in front and 1 / 4 / 10% with A in
  front. Pooled over all partners among the four designs (in the json under `hits`, not on the poster): B in front 9 / 29 / 50, D 9 / 28 / 50, A 2 / 4 / 10.
- Counted three times with separate code (the analysis worker, the orchestrator, the GPT adviser): same numbers. The adviser also varied the rule:
  all 16 pairs of runs favour A in front on every task; with all 64 scenes 92 / 78 / 63 against 74 / 53 / 26; with |cos| > 0.7, 91 / 84 / 63 against 70 / 53 / 23.
- What it does not show: who steered. Front is the start pose only (the bar may stand up to 73 degrees off the way), the swap moves both robots,
  and D in front does the same as B, so it is not an effect of B's recipe. Own copies are left out, as in the arena tables.

On the poster: the bullet "Who is in front?" (it took the place of "Score per partner", whose numbers stay in the table's "Worst family"
column) and the dagger line in the small print. The team's reading of this (B's recipe does not change how B drives from the front; D does the
same) is for Lucas and Ryan to word.

## 14. Draft v0.9 (Dec 27, evening): what B's recipe changes against D

Second exploratory look (dagger on the poster), from the deep analysis and counted again by the orchestrator: `figs/arena_front.py` now also
writes a block `settle` into `data/arena/arena_front.json`: for a design with a family of partners, the trips that bring the bar's centre within
1 m of the goal, and the successes among them; `build.py: settle_tokens()` makes the tokens `st_*`.

- With the held-out robots (never met by B or D): B arrives in 65 / 46 / 23% of the trips and D in 62 / 46 / 23%; collisions 31 / 53 / 73 and
  33 / 54 / 74. Of the arrivals B ends in success in 79 / 82 / 75%, D in 41 / 14 / 34%. With the practice robots 94 / 91 / 78 against 41 / 34 / 22.
- With A as the partner there is no such gap (93 / 86 / 82 against 95 / 87 / 75), which is why A with B equals A with D.
- Reading, descriptive only: where B and D differ with learned partners is success after arrival; the shares of arrivals and of collisions
  are alike. These are margins: alike shares can be different trips, a trip can still collide after it arrived (D at 8 obstacles: 354
  arrivals, 120 successes, 175 time-outs, 57 collisions, 2 detachments), and no cause is shown. The GPT adviser matched scene, partner and
  seat and kept the cases both reached: 81 / 82 / 78 for B against 42 / 14 / 32 for D. 94% of all time-outs in the arena end within 1 m of the goal.

On the poster: the bullet "B's gain" took the place of "Teamwork is not solved" (its numbers stay in the panel "Skill or teamwork?"); the
dagger line dropped the collision numbers for the arrival shares (the small print has four lines and no room for both).
The full analysis for Lucas (32 pages, Traditional Chinese) is not in the repo: scratch `orch/arena_deep/report/arena_deep_report_1227.pdf`.

**Traces, first results (stage 1 and 2 of the replay; not on the poster).** The robot that starts in front stays in front (A 99.8%, B 97.8%,
D 93.1% of the moving time). In the 3 s before a collision with B or D in front neither seat asks to turn away and the wrists show no tug
(under 0.3 N; counted once). A's role read-out follows the seat, not the partner: at the rear 0.66 with B, D, another A or C in front; in front
0.52 with B behind, 0.50 D, 0.59 A, 0.70 C; scripts on the same key (A in front / at the rear): passive 0.14 / 0.15, follows 0.32 / 0.29,
leads 0.57 / 0.67, insists 0.66 / 0.66. Kept off the poster on the GPT adviser's advice and the orchestrator's own reading: a
position-sensitive estimate, trained on scripts, with nothing showing that A acts on it; good for the discussion at the poster, with Ryan.

## 15. Draft v0.10 (Dec 27, night): box A is Ryan's new card

Ryan sent a new card for box A as a picture (1560 x 840 px; Lucas pasted it at 22:04 and said to merge it). Box A now follows it:
title "Ryan: feel who leads, take the other role"; the four kinds of scripted partner as a stack (shares from the tokens `mix_*`);
"Roles can change mid-carry"; the two costs; the map "The partner changes its mind"; three scores with C beside them (tokens `r_leads`,
`r_follows`, `r_twice`, `r_led_*`); his caption word for word.

- **The map is a cut-out of his picture** (`assets/ryan_map.png`, 832 x 385 px enlarged three times): about 100 dots per inch on the
  sheet. Everything else in the box is text set by the poster. **Before printing ask Ryan for the map as SVG or PDF** (or its data) and
  put it in place of the cut-out.
- **Gone from box A, as on his card:** the ± s.d. and the line with games per run and number of runs (4, C: 2), "Variety alone fails"
  and "It reacts to what it feels". The tokens are still filled by `build.py`, unused. Whether the number of runs should come back into
  the caption is Ryan's call.
- **Both boxes got his header:** a filled band with white letters (A `#b3460c`, B `#1759a8`), and B's title was put in the same form,
  "Lucas: practise with many partners". Nothing else in box B changed.
- One A0 page, last text line at 1171 of 1189 mm.

## 16. Draft v0.11 (Dec 27, night): the big table first, then "Looking inside the arena"; the small print gone

On Lucas's word ("too much reminder text, use charts and composition"; "the big arena table, then looking inside the arena";
"no small footnotes unless very important"; the conclusions of the new section are his and Ryan's to agree):

- **Arena box:** the three question panels (How do A and B do together / Skill or teamwork / Whose way) are off the sheet; their
  figures are still drawn by `fig_questions.py` and their numbers are in the tables. The box now starts with the big table.
- **New box "Looking inside the arena"** (`figs/fig_inside.py`, data from `arena_front.json`; exploratory, said once in its header):
  a line of one trip (start, obstacles, goal) over three pictures. 1 at the start, the bar torn loose: C at the rear, C in front,
  A with B. 2 on the way: A with B by who starts in front, and how often the robot in front itself hits (A, B, D). 3 at the goal:
  B and D with the held-out robots, trips that arrive and arrivals that succeed; the sentence gives the share of all time-outs
  that end within 1 m of the goal. `arena_front.py` got two more counts for this ("ends", "timeouts"); its earlier numbers are
  unchanged (compared key by key).
- **The band under the three pictures is a draft** ("A first meeting needs (draft): ..."). It is the orchestrator's proposal; Lucas
  discusses with Ryan which conclusions stand there. The pictures are candidates too.
- **Taken off as small print:** the whole bottom note (engine, starting robots, held-out counts, "test partners stay closed; test
  scene layouts were used before", model licences, the definition of front with its scene counts); the caption under the arena
  tables (the three differences on the common panel with their intervals, "added after the results" for A − B, the trip counts of
  the side column and its asterisk); box B's "Not comparable with A's test" and "mean ± s.d. over 4 runs"; under "What the varied
  partners buy" the fresh-scene numbers and the second starting robot; the trial counts under Mario's and Sean's bars. Kept: box A's
  one line (Ryan's card), one line on what D is, "outside Lucas's registered plan" in the arena header, "exploratory" in the new
  header. Anything of this that must be on the sheet has to come back as part of a picture or a label, not as a note.
- "What we learned" holds the two planned results; the three exploratory bullets moved into the new box as pictures.
- One A0 page, last text line at 1167 of 1189 mm.

## 17. Draft v0.12 (Dec 27, night): a summary in front, motivation, method details, readings and conclusions

On Lucas's word (after Ryan's diagnosis report of Dec 27 and the deep look at the arena were distilled together): "a summary
section in front, some method details, the motivation, and a deeper design of the results and of looking inside".

- **Summary (navy, under the header)** in place of the two-line band and of "What we learned": the question, four tiles (own
  copy against never met; each design over its own control on the common panel, `d_ac` / `d_bd`; A with B, 1 and 8 obstacles;
  the side taken where A and B differ, `wy_b`, `wy_torn`) and one line of three statements.
- **First row:** "Why zero-shot?" (two bars: D with its own copy and with never-met robots, 1 obstacle), "Two robots, one bar",
  "Nobody is told who leads".
- **Method details:** the header names the network (from Ryan's `numbers.json`, checked against B's command); each box has a short
  list (how it trains, its read-out, its control). B's ablation ("What each part adds", `b_parts.svg`) moved into box B and took the
  place of the own-test bars of `b_design.svg`; its row "B, no earlier robots" is off the sheet (still in `pairs.csv`).
  New numbers: `a_dec`, `a_dec2`, `a_rooms`, `net_layers`, `net_units` (his method block), `b_steps` (B's command, `NUMBERS_FIXED`).
- **Arena:** three numbered readings under the tables (each beats its control; A meets B beside two runs of the same design,
  `ln_aa`, `ln_bb`; A with D as good as A with B).
- **Looking inside the arena:** three pictures along one trip, each with a conclusion card under it (what a first meeting needs and
  which training brought it). Picture 1 is new (`meet.svg`): the bar torn loose (C at the rear, A with B) and, where A and B each
  prefer another side of the first obstacle, the side the pair takes (all such trips, A in front, B in front). The counts are the
  new look "ways" of `arena_front.py`, made with the arena's own side rule (`sides.replayed_sides`); it reproduces the numbers of
  Ryan's report (on A's side 19.7% of 894 trips in 71 scenes; 28.2% with A in front, 6.3% with B in front; torn loose 2.1%).
  The earlier numbers of `arena_front.json` are unchanged (compared key by key).
- **The sentence "The front robot steers alone" is gone:** with A in front the pair still goes B's side in 72% of such trips.
- **Two numbers are Ryan's own** (`ry_help`, `ry_help_fix` in `NUMBERS_FIXED`): A with Lucas's helper script, and the same once
  the helper stops turning the bar at the goal. They come from his report (scene key 1228); his files are not in this repo.
- The conclusion cards and the summary line are the orchestrator's distillation, for Lucas and Ryan to check. Wordings kept to
  the rules of section 12 ("A gives way" for Ryan's robot only; "B's robot hits", never "B's fault").
- Bottom row: "Same question, other tasks" (three groups in one row) and "Still open". One A0 page, last text line at 1171 of 1189 mm.

## 18. Draft v0.13 (Dec 27, night): a summary in sentences, a conclusion tied to the research question

On Lucas's word about v0.12 ("the summary cannot be understood", "no conclusion tied to the research goal", "Still open is not good"):

- **Summary:** the four number tiles are gone. Three columns of plain sentences under the question: what we did (A learns both
  roles, B practises with many partners), what happened (each over its control, A with B at 1 and 8 obstacles), what we learned.
- **New box "Conclusion: what makes zero-shot coordination better?"** (navy, bottom left): three numbered answers and one line
  "Next". It answers the research question (which training makes a first meeting work); the answers are the orchestrator's
  distillation of Ryan's report and the deep look, for Lucas and Ryan to check.
- **"Still open" is off the sheet.**
- **Looking inside the arena:** the three conclusion cards are gone; each picture has one answer under it (an observation), the
  reading of them is in the conclusion box. Ryan's two own numbers (helper script) are off the sheet and out of `NUMBERS_FIXED`.
- "Same question, other tasks" sits beside the conclusion. One A0 page.

## 19. Draft v0.14 (Dec 27, night): who leads as a picture, the eager helper, a conclusion of one line each

On Lucas's word about v0.13:

- **Two charts are off the sheet:** the bar torn loose (C at the rear, A with B) and how often the robot in front itself hits.
  `arena_front.json` still holds their counts ("ends", "hits").
- **"Looking inside the arena" has four pictures:** 1 who leads at the first obstacle (`lead.svg`: the two ways round an
  obstacle as wide as their share, the share as a big number, the same by who starts in front), 2 A with B by who starts in
  front (`front.svg`, now 150 mm), 3 B and D with the held-out robots, the arrivals that come to rest (`stop.svg`, now 150 mm,
  one number per bar), 4 the eager helper (bars in HTML).
- **The eager helper is Ryan's own result** (`ry_help`, `ry_help_fix`, `ry_passive` in `NUMBERS_FIXED`, from his report of
  Dec 27, scene key 1228, other rooms than the arena; his files are not in this repo). In the arena the same pair (A with
  Lucas's follower script) is the cell 5 ± 2 of the lower table.
- **Picture 1 is one of four candidates** shown to Lucas (the others: a rope with A with A, A with B, A with D; ten small
  trips per row; a scale of how often each design goes along with a script that insists). They are drawn by
  `~/agent-workbench/scratch/who-leads/orch/acard/wholeads/cands.py` from the same files; Lucas chooses.
- **Conclusion:** each of the three points is one line.

## 20. Draft v0.15 (Dec 27, night): the first picture is the bars again

Lucas chose the earlier picture over the four candidates: `lead.svg` is the three bars of the side taken (all such trips, A in
front, B in front) with the line "even". The four pictures of "Looking inside the arena" are 185 mm wide each.

## 21. Draft v0.16 (Dec 27, night)

On Lucas's word the line of one trip (bar, obstacles, goal) above the four pictures of "Looking inside the arena" is off the sheet.

## 22. Draft v0.17 (Dec 27, night): the conclusion one level up

On Lucas's word ("more high level: as a reward design holds something that stays true, the design needs a good judgment of the
task: give way or lead, what carrying together is, what people would do"): the box answers its question in one yellow line
("Understand what the task asks of any pair, then train for that."), then three lines (the partner changes, the task does not;
what was taught on purpose carried over; what was left out stayed missing) and "So: first ask how two people would carry it."
The numbers that stood in the conclusion are in the summary, the arena readings and the four pictures. The wording is the
orchestrator's, for Lucas and Ryan to check.

## 23. Draft v0.18 (Dec 27, night)

On Lucas's word ("too terse; plain statements as I said them") the three points of the conclusion are full sentences: a design
holds what stays true of the task whoever the partner is (as a reward does in RL); for carrying together that is when to give way and
when to lead, the way two people would; what was designed in carried over to strangers, what was left out did not. The line "So" is gone.

## 24. Draft v0.19 (Dec 27, night)

On Lucas's word ("not too long either, ordinary statements") each point of the conclusion is one ordinary sentence on one line.

## 25. Draft v0.20 (Dec 27, night): the eager helper with Ryan's two maps

On Lucas's word picture 4 of "Looking inside the arena" keeps 7% and 49% and shows Ryan's two maps of the bar at the goal
("It follows every move": the bar turns 338 degrees, time runs out; "It stops the turning": turns 1 degree, at rest after 28 s).
`assets/ryan_helper_a.png` and `ryan_helper_b.png` are cut out of a screenshot of his card "With a helper that never resists,
the bar keeps turning" (702 x 400 px each, enlarged three times): about 140 dpi at 130 mm, and the words inside the maps are
smaller than 24 pt. His source file is needed before print. The bar "a passive partner instead" (83%) is off the sheet.
Pictures 1 to 3 are 160 mm wide, picture 4 is 266 mm.

## 26. Draft v0.21 (Dec 27, night): Sean's sharing result bottom right; the conclusion written by neon

- **Bottom right, as Lucas showed it:** "A handover (Mario)" with its two pairs of bars under each other and the line
  "Imitation; 900 trials per bar."; "Do two arms gain by sharing? (Sean)": stack two cubes and place food in a pot, three bars
  each (independent, share commands, one policy), "Sharing past commands: no consistent gain. Diffusion Policy, RoboFactory;
  50 matched scenes, 1 training run." Numbers `sh_*` in `NUMBERS_FIXED` from Sean's branch
  origin/S3an0211/coop-lift-robofactory (6c383c6), `experiments/robofactory_xpair/results/communication/results.md`
  (6, 3, 29 and 14, 16, 9 of 50 scenes). The pot-carry bars (`pot_a`, `pot_b`) are off the sheet.
- **Conclusion:** Lucas could not understand the orchestrator's three sentences and had the adviser neon (Antigravity,
  gemini-4-neon) write them. On the sheet is neon's recommended set; its two other sets and its reasons are in
  `~/agent-workbench/scratch/who-leads/orch/neon_conclusion/CONCLUSION.md`.

## 27. Draft v0.22 (Dec 27, night)

On Lucas's word more room between the bars, the key and the caption of Sean's panel (bottom right). The page length is unchanged.

## 28. Draft v0.23 (Dec 27, night)

Lucas found the third sentence of the conclusion empty ("Skills we train for work with strangers, but untrained ones stay weak.").
It is now the third sentence of neon's set A: "Partner variety helps, but it cannot replace understanding the task." What carries it on
the sheet: B is 13 points above D with never-met partners, and from the front B's robot hits as often as D.

## 29. Draft v0.24 (Dec 27, night)

Lucas's wording for the conclusion: sentence 2 says that the out-of-distribution problem of RL is still there (with a new partner);
sentence 3 keeps "Partner variety helps, but" and ends on capturing the basic behaviour of the task.

## 30. Draft v0.25 (Dec 27, night): the QR code

The team repo is public (checked with `gh repo view`: PUBLIC). `assets/qr_repo.svg` holds `https://github.com/MarioFengW/who-leads`
(QR version 4, error level Q, 52 mm on the sheet, label "Code"); it was made with `segno` in a scratch environment
(`~/agent-workbench/scratch/who-leads/orch/qrenv`, not the project's) and read back from the rendered page with OpenCV's QR reader.
The repo's default branch is `main`; the poster and the arena are on `crasni/final-final`. The draft label moved up so that it
does not touch the code.

## 31. Final for print (Dec 27, night)

On Lucas's word ("now it's for print"): the red draft line is off the sheet; the QR code has the GitHub mark in its centre
(QR version 5, error level H; read back from the rendered page with OpenCV at 150 and 75 dpi). One A0 page, fonts embedded,
no "draft" or "pending" in the text. Known limits of the print file: the map in box A and the two helper maps are cut out of
screenshots of Ryan's cards (about 100 and 140 dpi on the sheet).

## 32. Box B shows the training path (Dec 28, after midnight)

On Lucas's word ("呈現完整 training 軌跡，重新 B method"): box B no longer shows only the final recipe. `figs/fig_bcard.py: path()`
draws `b_path.svg`: the robot trained with its own copy (100 M steps with at most one obstacle, then 100 M with all three tasks),
and the three versions that branch off it, each with its 16 practice rooms as a bar (own copy / earlier robots / scripts):
v1 of Dec 20 (one obstacle, 6 / 4 / 6), v2 of Dec 22 (all tasks, 6 / 7 / 3, no strain cost), B of Dec 24 (10 / 4 / 2, strain
cost back). On the right the success with its own copy and with never-met robots (4 obstacles; v1: 1 obstacle), the control's
value as a tick. B goes on from the same start robot as v2, not from v2: the picture draws them as two branches.
- Room counts and dates: the training commands and the run ledger, in `build.py: NUMBERS_FIXED` (`p1_*`, `p2_*`) with the source.
  v1's two scores (41%, start robot 2%) are the ledger result of Dec 21 00:02: six never-met robots, final models, two runs;
  that set of robots is not the four held-out robots of the later rows. v2 and B come from `pairs.csv` (`v1_*`, `ours_*`, `ctl_*`
  tokens; "v1" in `ARMS` is the poster's v2).
- The last line names four changes tried on B without a clear gain (arms b66, route, rnd, sight of the scoring report).
- Gone from the box: the room drawings, the time line of the memory, the lines "Trains" and "Control D" (D is now named on the
  rail). The rungs of "What each part adds" say "+ partner guess" and "+ 5 s memory = B".
- One A0 page, last text line at 1177 of 1189 mm. The print file of section 31 is kept beside the new one as `EV_group8_prev.pdf`.

## 33. Box B's path with far less text (Dec 28, after midnight)

Lucas: "less is more ... concise yet complete picture and clean". `path()` now draws four rows only: v1, v2, B and the control D,
each a pill, a date, its 16 rooms as one bar, and two bars with one number each (own copy, never met; 4 obstacles, v1 one
obstacle). One line of words stays, between v2 and B: why the split changed. Gone: the rail with the start robot's steps, the
partner descriptions under each bar, "+50 M", the reference ticks and the list of changes tried on B. One A0 page, last text
line at 1173 of 1189 mm.

## 34. Box B's path: no words between the rows, the result bars on tracks (Dec 28, after midnight)

Lucas: no text in the middle, and the bars on the right looked scattered. The line between v2 and B is gone; the four rows are
evenly spaced; each result bar sits on a grey track of fixed length with its number right-aligned at a fixed place (v1's own-copy
cell is an empty track with a dash). One A0 page, last text line at 1173 of 1189 mm.

## 35. Box B's two figures on one grid (Dec 28, after midnight)

Lucas: "看起來不對齊". The path figure now uses the grid of "What each part adds" below it (`fig_bcard.GRID`): labels in the
label column, the rooms bar from the start of the "1 obstacle" column, the two results in the "8 obstacles" column, the last
number ending at the right edge, the same rule under the header. Rooms and results have the same height and square corners.
One A0 page, last text line at 1173 of 1189 mm.

## 36. Box B's path: the results as plain numbers (Dec 28, after midnight)

Lucas: "是不是純數字就好了". The two result bars per row are gone; each row ends in two numbers centred under "own copy" and
"never met" (B's in bold, a dash where v1 has no number). One A0 page, last text line at 1173 of 1189 mm.

## 37. Box B's path on its own layout again (Dec 28, after midnight)

Lucas: "上下不需要對齊". The shared grid of section 35 is gone: the path figure has a narrow label column and a wider rooms
bar; the chart below keeps its own columns. One A0 page, last text line at 1173 of 1189 mm.

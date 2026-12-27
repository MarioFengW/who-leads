# Poster agent handoff (written Dec 27, 2026, about 03:10; updated 04:10)

You take over as **the poster agent** for the NTU RPL2026 final project "who-leads" (team: Lucas = the user, Mario,
Ryan, Sean). The poster session is **Dec 28**. Your worktree is this one: `~/agent-workbench/worktrees/who-leads/final`,
branch `crasni/final-final` (local only, not pushed). Reply to the user in Traditional Chinese (白話), short, with
context first; he is overloaded and asked for less detail and only the important points.

## 1. Where things stand

| Thing | State |
|---|---|
| Poster | **Now v0.4, see section 9.** Draft v0.3 builds to one A0 page: `poster/build.py` -> `poster/out/poster.pdf`. The centre (the arena) is an empty placeholder: **no arena data exists yet**. Marked DRAFT. |
| Arena program | Branch `crasni/arena` (pushed at ee24cc6), worktree `~/agent-workbench/worktrees/who-leads/arena`, code in `experiments/arena/`. An independent review **failed** 9b022cb with four findings (section 4). They are fixed in ee24cc6 (checks a to h pass on the laptop, `~/agent-workbench/scratch/who-leads/poster/arena-dev/checks-final3.log`). **Review round 2: PASS** (refs/review/arena-r2 = ee24cc6, orchestrator's mail msg_d8d122f19037, Dec 27 about 04:25). |
| Arena staging | Done by the work orchestrator on a lab machine (clean folder, own environment, 56 model files, smoke test passed with 1 and 4 workers) at commit 9b022cb. **Key 2026 has not been played.** The copy is now a clean clone of ee24cc6 (folder `arena/repo-ee24cc6` under the project root on the lab machine); smoke test with config_smoke.toml passed: 234 trips, one process and 8 workers byte-identical, aggregate ran. The launch command for the user is in that mail and in the chat page `morning-1227-0430-e19b.html`. Left before launch: Ryan's agreement (section 3) and the written predictions. A config change after Ryan's answer needs a new commit, a new review ref and a new lab copy. |
| Ryan | Was sent the protocol reply and asked to review `crasni/arena` and confirm three points (section 3). He continues in the morning. |
| Numbers of Lucas's line | In `poster/data/pairs.csv` (built by `poster/data/build_dataset.py` from the scratch results). Round 6 Parts 1 and 2 are in (Part 2, the second starting robot, is one sentence in the ablation caption; commit 35cf32c). Part 4 (trained from the floor, own pairs only) is not used. Part 3 and the **freeze on Dec 27 12:00** are still to come: rebuild and recount then. |
| Print | The user phones a print shop during Dec 27 (Sunday). File name asked by the TA: `EV_groupX.pdf`; group number unknown. |

## 2. People and agents

- **Work orchestrator** (runs training and scoring on lab hosts, owns the results report): Orca session
  `orca_session_id:0053ec3b-2fa8-45c9-a990-ec8f2bc5a7db`. Mail it with the Orca CLI
  (`/home/crasni/.config/orca/linux-orca-cli-shim/orca orchestration send --to <id> --from <your session id> --type question|handoff|status --subject ... --body-file ...`).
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

**Dropping in the real arena.**
1. Copy `arena.csv`, `arena_meta.json` and `arena_sides.csv` into `poster/data/arena/` and commit them. Never put simulated files there.
2. Run `build.py`. It calls `figs/fig_arena.py`, fills the cells, and replaces the PENDING line and the note at the top by itself. No patch.
3. By hand: the slot in "What we learned" (conclusions by Ryan's rule, written before the run), and the takeaway band if the result asks for it. Every
   number there needs a token. Then check that the page still fits: the build prints where the last line of text ends.

**How the arena figure reads the files.** A cell is the mean over the row's training runs, +- their s.d. (`arena.csv` has no scenes in it, so Ryan's
"half of the 95% interval over scenes" would need the trip files). Same root comes from the column `same_root`, "met in training" from `arena_meta.json`.
`R_insists` is read only from `arena_sides.csv` (scenes with a choice); without that file its column stays empty. The lower table is the mean of the three
tasks (`arena_strip_all`); `arena_strip_T1/T4/T8` are drawn too, change the file name in the source to show one task. The marks of the empty figure
are in `PLANNED`; with data they are not used.

**Rehearsal.** `python poster/build.py --arena DIR --out DIR2` builds from another folder. Files with `"SIMULATED": true` are refused unless `--out` is
outside `poster/`, and the sheet is watermarked. Maker of the simulated files and the result: `~/agent-workbench/scratch/who-leads/poster/merge-1227/`
(`make_fake.py`, `build/`).

**New sources.** B's 10 / 4 / 2 of 16 rooms: the training command, read in `orch/arena_info/ARENA_INFO.md` section 1. A's split of "leads" into 25% firm and 25%
gentle or tapping: `src/who_leads/rolecarry/partners.py` (pool "axis"), not in `numbers.json`. Trial counts of Mario and Sean: see `NUMBERS_FIXED`.

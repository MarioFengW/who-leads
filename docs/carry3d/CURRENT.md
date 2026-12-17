# carry3d: current truth (Dec 18, 2026 ~01:05 Taipei)

Update this file whenever the direction, live jobs or the next bottleneck change. Keep the top block to 5 lines.

## Top block
1. **Orchestrator (user, Dec 18 ~01:00): the unify/TidyBot session.** Nothing is running on any lab host (checked
   01:02; all tmux runs done). Two threads: (a) Post Floor + Waypoint, (b) the shared env spec with Ryan.
2. **Waypoint verdict (`runs/postfloor/RUNS.md` §3-4, EVwp1, probe):** no design moves behaviour; spot hits = hidden
   control in all 13 runs; probe: credit never reached the side choice (GAE 0.95 x gamma 0.998 vs bonus 300-400
   decisions later). Three-fails rule hit: next waypoint step needs a reframe with the user, not a new variant.
3. **Shared env spec draft: `docs/unified-env-spec.md` (+ figures `docs/unified-env/`), uncommitted, for Ryan.** TidyBot
   body on branch `crasni/tidybot-body` (7816373, local only); test reports in workbench `2026-12-17-unify-tests/`.
4. **TidyBot crux (4M, 1 seed, no post; `--servo rigid --wrist-rot-scale 1`):** short trips 1-3 m: TidyBot 97% train,
   eval 16/16 (mover ~100%) -> body learnable. Long trips 3-7 m: TidyBot ~10% train, eval 5/32, many wall collisions
   (mover 75% and rising, eval 31/32). Spec servo (stiff twist) = 100% detach, stopped. Rollouts of the long-trip fail not yet viewed.
5. **Open for the user:** spec discussion items (turning vs wrist twist, collision rule, maze difficulty); waypoint reframe.

## Earlier top block (Dec 17 ~16:50)
1. **Direction (user, Dec 17 ~03:00): Post Floor + Waypoint** (`runs/postfloor/PLAN.md`). 10 x 10 m floor, 3-7 m
   trips, 80% post in the way; a secret waypoint should decide who leads; bonus paid only at success.
2. **Post Floor results (Dec 17 ~16:50, `runs/postfloor/RUNS.md` Results):** all 8 runs done. Base task learned:
   self-play BLOCKED 62-81% (4 seeds). **Waypoint ignored**: hits = hidden-spot chance rate in all 4 waypoint runs;
   same passing side with or without a spot (plot checked). wp5 success 94-100% (no ranking). PF_wp1 not launched.
3. **EVpool1 MIXED** (`RESULTS.md` §4): pool robots 49% / 40% BLOCKED with unseen strangers vs 20-25% plain; in
   training with pool partners ~50% / ~44% (estimated), so little train/test gap. **Live (17:04, ~50 min):**
   PF_base_s21c-s24c (ws2/3/4/6, cores 0-14), +5M warm start (`runs/postfloor/RUNS.md` §2). Board: 127.0.0.1:4181.
4. **Live: 11 waypoint runs (~1.7 h each, end ~20:20):** same5 s31/s32 + hid5 s33/s34 (ws7/ws8, 18:05, code 8ee6ac6);
   now5 s35, guide5 s36, done5 s37, full5 s39/s40, solo5 s41 (ws2/3/4, 18:36), team5 s38 (ws6, 18:37), code b7bbc1b
   (launched before the ws6 full suite finished; targeted tests 70 passed; code review running). `RUNS.md` §3-4.
5. **User override (Dec 17 ~16:55):** no waiting for the 3/8 minute mark when launching (for now); the CPU/RAM caps,
   nice/taskset and 2 jobs per host still hold. Ledger: co-carry-lab `docs/runs/ledger.jsonl`.

## Earlier top block (Dec 17 ~04:00, while Post Floor runs were live)
1. **Direction (user, Dec 17 ~03:00): new task Post Floor + Waypoint** (`runs/postfloor/PLAN.md`; names temporary):
   10 x 10 m floor, 3-7 m trips, post radius 0.4-0.8 m, 80% in the way (ramped from 12.5%), 40 s limit; a secret
   waypoint decides who leads; its bonus is paid only when the trip succeeds (user, ~03:45). Prior work: PAINT
   (`findings/paint-overlap.md`). Orchestrator: the who-leads Claude session.
2. **Live training: POOLsym_s11 (ws7) / POOLsym_s12 (ws8)** (10M ~05:00). On finish: final test exactly per
   `runs/pool-base/PREREG.md` + `ADDENDUM-1.md` (key 20261718); prepared commands in the workbench `poolsym-eval/`.
3. **Post Floor runs LIVE (launched 04:05/04:10, ~1.7 h each, ends ~06:00):** PF_base_s21 (ws2), s22 (ws3), s23 (ws4),
   s24 (ws6); PF_wp5_s25 (ws2), s26 (ws3); PF_wp12_s27 (ws4), s28 (ws6); tmux = run name, 15 cores each. Check run
   PFcheck_wp5: ramp logged 0.30 -> 0.54 -> 0.83 -> 0.81; its end-of-run test unchecked. Not yet launched: PF_wp1_s29/s30
   (ws7/ws8, after the POOLsym test). Table and bars: `runs/postfloor/RUNS.md`. Laptop closed ~04:11: nobody watching.
4. **Next bottleneck:** strangers cannot carry together on One-Post (zoo final: no recipe differs, seed family
   dominates; `RESULTS.md` §4). Post Floor needs new partners grown from scratch (old robots never saw it).
5. **Speed work merged (0c00077),** bitwise identical; ws2 full suite 287 passed / 5 skipped (Dec 17 02:43). Use
   `--torch-threads 4`. Ledger: co-carry-lab `docs/runs/ledger.jsonl` (archive copy `runs/ledger-co-carry-lab.jsonl`).

## Earlier top block (Dec 17 ~02:50, before the Post Floor plan)
1. **Direction (agreed Dec 17 ~02:00): `DIRECTION.md`** — strangers cannot carry; remove arbitrary choices
   (mirror symmetry, goal-line view, varied partners); knowledge decides who leads (private waypoint, firmness only in
   practice partners), Read-and-Insist brain Option A. Next build (needs a check-in before training): sym + goal-line
   view, long-trip scene mix, private waypoint, firmness partners, Reader with/without memory.
2. **Live training (laptop shut down Dec 17 ~02:50; nobody is watching):** POOLsym_s11 (ws7, tmux POOLsym_s11,
   cores 0-19) and POOLsym_s12 (ws8), launched 01:48/01:49 from bc930f0, output `$REMOTE_ROOT/runs/who-leads/<ID>`.
   At ~2.5–2.75M steps: pool training success 66–77%, ~850–900 steps/s, past the 2M stop line; 10M expected ~05:00.
   **To do on resume:** check they finished (progress.csv, run.out, paths of 4 random rollouts at 5M/10M), then run the
   final test exactly as `runs/pool-base/PREREG.md` + `ADDENDUM-1.md` say (onepost_cross_eval, key 20261718, learner vs
   7 unseen-family + 3 seen-family robots + 2 plain75 baselines, both orders, 64 BLOCKED + 32 CLEAR) and apply the rule.
   Log launches/verdicts in co-carry-lab `docs/runs/ledger.jsonl` (ledger `POOLsym_s11/s12`).
3. **Speed work merged (0c00077), all bitwise identical:** numba physics sub-steps (5x per lane), shared-memory lanes
   (default; `--pickle-pipes` reverts), fast eval actor, forked-Pool deadlock fix. Whole training only ~1.13x faster:
   the network update (51%) and inter-process waiting (27%) now dominate; use `--torch-threads 4`. Bitwise harness
   passes on AMD (laptop) and Intel (ws2). A full-suite run of 0c00077 was left running on ws2 at shutdown (single
   process, finishes by itself): result in `$REMOTE_ROOT/who-leads-fast/out/` on ws2 (pytest log + pytest.time); read it.
   Not yet deployed to ws7/ws8 (they run bc930f0; don't redeploy under running jobs).
4. **Next bottleneck:** strangers cannot carry together; zoo final: no recipe differs, seed family dominates
   (`RESULTS.md` §4, `runs/stranger-zoo/`). Rule: test partners must come from seed families the learner never met.
5. **Ledger:** runs up to now are in co-carry-lab `docs/runs/ledger.jsonl` (archive copy `runs/ledger-co-carry-lab.jsonl`);
   new runs may get a who-leads ledger (port `scripts/board/log.py` from co-carry-lab if wanted).

## Why the direction changed (one paragraph)
On Dec 16 the direction was "A+B on the One-Post floor": touch through the Bar as the tie-break signal (A) plus
a symmetric brain / memory playbook (B), tested with side-told training. Results: plain robots ignore a push;
plain side-told training failed in both seeds; side-told + symmetric followed in one of two seeds; and the
cross-seed follow test showed two seeds of that recipe cannot even carry the Bar together. The user then chose
an intent model that reads the partner only through the Bar and asked that the base first work with strangers.

## Status of runs (all One-Post 10M unless noted; numbers in `RESULTS.md`)
| Run(s) | Status |
|---|---|
| plain75 ×3, big85 ×2, sym75 ×2, stsym ×2, pgf ×2, pgf75 ×2, maug75 s0 | finished; in the zoo panel |
| OPmaug75_s1 | killed at 8M by its bar (3/32, falling) → maug75 is description-only in the zoo |
| OPst50_s0 / _s1 | killed at 8M by their side-told bar; removed from the zoo (ADDENDUM-1) |
| OPstsym_s1 | failed its 8M side-told bar; kill held by the user, ran to 10M (counts as a bar failure) |
| OPpgf75_s1 | failed its 8M bar (9 < 12); user override let it finish: 14/32 at 10M, still a fail |
| OPsym75_s2 | third sym75 seed, running on ws8; 8M gate BLOCKED 14/32 (bar >= 12 passed), 8 left / 6 right, CLEAR 32 |
| OPc85_s0, OPc85_s1, OPpgf_c (16M continuations) | finished; zoo extras (description only) |
| CR_warm, CR_warm_s1, CR_s0 (corridor) | finished; CR_s1 killed (learned nothing) |
| EVcrossfollow | scored 00:43: "too few passes" |
| EVzoo1 (stranger zoo) | running; the rule applies only to the complete matrix |

## Open decisions (the user's)
- Is Dec 18 still the poster freeze? (asked Dec 16, not answered in the notes)
- Poster story: see `RESULTS.md` §9; the zoo result decides how it reads.
- Demo on Dec 28: One-Post floor, corridor, or both; a keyboard human partner was the user's earlier choice.
- Zoo outcome → which recipe the step-1 base starts from.
- Whether code moves into this repo (env slot `src/who_leads/envs/` is Ryan's; carry3d may feed Form 2).

## Deadlines (Taipei time)
- **Dec 18** poster freeze (whether it still binds is open). **Dec 21 23:59** soft poster (worst case the user
  prints it). **Dec 28** afternoon demo, newest results live on a laptop; realistic finish Dec 27 23:59, hard
  deadline Dec 28 12:00.

## Where to look
Run board: http://127.0.0.1:4181/ (`scripts/carry3d/board/README.md`; `board.sh start` after a reboot) · `RESULTS.md` (numbers) · `LESSONS.md` (traps) · `GLOSSARY.md` (terms, run names) · `COMPUTE.md` (hosts,
launching) · `findings/` (literature and design notes) · `runs/` (archived ledger and pre-registrations) ·
`MIGRATION.md` (what was left out and why).

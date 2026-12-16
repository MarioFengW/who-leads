# Second locked test: frozen rules (written Dec 16 2026, before any fresh robot is loaded)

Status: RULES WRITTEN, NOT RUN. Nothing below has been evaluated. The freeze is the git tag
`locked-test-2-frozen`, made only after the code monitor's own check is CLEAR (LIFT.md step 4). No dry run
touches these robots and no number from them is looked at before the tag.

## Approval
- User, relayed verbatim by the overseer (msg_21f9e07f36a6, Dec 16 ~13:55): "any other open decision just try them ALL, but non BUG".
- Overseer's reading of that, sent with it: run the second locked test as in the draft
  ($WORKBENCH/second-test-draft.md, v3), the never-met-pairs question with its three
  win rules, AND, because the user said all, the pool question with its pre-set bar, as the SECONDARY question.
  (Changed after the monitor's round-15 review: Q2 is now description only; see Q2 below. Pending the user's
  confirmation through the overseer.)

## Key
`--eval-key 20261223`. Never used before: checked against the ledger, every script in dev/openfloor, dev/onepost and
dev/of-post, and the agent-workbench notes (it appears only in LIFT.md and the draft, as the proposed key).
Scenes: `sb3_anydir_eval.scenes(48, 20261223)` (per-band 48 = 144 scenes per bar-end order), physics seeds
`physics_seed(20261223, k)`.

## Q1 (PRIMARY): never-met pairs, two by two
Do two independently trained robots work together the first time they meet, and how much of that comes from the
symmetric network and how much from blind practice?
- Groups (8 robots each, all used, none left out): plain never blind = A0lr6_s4-s11 at 6M steps; plain blind practice
  = A1lr6_s4-s11 at 6M; symmetric never blind = A0lr6sym_s4-s11 at 3M; symmetric blind practice = A1lr6sym_s4-s11
  at 3M (equal compute).
- Pairs: every unordered pair inside a group (28 per group), both bar-end orders, mode both (both told the goal).
- Measure: ok25 as in the first locked test (zoo-rules A3): bar ends within 25 cm of the goal and the outcome is not
  collision/detach/drop (a timeout that ends inside 25 cm counts, and its share is shown). Detach and simulator
  success shown next to it. The scorer does not trust the stored flag: for every row it recomputes
  ok25 = (outcome is success or timeout) and end_dist_m <= 0.25 (full precision, "<=" as in A3 and in
  `sb3_stranger_eval.run_pair`), and stops with an error if any stored ok25 differs, or if the outcome or
  distance is missing or invalid.
- Robot score = mean over its 7 partners of the pair's mean over both orders. Group score = mean of its 8 robots.
- WIN needs all three:
  1. both symmetric groups score >= 95;
  2. symmetric minus plain >= +15 for never-blind robots and >= +6 for blind-practice robots;
  3. symmetric beats plain on disjoint pairs, within each practice kind and seed pair: seed-pair-blocked exact
     permutation test, one-sided p < 0.01. Pre-registered procedure (replaces the earlier pooled Mann-Whitney,
     which mixed never-blind and blind-practice pairs, and the stratified unblocked version; monitor round 15 and
     the overseer's decision of Dec 16):
     - Why blocked: the same seed numbers (4-11) are used in every group, so the disjoint pair of seeds 4-5 in a
       symmetric group and the disjoint pair of seeds 4-5 in the plain group of the same practice kind are
       matched. Seed pairs are treated as matched blocks (the conservative choice).
     - Data: the ok25 of each disjoint pair (seed order: 4-5, 6-7, 8-9, 10-11; pair value = mean over both
       orders).
     - Blocks: (practice stratum, seed pair). Never blind: 4 blocks of (sym0 pair, plain0 pair); blind
       practice: 4 blocks of (sym1 pair, plain1 pair). Each block holds one symmetric and one plain value.
     - Statistic: T = mean over never-blind blocks of (sym0 - plain0) + mean over blind-practice blocks of
       (sym1 - plain1).
     - Null distribution: within each block the two labels may be swapped (flips the sign of its difference);
       2^4 = 16 relabellings per stratum, 2^8 = 256 in all, every one enumerated. Labels never move between
       blocks or strata.
     - p = (number of relabellings with T >= T_observed - 1e-9) / 256. Ties count toward p (a block with equal
       values gives two equal relabellings); the observed labelling is counted, so the smallest attainable p is
       1/256 = 0.0039 and the 1% bar is reachable: it needs T_observed to be among the top 2 of the 256 (p = 1/256
       or 2/256 = 0.0078; 3/256 = 0.0117 fails). In practice that means all 8 blocks favour the symmetric robot,
       or 7 do and the one exception is the smallest difference.
     - Under key 20261223 every seed pair must be present in both groups of its stratum (the scorer stops
       otherwise).
     - Code: `locked_pairs.blocked_perm_p` and `seed_blocks`, tested in
       `tests/test_locked_pairs.py::test_blocked_permutation_rule3` and `::test_rule3_blocks_follow_seed_pairs`.
- LOSS: any of the three fails. A loss is reported as a loss.

## Q2 (SECONDARY): strangers, pool recipe, DESCRIPTION ONLY (no p-value, no win/loss)
- Robots: pool = MPool_nomem_s4-s11 at 4M; compared with the plain blind-practice robots A1lr6_s4-s11 at 6M.
- Strangers: every plain robot of the two plain groups (16), never a robot with itself. A pool robot's own training
  partners may not be strangers (checked by `locked_pairs.py`, by name, zip hash and policy identity; a partner
  whose files cannot be found and read where the check runs is an error).
- Robot score = equal-weight mean of its mean with never-blind strangers and its mean with blind-practice
  strangers.
- Reported: for all strangers (the two kinds weighted equally) and for each kind of stranger separately
  (never-blind, blind-practice): the pool mean, the plain blind-practice mean, and their difference. Nothing else:
  no p-value, no bar, no WIN or LOSS line. The scorer prints none and takes no Q2 bar (`--bar-pool` and
  `--alpha-pool` were removed from the scorer, `args.txt` and `spec.json`).
- Why (code monitor, round 15, kept here as the reason): the pool and plain scores are not exchangeable. A plain
  blind-practice robot's score reuses plain-plain pair outcomes, and the plain robots are themselves part of the
  stranger panel, while the pool robots face a separate rectangular set of pairs. Equal weighting fixes the
  stranger mix but not exchangeability, so a label permutation test on the difference is not valid for this
  design.
- This replaces the earlier pre-set bar (+8 and permutation p < 0.05). The overseer will ask the user to confirm
  the change; until the user confirms, the test is not tagged.
- Practice numbers, for context only (locked-dryrun, 3 pool vs 4 plain robots): +7.8 all strangers, +14.8
  never-blind strangers, +0.7 blind-practice strangers; the gain looked like "better with the kind of partner it
  practised with", not "better with strangers".

## Not part of this run (said in advance)
The draft's no-bar side tables (fresh one-sided strangers, plain robots at 3M, own-copy pairs) are not run here.
If run later they never change either verdict. The trainers' own end-of-run self-play numbers stay out of every table.

## Robots, exactly (40)
Evaluated from verified copies on ws3 and ws6 at `$REMOTE_ROOT/co-carry-lab-lt2/models/<RUN>`
(checkpoint zip + normalization pkl + cmd.log [+ pool_partners.json]), copied read-only from the run hosts; the sha256
of every copied file equals the original's. The (zip, pkl) sha256 pair and the original host:folder of each robot are
in `scripts/doorway/released_sha256.txt` (40 lines); every released zip is also in reserved_sha256.txt.
Specs: `args.txt` in this folder.

## Job list (frozen)
`jobs.txt` in this folder: 304 lines `NAME SPEC_A SPEC_B` (112 Q1 + 192 Q2), made from `args.txt` by
`locked_pairs.py jobs $(cat docs/runs-dec16/locked-test-2/args.txt) > docs/runs-dec16/locked-test-2/jobs.txt`,
which uses the spec strings only (no model file was opened or hashed to make it).
sha256 of jobs.txt: `114fc7235b6c3fc7226a7e17f3d2dc2d38b18d5f1bc38da748a6bc5d4a2f00fa` (also pinned as
`LOCKED_JOBS_SHA256` in `scripts/doorway/reserved.py`).

## Frozen spec (machine-readable)
`spec.json` in this folder: key, per-band 48, mode both, the five group lists in seed order (exactly the specs of
`args.txt`), every bar (`bar_sym`, `bar_gain0`, `bar_gain1`, `alpha_rank`; Q2 has none), the job list's
sha256, and the (zip, pkl) sha256 of each of the 40 specs (taken from `released_sha256.txt`, matched by run name
and steps; no model file was opened to write it). Under key 20261223 `locked_pairs.py plan` and `score` always load
this file and stop if the key, per-band, any group list (as a list, after the seed sort) or any bar given on the
command line differs from it, or if a robot's zip/pkl sha256 differs from its digest.
sha256 of spec.json: `7f4fdec229b31e78ec3667954d4664d97e4ede372174c4df9af235a4cc7b16e6` (pinned as
`LOCKED_SPEC_SHA256` in `scripts/doorway/reserved.py`; plan, score and the evaluator read it only through that pin).

Identity and provenance checks (plan and score):
- No two robots may share a model-zip sha256 or a policy-parameter identity. The policy identity is the sha256 of
  the state_dict inside the zip's `policy.pth` (sorted names, dtype, shape, raw tensor bytes), read with
  `torch.load(weights_only=True)`; no model is built or run. A repackaged zip of the same weights has another zip
  hash but the same policy identity, and is refused. A zip without a readable policy.pth is refused.
- A pool robot's training partners (from its `pool_partners.json` or cmd.log) must each be found and read where
  the check runs: a partner whose model zip is missing is an error (no basename-only pass). A partner whose name,
  zip sha256 or policy identity equals a stranger's is an error.
- `sb3_anydir_eval.py` hashes every model zip and normalization file (and the policy identity) BEFORE loading,
  again right after loading, and again just before it writes the raw file; any difference stops it with no raw
  file. The raw file's hashes are therefore those of what was evaluated.

## Commands (from the tagged revision, PYTHONPATH=src, OMP_NUM_THREADS=1)
1. `python scripts/doorway/locked_pairs.py plan $(cat docs/runs-dec16/locked-test-2/args.txt)`
   (checks that its job list equals the frozen `jobs.txt` line for line, then runs the guard inside each job and
   checks the hashes of all 40 robots; its output must equal `jobs.txt`).
2. For each line `NAME A B` of the frozen `jobs.txt`: `python scripts/doorway/sb3_anydir_eval.py A B raw/NAME.json
   --modes both --per-band 48 --eval-key 20261223`, split over ws3 and ws6 (each host runs a disjoint subset of
   whole job lines; the job line is never edited).
   Host limit: our shared account may use at most 32 cores and 100G of memory per ws host, and 16 cores and 30G
   per meow host, counting every agent's trainings and gates on that host. Operating target: a measured PEAK of
   28 cores or less on a ws host, sampled over 60 s or more with `top -u <account>` (before launch, to size the
   run, and again after launch). Each evaluation is one single-threaded process (OMP_NUM_THREADS=1), and
   `sb3_anydir_eval.py` has no `--workers` option, so the worker count is the number of job processes run at once
   (`xargs -P N`); pin them all with `taskset -c RANGE` to a core range of N cores chosen so that N plus the
   other runs' measured peak on that host stays at or under 28:
   (one line; RANGE = the core range, N = the number of cores in it, HOST_JOBS = a file holding this host's
   subset of `jobs.txt` lines, unedited; run from the repository root of the tagged revision, with `raw/` made)
   <!-- launch-command -->
   ```sh
   taskset -c RANGE xargs -P N -L 1 sh -c 'OMP_NUM_THREADS=1 PYTHONPATH=src python scripts/doorway/sb3_anydir_eval.py "$1" "$2" raw/"$0".json --modes both --per-band 48 --eval-key 20261223' < HOST_JOBS
   ```
   (for example RANGE `0-11` with N `12` when the others on the host peak at 16). If the measured peak goes
   over 28, lower N for the remaining jobs; never kill another agent's run.
3. `python scripts/doorway/locked_pairs.py score $(cat docs/runs-dec16/locked-test-2/args.txt) --raw raw
   --json score.json > score.md` (checks the job list against the frozen `jobs.txt`, then every raw file against
   the job list, key, scenes, seeds and hashes first). This is the official score; it runs where the robots are.
   A re-check where the robots are absent: the same command with `--offline`, which hashes no model file, takes
   each robot's hashes from the raw files, and requires them identical across files, distinct across robots and
   a released pair; it does not re-check the pool robots' training partners.

## Release of the reservation (LIFT.md step 3)
A released robot may be loaded only inside one authorized frozen job. `sb3_anydir_eval.py` calls
`reserved.authorize_job(key, (A, B), OUT, modes, per_band)` before any checkpoint is read (and `locked_pairs.py`
does the same per job); it authorizes only when ALL hold: key 20261223; `jobs.txt` and `spec.json` hash to the
sha256 values pinned in `reserved.py` (`LOCKED_JOBS_SHA256`, `LOCKED_SPEC_SHA256`); (A, B) is a job line in that
exact order (manifest order; the one job run covers both end assignments AB and BA); OUT is named `<job name>.json`;
modes exactly `both`; per-band 48. A robot then passes only if it is A or B, is exactly RUN:STEPS, and its own zip
and pkl hash to ITS OWN digests in `spec.json` (also a released pair); copying another released robot's files onto
its spec is refused before anything is deserialized. The authorization is cleared in a `finally` block after
success and failure. A direct loader call outside an authorized job, self-play, a reversed or unlisted pair, another
mode, per-band or output name, or an edited manifest is refused. Under any other key every rule in reserved.py
applies unchanged; other checkpoints of these runs, A1u50lr6sym and MPool_sym stay refused.

## Reporting
Results reported as they come out; Q1 verdict first, then Q2; failures as failures. Development numbers from practice
robots (locked-dryrun) are not part of this test.

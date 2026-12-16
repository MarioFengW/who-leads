# carry3d: current truth (Dec 17, 2026 ~00:45 Taipei)

Update this file whenever the direction, live jobs or the next bottleneck change. Keep the top block to 5 lines.

## Top block
1. **Direction (user, Dec 17):** the intent model "Read-and-Insist brain" (`findings/read-and-insist-brain.md`,
   user decisions at its top). Open: an explicit, learned, self-set leading level 0..1 (Option B, kept for later; user chose A first: move = level x my
   plan + (1 - level) x go along with the felt push) vs no explicit level (A); research note pending
   (`findings/authority-dial-and-ppo-practice.md` in co-carry-lab when done). Nothing built yet.
2. **Step 1 (awaiting user approval):** a base that carries with *strangers*: symmetric 75% recipe trained against
   a pool of frozen robots from other runs (half mirrored), 2 seeds, judged with held-out robots (bar >= 50% BLOCKED
   for both seeds vs best recipe 36.5%). Partner pool exists only in the Open Floor code (co-carry-lab dev/openfloor); porting it to One-Post here is in progress. Rule: `runs/pool-base/PREREG.md`.
3. **Live (Dec 17 ~02:00):** no training runs. Background workers of the previous orchestrator (Claude session in
   co-carry-lab): (a) pool-port builder editing `scripts/carry3d/sb3_pair.py` + pool tests + `deploy_remote.sh` on
   `crasni/carry3d` in this checkout (no launch); (b) speed builder in worktree `../who-leads-speed`, branch
   `crasni/carry3d-speed` (numba/overhead speedups with a bitwise trajectory harness; one short ws7 benchmark);
   (c) zoo runner finishing the final table in co-carry-lab. Do not edit those files until they report.
4. **Next bottleneck:** strangers cannot carry together: cross-seed 84–89% no-pass; zoo partial: every recipe
   29–37% BLOCKED with strangers, seed spread (5–21 pts) > recipe gaps (3–8). Symmetric brain most consistent
   across seeds (23/27/21 of 32 with its twin).
5. **Code is here now** (`src/cocarry`, `scripts/carry3d`, from co-carry-lab dev/onepost 53ba837). Speed (Dec 17
   profile): ~85% of a sim step is our Python wrist/motor math; use `--torch-threads 4`, separate cores per run,
   meow3 is 2.3x faster per core; GPU not worth it before deadlines.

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
`RESULTS.md` (numbers) · `LESSONS.md` (traps) · `GLOSSARY.md` (terms, run names) · `COMPUTE.md` (hosts,
launching) · `findings/` (literature and design notes) · `runs/` (archived ledger and pre-registrations) ·
`MIGRATION.md` (what was left out and why).

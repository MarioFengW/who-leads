# carry3d: current truth (Dec 17, 2026 ~00:45 Taipei)

Update this file whenever the direction, live jobs or the next bottleneck change. Keep the top block to 5 lines.

## Top block
1. **Direction (user, Dec 17 00:45):** the intent model "Read-and-Insist brain"
   (`findings/read-and-insist-brain.md`, with the user's Dec 17 decisions at its top). Nothing built yet.
2. **New step 1:** a base that carries with *strangers*: partner pool (frozen other seeds, mirrored), judged by
   its pass rate with other seeds, not with itself. Needs a check-in (AGENTS.md) before launch.
3. **Live (in co-carry-lab, not here):** stranger zoo cross-play (eval only, key 20261999,
   `runs/stranger-zoo/`), shards on ws3 / ws4 / ws7 / ws8. Live training (Dec 17 ~01:00): OPsym75_s2 on ws8 (8M gate BLOCKED 14/32, passed its bar of >= 12, both sides), OFsac on ws6 (judged at 2M).
4. **Next bottleneck:** basic joint carrying does not transfer across seeds (cross-follow test, 84–89% of trips
   never pass the post). The zoo will show whether any recipe (symmetric, pgf, 85%) is a better stranger partner.
5. **Code still lives in co-carry-lab** (`scripts/doorway/sb3_pair.py`, branch `dev/onepost` @ 53ba837 + corridor
   5ede500, cross-follow eval on `dev/cross-follow` @ f55c09a). This repo holds the knowledge only.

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
